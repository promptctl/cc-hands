"""The connection between a session host and its hub over the network: a websocket, over TLS with the hub's own
certificate, which the host trusts alone.

[LAW:effects-at-boundaries] the one module that opens a socket for the hub's hosts; what is sent on it and how it is read
are the Reporter's and the Listener's, over any `hands.sessions.channel` end.
"""

import asyncio
import errno
import ssl
from collections.abc import Awaitable, Callable
from enum import IntEnum
from typing import Protocol

import aiohttp
from aiohttp import WSMsgType, web

from hands.clock import Clock
from hands.core.bearer import bearer
from hands.sessions.bound import PortBusy
from hands.sessions.channel import Ended, Ending, HostEnd
from hands.sessions.delivery import STOOD_SECONDS, NoAnswer, NotAdmitted
from hands.sessions.enrollment import CONNECTION_HEADER, HOSTS_ROUTE, HubAddress, HubIdentity, Joined
from hands.sessions.hostlistener import Enrolled, Listener, Malformed, Unenrolled, Unread
from hands.sessions.hostreport import CloseCode, Closed, Closing, closed_by, dropped

# How often each end pings the other: one that answers none within half of it is dropped, so a connection that died
# silently, its far end asleep or unplugged, is found within PING_SECONDS and a half. Half of STOOD_SECONDS, so a
# connection that stood had each end's first ping answered across the network.
PING_SECONDS = STOOD_SECONDS / 2
# How long a host waits on the hub to take a connection.
CONNECT_SECONDS = 10.0
# How long a host's close waits on the hub to answer it. The hub hears the close as it is written, and its answer only
# ends the host's side: an awake hub answers within a round trip, and the stop of a host whose hub is asleep or unplugged
# does not wait out aiohttp's ten seconds for one that never comes.
CLOSE_SECONDS = 1.0


DETAIL_PROTOCOL = "hands.session-detail.v1"
ACTION_PROTOCOL = "hands.session-action.v1"
START_PROTOCOL = "hands.host-start.v1"
NAME_PROTOCOL = "hands.host-naming.v1"
PROTOCOLS = (NAME_PROTOCOL, START_PROTOCOL, ACTION_PROTOCOL, DETAIL_PROTOCOL)


class Refused(IntEnum):
    """[LAW:single-enforcer] the statuses a hub refuses a host's connection with, before the upgrade, which its host reads
    as a close is read: by the status alone. The answer carries no words, since a stranger may be the one asking: the
    hub's own event of the refusal says why."""

    MALFORMED = 400  # the request is not one this hub's hosts make
    UNADMITTED = 401  # the hub admits no host by the name asked on the token carried, or cannot read whether it does


async def serve_hosts(listener: Listener, identity: HubIdentity, host: str | None, port: int) -> web.AppRunner:
    """Listen for hosts on `host`, every interface for None, at `port`, shown as `identity`, until the returned runner is
    cleaned up.

    Raises RuntimeError when the port is taken, or the identity cannot be shown: a hub that cannot hear its hosts does
    not start as though it could."""

    async def connected(request: web.Request) -> web.StreamResponse:
        # [LAW:single-enforcer] admitted before the upgrade, so a host refused is sent no frame.
        match listener.admits(
            request.match_info["name"],
            request.headers.get("Authorization", ""),
            request.headers.get(CONNECTION_HEADER, ""),
        ):
            case Enrolled() as enrolled:
                socket = web.WebSocketResponse(heartbeat=PING_SECONDS, protocols=PROTOCOLS)
                await socket.prepare(request)
                await listener.serve(enrolled, HubSocket(socket, enrolled.connection))
                return socket
            case Malformed():
                return web.Response(status=Refused.MALFORMED)
            # A hub that cannot read a host's enrollment cannot tell that host from a stranger asking by its name.
            case Unenrolled() | Unread():
                # As RFC 6750 (3.1) answers a bearer it refuses.
                return web.Response(status=Refused.UNADMITTED, headers={"WWW-Authenticate": "Bearer"})

    app = web.Application()
    _ = app.router.add_get(HOSTS_ROUTE, connected)
    # A hub ending closes each connection itself (Listener.close_all) before this waits on them; a host whose connection
    # drops is heard by its handler as a connection that ended, never cancelled out from under the Listener.
    runner = web.AppRunner(app, access_log=None, handler_cancellation=False)
    await runner.setup()
    try:
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(identity.path)
        await web.TCPSite(runner, host, port, ssl_context=context).start()
    except OSError as error:
        await runner.cleanup()
        message = f"cannot listen for session hosts on {host or 'every interface'}, port {port}: {error}"
        if error.errno == errno.EADDRINUSE:
            raise PortBusy(message) from error
        raise RuntimeError(message) from error
    return runner


class HubSocket:
    """The hub's end of one host's websocket, prepared."""

    def __init__(self, socket: web.WebSocketResponse, connection: str | None = None) -> None:
        self.action_scope = connection if socket.ws_protocol in (NAME_PROTOCOL, START_PROTOCOL, ACTION_PROTOCOL) else None
        self.launch_scope = connection if socket.ws_protocol in (NAME_PROTOCOL, START_PROTOCOL) else None
        self.naming_scope = connection if socket.ws_protocol == NAME_PROTOCOL else None
        self._socket = socket
        self._ending = Ending()

    @property
    def detail_supported(self) -> bool:
        return self._socket.ws_protocol in PROTOCOLS

    async def request(self, frame: str) -> None:
        if (closed := self._ending.closed) is not None:
            raise Ended(closed)
        await self._socket.send_str(frame)

    async def receive(self) -> str | bytes | Closed:
        if (closed := self._ending.closed) is not None:
            return closed
        message = await self._socket.receive()
        match message:
            case aiohttp.WSMessage(type=WSMsgType.TEXT | WSMsgType.BINARY, data=str() | bytes() as data) if (
                self._ending.closed is None
            ):
                return data
            case aiohttp.WSMessage(type=WSMsgType.TEXT | WSMsgType.BINARY):
                # Read as the hub closed, which reads no frame after its close.
                pass
            case _:
                # The host's close; or a closing, handed to a receive waiting as the hub closes, after the hub's close
                # was set.
                _ = self._ending.end(_ended_by(message, self._socket.exception()))
        return await self._ending.wait()

    async def close(self, closing: Closing) -> None:
        if self._ending.end(closed_by(closing)):
            # Made as this connection's own reading waits, as every close from another task is: aiohttp hands that
            # read a closing and returns once the close frame is written, awaiting no echo from a host that may be
            # asleep. With no read waiting it would await one for up to its close timeout.
            await self._socket.close(code=closing.code, message=closing.reason.encode())


async def connect(
    clock: Clock, session: aiohttp.ClientSession, joined: Joined, connection: str
) -> HostEnd | NotAdmitted | NoAnswer:
    """A connection to the hub `joined` names, under the id `connection`, or why there is none."""
    url = f"wss://{joined.address}{HOSTS_ROUTE.format(name=joined.host)}"
    try:
        async with clock.timeout(CONNECT_SECONDS):
            socket = await session.ws_connect(
                url,
                headers={"Authorization": bearer(joined.token), CONNECTION_HEADER: connection},
                protocols=PROTOCOLS,
                ssl=pinned(joined.certificate),
                heartbeat=PING_SECONDS,
                timeout=aiohttp.ClientWSTimeout(ws_close=CLOSE_SECONDS),
            )
    except aiohttp.WSServerHandshakeError as refused:
        return unadmitted(joined.address, refused.status)
    except aiohttp.ClientConnectorCertificateError as stranger:
        return NotAdmitted(f"what answered at {joined.address} is not the hub this host joined: {stranger}")
    except aiohttp.ClientSSLError as failed:
        match failed:
            case aiohttp.ClientConnectorSSLError(os_error=ssl.SSLEOFError()):
                # Ended as it was met: a hub stopping, or the network, cut the handshake short, which is no answer.
                return NoAnswer(f"the hub at {joined.address} ended the connection as it was met: {failed}")
            case _:
                return NotAdmitted(f"the hub at {joined.address} could not be met over TLS: {failed}")
    except (aiohttp.ClientError, OSError) as unanswered:
        return NoAnswer(f"nothing answered as a hub at {joined.address}: {type(unanswered).__name__}: {unanswered}")
    return _HostSocket(socket, connection)


def unadmitted(address: HubAddress, status: int) -> NotAdmitted:
    """[LAW:single-enforcer] a refusal before the upgrade, read by its status alone, as a close is read by its code."""
    match status:
        case Refused.MALFORMED:
            return NotAdmitted(
                f"the hub at {address} could not read this host's request to connect: the two run versions of hands that connect differently"
            )
        case Refused.UNADMITTED:
            return NotAdmitted(
                f"the hub at {address} admits no host by this name on this host's token: the host was unenrolled there or enrolled again, which"
                " `hands enroll` there and `hands join` here mend, or the hub cannot read its enrollment, as its own events say"
            )
        case _:
            return NotAdmitted(
                f"the hub at {address} refused this host with a status this hands does not know ({status})"
            )


def pinned(certificate: str) -> ssl.SSLContext:
    """[LAW:single-enforcer] the one making of the context a host meets its hub with: the hub's certificate, and it
    alone, is trusted, under whatever address the host reaches it at."""
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    # The pin is the check: no name is asked of a certificate no other machine holds the key of.
    context.check_hostname = False
    context.verify_mode = ssl.CERT_REQUIRED
    context.load_verify_locations(cadata=certificate)
    return context


class _SocketFrames(Protocol):
    def send_str(self, data: str, /) -> Awaitable[None]: ...

    def receive(self) -> Awaitable[aiohttp.WSMessage]: ...


class _HostSocket:
    """A host's end of its websocket to the hub, which sends it nothing but pings and its close."""

    def __init__(self, socket: aiohttp.ClientWebSocketResponse, connection: str | None = None) -> None:
        self.action_scope = connection if socket.protocol in (NAME_PROTOCOL, START_PROTOCOL, ACTION_PROTOCOL) else None
        self.launch_scope = connection if socket.protocol in (NAME_PROTOCOL, START_PROTOCOL) else None
        self.naming_scope = connection if socket.protocol == NAME_PROTOCOL else None
        self._socket = socket
        self._frames: _SocketFrames = socket
        self._ending = Ending()
        # One reader at a time: one that waited out another finds the connection ended.
        self._reading = asyncio.Lock()
        # What a send met as the connection was lost: a drop's cause, where the socket keeps none of its own.
        self._unsent: BaseException | None = None

    async def send(self, frame: str) -> None:
        if (closed := self._ending.closed) is not None:
            raise Ended(closed)
        try:
            await self._frames.send_str(frame)
        except ConnectionError as error:
            # [LAW:one-source-of-truth] the reading says how it ended: a hub's close already come, read after this send
            # failed, is its end, not the drop the failed send found; a drop is said with what the send met.
            self._unsent = error
            raise Ended(await self.ended()) from error

    async def ended(self, heard: Callable[[str], str | None] | None = None, /) -> Closed:
        # [LAW:dataflow-not-control-flow] the socket is read by whoever awaits its end, for as long as they do: the hub's
        # pings are answered, and its close heard, only as it is read, and what reading raises is raised to them.
        async with self._reading:
            while self._ending.closed is None:
                match await self._frames.receive():
                    case aiohttp.WSMessage(type=WSMsgType.TEXT, data=str() as text) if (
                        heard is not None and self._socket.protocol in PROTOCOLS
                    ):
                        if (reply := heard(text)) is not None:
                            try:
                                await self._frames.send_str(reply)
                            except ConnectionError as error:
                                # Continue this sole reader to get the close already on the wire, or the drop.
                                self._unsent = error
                    case message:
                        await self._heard(message)
        return await self._ending.wait()

    async def close(self, closing: Closing) -> None:
        if self._ending.end(closed_by(closing)):
            await self._socket.close(code=closing.code, message=closing.reason.encode())

    async def _heard(self, message: aiohttp.WSMessage) -> None:
        match message.type:
            case WSMsgType.TEXT | WSMsgType.BINARY:
                # [LAW:no-silent-failure] no hub of this hands sends its host a frame: one that does is a newer hands than
                # this host's, whose frames would go unread and so undone, which is said, not passed over.
                await self.close(
                    Closing(
                        CloseCode.UNSUPPORTED_DATA,
                        "a hub sends this host nothing to read: a hub of a newer hands needs it here too",
                    )
                )
            case _:
                # The hub's close; or a closing, handed to a read waiting as this host closes, after its close was set.
                _ = self._ending.end(_ended_by(message, self._socket.exception() or self._unsent))


def _ended_by(message: aiohttp.WSMessage, error: BaseException | None) -> Closed:
    """[LAW:one-source-of-truth] how either end reads what is no frame: the far end's close, by its code and reason, or
    the connection dropping, with what its socket raised."""
    match message:
        case aiohttp.WSMessage(type=WSMsgType.CLOSE, data=int(code)):
            return Closed(code, message.extra or "")
        case _:
            return dropped(
                "the connection dropped"
                if error is None
                else f"the connection dropped: {type(error).__name__}: {error}"
            )
