"""The websocket between a session host and its hub, over TLS on loopback: the adapters hands.sessions.hostlink makes, which
tests/test_hosts.py's in-process connections stand in for, held to the channel contract (channelcontract.py) as they are.
A host is admitted on its token and the hub's certificate alone, and either end finds the other gone, by its close or by
its silence."""

import asyncio
import ssl
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

import aiohttp
import pytest
from aiohttp import web
from channelcontract import ChannelContract
from hosthub import HUB, Heard
from test_hosts import CONNECTION, FIRST, A

from hands.clock import SYSTEM
from hands.core.bearer import bearer
from hands.core.standing import AtRest
from hands.sessions import hostlink
from hands.sessions.bound import bound
from hands.sessions.channel import HostEnd, HubEnd
from hands.sessions.delivery import HubStopped, NoAnswer, NotAdmitted, Reached, delivered
from hands.sessions.enrollment import (
    CONNECTION_HEADER,
    HOSTS_ROUTE,
    HubAddress,
    Joined,
    Token,
    enroll,
    enrolled,
    hub_identity,
)
from hands.sessions.home import Home
from hands.sessions.hostdetail import Detail, request_from
from hands.sessions.hostlink import HubSocket, connect, pinned, serve_hosts
from hands.sessions.hostlistener import Listener
from hands.sessions.hostreport import CloseCode, Closed, Closing, HostSession, HostSnapshot, Unsent, encoded
from hands.sessions.overview import selected_reader, session_ref

pytestmark = pytest.mark.outside

SNAPSHOT = HostSnapshot((HostSession(FIRST, Path("/code/a"), None, AtRest()),))


@dataclass(frozen=True)
class Served:
    home: Home
    heard: Heard
    listener: Listener
    address: HubAddress
    certificate: str

    def joined(self, token: Token, certificate: str | None = None) -> Joined:
        return Joined(self.address, A, token, self.certificate if certificate is None else certificate)


@asynccontextmanager
async def served(root: Path) -> AsyncGenerator[Served]:
    """A hub listening for its hosts on loopback, on a port the system picks, until the block ends."""
    home = Home(root)
    heard = Heard()
    listener = Listener(HUB, enrolled(home), heard, SYSTEM, lambda _: None)
    identity = hub_identity(SYSTEM, home)
    runner = await serve_hosts(listener, identity, "127.0.0.1", 0)
    [(host, port)] = bound(runner)
    try:
        yield Served(home, heard, listener, HubAddress(host, port), identity.certificate)
    finally:
        await listener.close_all(Closing(CloseCode.STOPPED, "the hub stopped"))
        await runner.cleanup()


async def reached(session: aiohttp.ClientSession, joined: Joined) -> HostEnd:
    """The connection made to the hub `joined` names, which the test needs made."""
    match await connect(SYSTEM, session, joined, CONNECTION):
        case NotAdmitted() | NoAnswer() as unconnected:
            raise AssertionError(f"the hub was not reached: {unconnected}")
        case end:
            return end


async def test_a_joined_host_is_admitted_reports_and_hears_its_hub_stop(tmp_path: Path) -> None:
    async with served(tmp_path / "hub") as hub, aiohttp.ClientSession() as session:
        end = await reached(session, hub.joined(enroll(SYSTEM, hub.home, A, HUB)))
        request: asyncio.Future[str] = asyncio.get_running_loop().create_future()
        hearing = asyncio.ensure_future(end.ended(request.set_result))
        await end.send(encoded(SNAPSHOT))
        await hub.heard.until(lambda: hub.heard.reports != [])
        assert [(report.host, report.message) for report in hub.heard.reports] == [(A, SNAPSHOT)]
        read = selected_reader(hub.heard.registry, hub.listener, SYSTEM)
        detail = asyncio.ensure_future(read(session_ref(A, FIRST)))
        sent = request_from(await request)
        assert sent.session == FIRST
        await end.send(sent.answer(Detail("update", "Built on the host.")))
        assert (await detail)["text"] == "Built on the host."
        await hub.listener.close_all(Closing(CloseCode.STOPPED, "the hub stopped"))
        closed = await hearing
    assert closed == Closed(CloseCode.STOPPED, "the hub stopped")
    # What a host's agent makes of it: a hub that is off, whose hooks are quiet.
    assert isinstance(delivered(Reached(SYSTEM.wall(), SYSTEM.wall()), closed, SYSTEM.wall()), HubStopped)


async def test_a_host_on_a_token_its_hub_does_not_hold_is_refused_before_the_upgrade_never_told_whether_its_name_is_enrolled(
    tmp_path: Path,
) -> None:
    async with served(tmp_path / "hub") as hub, aiohttp.ClientSession() as session:
        _ = enroll(SYSTEM, hub.home, A, HUB)
        refused = await connect(SYSTEM, session, hub.joined(Token("not its token")), CONNECTION)
        assert isinstance(refused, NotAdmitted)
        assert "admits no host by this name on this host's token" in refused.why
    assert hub.heard.reports == []


async def test_a_connection_named_by_no_id_is_refused_as_malformed(tmp_path: Path) -> None:
    async with served(tmp_path / "hub") as hub, aiohttp.ClientSession() as session:
        refused = await connect(SYSTEM, session, hub.joined(enroll(SYSTEM, hub.home, A, HUB)), "unnamed")
        assert isinstance(refused, NotAdmitted)
        assert "could not read this host's request to connect" in refused.why


async def test_what_answers_at_the_hubs_address_with_another_certificate_is_not_its_hub(tmp_path: Path) -> None:
    stranger = hub_identity(SYSTEM, Home(tmp_path / "stranger")).certificate
    async with served(tmp_path / "hub") as hub, aiohttp.ClientSession() as session:
        refused = await connect(SYSTEM, session, hub.joined(enroll(SYSTEM, hub.home, A, HUB), stranger), CONNECTION)
        assert isinstance(refused, NotAdmitted)
        assert "is not the hub this host joined" in refused.why


async def test_a_hub_nothing_answers_for_is_unanswered(tmp_path: Path) -> None:
    async with served(tmp_path / "hub") as hub:
        joined = hub.joined(enroll(SYSTEM, hub.home, A, HUB))
    # The hub's server is gone, and its port with it.
    async with aiohttp.ClientSession() as session:
        unanswered = await connect(SYSTEM, session, joined, CONNECTION)
        assert isinstance(unanswered, NoAnswer)
        assert f"nothing answered as a hub at {hub.address}" in unanswered.why


async def test_a_host_that_stops_answering_its_hubs_pings_is_found_dead_and_lost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A bound of a fraction of a second, so the test waits out no ten seconds of the machine's time.
    monkeypatch.setattr(hostlink, "PING_SECONDS", 0.2)
    async with served(tmp_path / "hub") as hub, aiohttp.ClientSession() as session:
        token = enroll(SYSTEM, hub.home, A, HUB)
        url = f"wss://{hub.address}{HOSTS_ROUTE.format(name=A)}"
        # A host asleep: it answers no ping, and reads nothing.
        silent = await session.ws_connect(
            url,
            headers={"Authorization": bearer(token), CONNECTION_HEADER: CONNECTION},
            ssl=pinned(hub.certificate),
            autoping=False,
        )
        await silent.send_str(encoded(SNAPSHOT))
        await hub.heard.until(lambda: hub.heard.losses != [])
        await silent.close()
    [(host, epoch, closed)] = hub.heard.losses
    assert (host, epoch, closed.code) == (A, 1, Unsent.ABNORMAL_CLOSURE)


class Sockets:
    """Connections over TLS on loopback to a server of the test's own, which hands out the hub's end of each."""

    def __init__(
        self, session: aiohttp.ClientSession, address: HubAddress, certificate: str, hubs: asyncio.Queue[HubEnd]
    ) -> None:
        self._session = session
        self._joined = Joined(address, A, Token("unchecked"), certificate)
        self._hubs = hubs

    async def connected(self) -> tuple[HostEnd, HubEnd]:
        host = await reached(self._session, self._joined)
        return host, await self._hubs.get()


@pytest.fixture
async def world(tmp_path: Path) -> AsyncIterator[Sockets]:
    identity = hub_identity(SYSTEM, Home(tmp_path))
    hubs: asyncio.Queue[HubEnd] = asyncio.Queue()
    ending = asyncio.Event()

    async def connected(request: web.Request) -> web.StreamResponse:
        socket = web.WebSocketResponse(heartbeat=hostlink.PING_SECONDS)
        await socket.prepare(request)
        hubs.put_nowait(HubSocket(socket))
        # A handler's end closes its socket: each is held open until the test ends, read by the test alone.
        await ending.wait()
        return socket

    app = web.Application()
    _ = app.router.add_get(HOSTS_ROUTE, connected)
    runner = web.AppRunner(app, access_log=None, handler_cancellation=False)
    await runner.setup()
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(identity.path)
    await web.TCPSite(runner, "127.0.0.1", 0, ssl_context=context).start()
    [(host, port)] = bound(runner)
    try:
        async with aiohttp.ClientSession() as session:
            yield Sockets(session, HubAddress(host, port), identity.certificate, hubs)
    finally:
        ending.set()
        await runner.cleanup()


class TestWebsocket(ChannelContract):
    pass


async def test_a_hosts_close_waits_on_a_hub_that_never_answers_it_only_as_long_as_its_close_bound(
    world: Sockets, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A bound of a fraction of a second, so the test waits out no second of the machine's time. A hub asleep reads
    # nothing, so it never answers the close: the host's stop waits that long on it, never aiohttp's ten seconds.
    monkeypatch.setattr(hostlink, "CLOSE_SECONDS", 0.2)
    host, hub = await world.connected()
    async with asyncio.timeout(5):
        await host.close(Closing(CloseCode.GOING_AWAY, "the host's agent stopped"))
    assert await hub.receive() == Closed(CloseCode.GOING_AWAY, "the host's agent stopped")
