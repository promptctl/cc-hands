"""Direct phone invitations on the Mac's running HTTPS listener."""

import datetime
import ssl
from collections.abc import Awaitable, Callable
from typing import Protocol

import aiohttp
from aiohttp import web

from hands.clock import Clock
from hands.core.bearer import bearer
from hands.sessions.audit import Record
from hands.sessions.home import Home
from hands.sessions.payload import Payload, Rejected
from hands.sessions.wide import annotate, fail
from hands.voice.bearerroute import Handler, bearer_only
from hands.voice.pairing import RESCAN, Grant, Invitation, Paired, Pairing
from hands.voice.pairing import REDEEM as REDEEM
from hands.voice.phoneaddress import Tailnet, lan_addresses, page_addresses

PREPARE = "/phone/wifi"
STALE = "The phone connection changed. Choose Connect phone again."
SAME_WIFI = "Keep the Mac awake and put both devices on the same Wi-Fi or use Tailscale on both."


class Unavailable(Exception):
    """What to do when the Mac cannot offer a working address."""


class Wifi:
    def __init__(
        self, clock: Clock, *, started: str | None = None, addresses: Callable[[], list[str]] = lan_addresses,
    ) -> None:
        self.clock = clock
        self.started = started
        self.pairing = Pairing(clock)
        self.addresses = addresses
        self.served: Callable[[], Tailnet | None] = lambda: None
        self.closed = False

    def stop(self) -> None:
        self.closed = True
        if current := self.pairing.current:
            _ = self.pairing.revoke(current.reference)

    def offer(self, port: int) -> Invitation | Paired:
        # [LAW:no-ambient-temporal-coupling] All routes share one redeemable invitation.
        # There is no wait for Tailscale or other work between reading the network and issuing it.
        if self.closed:
            raise Unavailable(STALE)
        if isinstance(self.pairing.current, Paired):
            return self.pairing.current
        served = self.served()
        name = served.name if served and self.clock.wall() < served.not_after else None
        addresses = page_addresses(name, self.addresses(), port)
        if not addresses:
            raise Unavailable(SAME_WIFI)
        return self.pairing.invite(addresses[0], *addresses[1:])


class Text(Protocol):
    def text(self) -> Awaitable[str]: ...


async def body(response: Text) -> str:
    return await response.text()


Disconnect = Callable[[Grant], Awaitable[None]]


def routes(wifi: Wifi, token: str, record: Record, disconnect: Disconnect) -> list[web.RouteDef]:
    async def active(_request: web.Request) -> web.Response:
        return web.Response(status=204)

    async def redeem(request: web.Request) -> web.Response:
        grant = wifi.pairing.redeem(request.headers.get("Authorization", ""))
        if grant is None:
            return web.Response(status=401, text=RESCAN)
        return web.Response(text=grant.token, headers={"Cache-Control": "no-store"})

    async def connect(request: web.Request) -> web.Response:
        if request.remote != "127.0.0.1":
            return web.Response(status=403)
        started = request.headers.get("Hands-Run")
        if started is not None and started != wifi.started:
            return web.Response(status=409, text=STALE)
        if reference := request.headers.get("Hands-Revoke"):
            try:
                grant = wifi.pairing.revoke(reference)
            except ValueError:
                return web.Response(status=409, text=STALE)
            if grant:
                await disconnect(grant)
            annotate(disconnected=True)
            return web.Response(status=204)
        try:
            result = wifi.offer(request.url.port or 443)
        except Unavailable as error:
            fail(str(error))
            return web.Response(status=503, text=str(error))
        annotate(paired=isinstance(result, Paired))
        details: dict[str, object] = {"reference": result.reference}
        if isinstance(result, Invitation):
            details.update(
                address=result.address, alternatives=result.alternatives,
                code=result.code, expires=result.expires.isoformat(),
            )
        return web.json_response(details, headers={"Cache-Control": "no-store"})

    request_address: Handler = connect
    scan: Handler = redeem
    status: Handler = active
    paired = bearer_only(wifi.clock, "phone.paired", record, token)
    authorized = bearer_only(wifi.clock, "phone.address", record, token, local=True)
    return [
        web.post(PREPARE, authorized(request_address)),
        web.post(REDEEM, scan), web.get("/phone/paired", paired(status)),
    ]


async def current(
    home: Home, token: str, *, port: int | None = None, started: str | None = None, revoke: str | None = None,
) -> Invitation | Paired | None:
    """Only the installation can show a private code or revoke the pairing it was shown."""
    if port is None:
        port = home.phone_port
    headers = {"Authorization": bearer(token)}
    if started is not None:
        headers["Hands-Run"] = started
    if revoke:
        headers["Hands-Revoke"] = revoke
    try:
        context = ssl.create_default_context(cafile=home.phone / "own.crt")
        async with (
            aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=5)) as client,
            client.post(f"https://127.0.0.1:{port}{PREPARE}", ssl=context,
                        headers=headers, allow_redirects=False) as response,
        ):
            if response.status in (409, 503):
                raise Unavailable(await body(response))
            if response.status == 204 and revoke:
                return None
            if response.status == 200 and not revoke:
                state = Payload.parse((await body(response)).encode())
                reference = state.text("reference")
                if state.optional_text("code") is None:
                    return Paired(reference)
                alternatives: list[str] = []
                for address in state.items("alternatives"):
                    if not isinstance(address, str):
                        raise Rejected("Expected a phone address.")
                    alternatives.append(address)
                return Invitation(
                    reference, state.text("address"), datetime.datetime.fromisoformat(state.text("expires")),
                    state.text("code"), tuple(alternatives),
                )
    except (OSError, aiohttp.ClientError, Rejected, ValueError) as error:
        raise Unavailable("Open Hands and wait for voice to start, then try Connect phone again.") from error
    raise Unavailable("Reopen Hands to get a new phone address.")
