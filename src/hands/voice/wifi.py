"""One trusted phone address for the Mac's current network. All project traffic stays on the Mac."""

import asyncio
import datetime
import ssl
from collections.abc import Awaitable, Callable, Coroutine
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import aiohttp
from aiohttp import web
from aiohttp.abc import AbstractResolver
from cryptography import x509
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec

from hands.clock import Clock
from hands.core.bearer import bearer
from hands.sessions.audit import Record
from hands.sessions.files import replace_whole
from hands.sessions.home import Home
from hands.sessions.payload import Payload, Rejected
from hands.sessions.wide import annotate, fail
from hands.voice.bearerroute import Handler, bearer_only
from hands.voice.pairing import RESCAN, Grant, Invitation, Paired, Pairing
from hands.voice.phoneaddress import PHONE_PORT, lan_addresses, server_context
from hands.voice.wifiname import Network, renew_at, requested_name, signing_request

ZONE = "HANDS_PHONE_ZONE"
PREPARE = "/phone/wifi"
REDEEM = "/phone/join"
STALE = "The phone connection changed. Choose Connect phone again."
PROBE = "/phone/listener"
SERVICE_SECONDS = 120
SAME_WIFI = "Keep the Mac awake and put both devices on the same Wi-Fi. Guest networks may block connections between devices."
NETWORK_CHANGED = "The Mac changed networks. Open Connect phone again for a new code."
PROVIDER_DOWN = "Hands couldn’t reach the phone address service. Check the Mac’s internet connection and try again."
UNREACHABLE = "The Mac couldn’t open its Wi-Fi address. Some networks block local addresses in DNS. Try another Wi-Fi network."
INVALID = "Hands couldn’t verify the phone address. Check the Mac’s date and time and try again."


class Unavailable(Exception):
    """What to do when the Mac cannot offer a working address."""


@dataclass(frozen=True)
class Identity:
    key: Path
    csr: str
    wildcard: str


def identity(directory: Path, zone: str) -> Identity:
    path = directory / "wifi.key"
    if path.exists():
        private = serialization.load_pem_private_key(path.read_bytes(), None)
        if not isinstance(private, ec.EllipticCurvePrivateKey):
            raise ValueError("Expected the Wi-Fi key.")
    else:
        private = ec.generate_private_key(ec.SECP256R1())
        pem = private.private_bytes(
            serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
        )
        replace_whole(path, pem.decode("ascii"), 0o600)
    csr = signing_request(zone, private)
    return Identity(path, csr.public_bytes(serialization.Encoding.PEM).decode("ascii"), requested_name(zone, csr))


@dataclass(frozen=True)
class Chain:
    context: ssl.SSLContext
    ends: datetime.datetime
    renew: datetime.datetime

    def current(self, now: datetime.datetime) -> bool:
        return now < self.ends


def load(cert: Path, mac: Identity, now: datetime.datetime) -> Chain:
    leaf = x509.load_pem_x509_certificate(cert.read_bytes())
    names = leaf.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    start, end = leaf.not_valid_before_utc, leaf.not_valid_after_utc
    if not start <= now < end or x509.DNSName(mac.wildcard) not in names:
        raise Unavailable(INVALID)
    return Chain(server_context(cert, mac.key), end, renew_at(leaf))


Publish = Callable[[Identity, Network, bool], Awaitable[str | None]]
Probe = Callable[[str, str], Awaitable[None]]


class Text(Protocol):
    def text(self) -> Awaitable[str]: ...


async def body(response: Text) -> str:
    return await response.text()


async def publish(mac: Identity, network: Network, issue: bool) -> str | None:
    zone = mac.wildcard.split(".", 2)[2]
    request = {"csr": mac.csr, "addresses": network.addresses, "issue": issue}
    try:
        async with (
            aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=SERVICE_SECONDS)) as client,
            client.post(f"https://{zone}/v1/address", json=request) as response,
        ):
            if response.status == 429:
                raise Unavailable("The phone address service is busy. Try again later.")
            response.raise_for_status()
            return await body(response) if issue else None
    except (aiohttp.ClientError, TimeoutError) as error:
        raise Unavailable(PROVIDER_DOWN) from error


async def probe(
    address: str, listener: str, *, trust: ssl.SSLContext | None = None, resolver: AbstractResolver | None = None,
) -> None:
    """Check DNS, the normal trusted chain and the service actually reached, without sending a bearer."""
    try:
        async with (
            aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=8), connector=aiohttp.TCPConnector(resolver=resolver),
            ) as client,
            client.get(address + PROBE, ssl=trust or True, allow_redirects=False) as response,
        ):
            if response.status != 200 or await body(response) != listener:
                raise Unavailable("Another listener answered. Reopen Connect phone on this Mac.")
    except aiohttp.ClientConnectorCertificateError as error:
        raise Unavailable(INVALID) from error
    except (aiohttp.ClientError, TimeoutError) as error:
        raise Unavailable(UNREACHABLE) from error


@dataclass(frozen=True)
class Route:
    host: str
    chain: Chain


class Wifi:
    """The TLS listener owns both installation and publication of the name it offers."""

    def __init__(
        self, clock: Clock, directory: Path, zone: str, *,
        started: str | None = None,
        addresses: Callable[[], list[str]] = lan_addresses, register: Publish = publish, check: Probe = probe,
    ) -> None:
        self.clock = clock
        self.started = started
        self.pairing = Pairing(clock)
        self.directory = directory
        self.zone = zone
        self.addresses = addresses
        self.register = register
        self.check = check
        self.listener = clock.token(12)
        self.lock = asyncio.Lock()
        self.route: Route | None = None
        self.verified_host: str | None = None
        self.pending: set[asyncio.Task[str]] = set()
        self.closed = False

    def stop(self) -> None:
        # Quit must not wait out a DNS challenge. The server still drains ordinary page work.
        self.closed = True
        if current := self.pairing.current:
            _ = self.pairing.revoke(current.reference)
        for checking in self.pending:
            _ = checking.cancel()

    def context(self, name: str | None) -> ssl.SSLContext | None:
        if self.route and name == self.route.host and self.route.chain.current(self.clock.wall()):
            return self.route.chain.context
        return None


async def prepare(wifi: Wifi, port: int) -> str:
    async with wifi.lock:
        network = Network.wired_or_wifi(wifi.addresses())
        if not network.addresses:
            raise Unavailable(SAME_WIFI)
        try:
            mac = identity(wifi.directory, wifi.zone)
            return await _prepare(wifi, mac, network, port)
        except OSError as error:
            raise Unavailable("Check access to the Hands data folder and try again.") from error
        except (ValueError, x509.ExtensionNotFound) as error:
            raise Unavailable(INVALID) from error


async def _prepare(wifi: Wifi, mac: Identity, network: Network, port: int) -> str:
    host = network.host(mac.wildcard)
    address = f"https://{host}:{port}"
    saved = wifi.directory / "wifi.crt"
    chain: Chain | None = None
    if saved.exists():
        try:
            chain = load(saved, mac, wifi.clock.wall())
        except (ValueError, ssl.SSLError, Unavailable, x509.ExtensionNotFound):
            # A changed key, domain or expired chain requires fresh issuance.
            chain = None
    issue = chain is None or wifi.clock.wall() >= chain.renew
    fresh: str | None = None
    provider_error: Unavailable | None = None
    if issue or wifi.verified_host != host:
        try:
            fresh = await wifi.register(mac, network, issue)
        except Unavailable as error:
            if chain is None:
                raise
            provider_error = error
            # DNS may still be good and the last chain valid. Check both below.
        if fresh is not None:
            candidate = wifi.directory / "wifi.next"
            replace_whole(candidate, fresh, 0o600)
            chain = load(candidate, mac, wifi.clock.wall())
    if chain is None:
        raise Unavailable(INVALID)
    # [LAW:no-ambient-temporal-coupling] Neither issuance nor DNS lookup pins the Mac's network.
    previous = wifi.route
    # A failed lookup invalidates publication, even when the old listener can still serve a cached address.
    wifi.verified_host = None
    wifi.route = Route(host, chain)
    try:
        try:
            await wifi.check(address, wifi.listener)
        except Unavailable as error:
            if provider_error:
                raise provider_error from error
            raise
        if network != Network.wired_or_wifi(wifi.addresses()):
            raise Unavailable(NETWORK_CHANGED)
        if fresh is not None:
            replace_whole(saved, fresh, 0o600)
    except BaseException:
        wifi.route = previous
        raise
    wifi.verified_host = host
    return address


async def offer(wifi: Wifi, port: int) -> Invitation | Paired:
    if wifi.closed:
        raise Unavailable(STALE)
    pairing = wifi.pairing
    if isinstance(pairing.current, Paired):
        return pairing.current
    revision = pairing.revision
    checking: Coroutine[object, object, str] = prepare(wifi, port)
    pending = asyncio.create_task(checking)
    wifi.pending.add(pending)
    try:
        address = await pending
    finally:
        wifi.pending.remove(pending)
    if wifi.closed or pairing.revision != revision:
        raise Unavailable(STALE)
    return pairing.invite(address)


Disconnect = Callable[[Grant], Awaitable[None]]


def routes(wifi: Wifi, token: str, record: Record, disconnect: Disconnect) -> list[web.RouteDef]:
    async def identify(_request: web.Request) -> web.Response:
        return web.Response(text=wifi.listener, headers={"Cache-Control": "no-store"})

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
            result = await offer(wifi, request.url.port or 443)
        except Unavailable as error:
            fail(str(error))
            return web.Response(status=503, text=str(error))
        annotate(paired=isinstance(result, Paired))
        details = {"reference": result.reference}
        if isinstance(result, Invitation):
            details.update(address=result.address, code=result.code, expires=result.expires.isoformat())
        return web.json_response(details, headers={"Cache-Control": "no-store"})

    probe_listener: Handler = identify
    request_address: Handler = connect
    scan: Handler = redeem
    status: Handler = active
    paired = bearer_only(wifi.clock, "phone.paired", record, token)
    authorized = bearer_only(wifi.clock, "phone.address", record, token, local=True)
    return [
        web.get(PROBE, probe_listener), web.post(PREPARE, authorized(request_address)),
        web.post(REDEEM, scan), web.get("/phone/paired", paired(status)),
    ]


async def current(
    home: Home, token: str, *, port: int = PHONE_PORT, started: str | None = None, revoke: str | None = None,
) -> Invitation | Paired | None:
    """Only the installation can show a private code or revoke the pairing it was shown."""
    headers = {"Authorization": bearer(token)}
    if started is not None:
        headers["Hands-Run"] = started
    if revoke:
        headers["Hands-Revoke"] = revoke
    try:
        context = ssl.create_default_context(cafile=home.phone / "own.crt")
        async with (
            aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=SERVICE_SECONDS + 15)) as client,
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
                return Invitation(
                    reference, state.text("address"), datetime.datetime.fromisoformat(state.text("expires")),
                    state.text("code"),
                )
    except (OSError, aiohttp.ClientError, Rejected, ValueError) as error:
        raise Unavailable("Open Hands and wait for voice to start, then try Connect phone again.") from error
    raise Unavailable("Reopen Hands to get a new phone address.")
