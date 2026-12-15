"""A phone address belongs to the listener the person requested it from, across renewal and changes of network."""

import asyncio
import datetime
import json
import ssl
from collections.abc import Awaitable, Coroutine
from pathlib import Path
from urllib.parse import urlsplit

import pytest
from aiohttp import web
from cryptography import x509
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec
from phone_issuer import Order, order, registration
from test_completed_answers import Gate

from hands.clock import Clock
from hands.core.bearer import bearer
from hands.sessions.authority import signed
from hands.virtualclock import VirtualClock
from hands.voice import wifi
from hands.voice.pairing import Invitation
from hands.voice.wifi import offer, prepare
from hands.voice.wifiname import Network

ZONE = "connect.hands.test"
DAY = 86400


class Issuer:
    def __init__(self, clock: Clock) -> None:
        self.clock = clock
        self.key = ec.generate_private_key(ec.SECP256R1())
        self.name = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, "Test phone issuer")])
        self.root = signed(
            clock, self.name, self.key.public_key(), self.name, self.key,
            (
                (x509.BasicConstraints(ca=True, path_length=0), True),
                (x509.KeyUsage(False, False, False, False, False, True, True, False, False), True),
                (x509.SubjectKeyIdentifier.from_public_key(self.key.public_key()), False),
            ),
            datetime.timedelta(hours=1), datetime.timedelta(days=365),
        )
        self.age = datetime.timedelta(hours=1)
        self.remaining = datetime.timedelta(days=90)
        self.orders: list[Order] = []
        self.offline = False
        self.published: set[str] = set()
        self.gate: Gate | None = None

    def register(self, mac: wifi.Identity, network: Network, issue: bool) -> Awaitable[str | None]:
        async def finish() -> str | None:
            request = order(ZONE, {"csr": mac.csr, "addresses": list(network.addresses), "issue": issue})
            self.orders.append(request)
            if self.gate is not None and not self.gate.reached.done():
                self.gate.reached.set_result(None)
                await self.gate.released
            if self.offline:
                raise wifi.Unavailable(wifi.PROVIDER_DOWN)
            self.published.add(request.host)
            if not request.issue:
                return None
            public = request.csr.public_key()
            assert isinstance(public, ec.EllipticCurvePublicKey)
            leaf = signed(
                self.clock, request.csr.subject, public, self.name, self.key,
                (
                    (request.csr.extensions.get_extension_for_class(x509.SubjectAlternativeName).value, True),
                    (x509.AuthorityKeyIdentifier.from_issuer_public_key(self.key.public_key()), False),
                ),
                self.age, self.remaining,
            )
            return leaf.public_bytes(serialization.Encoding.PEM).decode("ascii")

        return finish()

    def trust(self) -> ssl.SSLContext:
        return ssl.create_default_context(cadata=self.root.public_bytes(serialization.Encoding.PEM).decode("ascii"))


class NetworkAtDesk:
    def __init__(self, directory: Path) -> None:
        self.clock = VirtualClock()
        self.issuer = Issuer(self.clock)
        self.ips = ["192.168.1.22", "10.0.0.9"]
        self.unreachable = False
        self.service = wifi.Wifi(
            self.clock, directory, ZONE, addresses=lambda: self.ips, register=self.issuer.register, check=self.check,
        )

    def replace_service(self) -> None:
        self.service.stop()
        self.service = wifi.Wifi(
            self.clock, self.service.directory, ZONE,
            addresses=lambda: self.ips, register=self.issuer.register, check=self.check,
        )

    def check(self, address: str, listener: str) -> Awaitable[None]:
        async def verify() -> None:
            assert self.service.context(urlsplit(address).hostname) is not None
            assert listener == self.service.listener
            if self.unreachable or urlsplit(address).hostname not in self.issuer.published:
                raise wifi.Unavailable(wifi.UNREACHABLE)

        return verify()


async def test_a_second_mac_can_retry_the_same_order_after_an_older_client_finishes(tmp_path: Path) -> None:
    gate = Gate()
    orders: list[Order] = []

    class Request:
        def __init__(self, key: str) -> None:
            directory = tmp_path / key
            directory.mkdir()
            self.csr = wifi.identity(directory, ZONE).csr

        def read(self) -> Awaitable[bytes]:
            async def body() -> bytes:
                return json.dumps({"addresses": ["192.168.1.22"], "csr": self.csr, "issue": True}).encode()

            return body()

    def submit(request: Order) -> Awaitable[str]:
        async def issue() -> str:
            orders.append(request)
            if len(orders) == 1:
                gate.reached.set_result(None)
                await gate.released
            return "issued"

        return issue()

    first, second = Request("earlier"), Request("candidate")
    accept = registration(ZONE, submit)
    pending: asyncio.Future[web.Response] = asyncio.ensure_future(accept(first))
    await gate.reached
    try:
        assert (await accept(second)).status == 429
        assert len(orders) == 1
    finally:
        gate.released.set_result(None)
    assert (await pending).status == 200
    assert (await accept(second)).status == 200
    assert orders[0].host != orders[1].host
    assert (await accept(first)).status == 200
    assert orders[2].host == orders[0].host


async def test_switching_releases_keeps_the_route_but_never_the_paired_tab(tmp_path: Path) -> None:
    desk = NetworkAtDesk(tmp_path)
    initial = await offer(desk.service, 47616)
    assert isinstance(initial, Invitation)
    grant = desk.service.pairing.redeem(bearer(initial.code))
    assert grant
    desk.issuer.offline = True
    desk.replace_service()
    assert not grant.active
    assert desk.service.pairing.grant is None
    fresh = await offer(desk.service, 47616)
    assert isinstance(fresh, Invitation)
    assert fresh.address == initial.address
    assert desk.service.pairing.redeem(bearer(initial.code)) is None
    assert desk.service.pairing.redeem(bearer(fresh.code))
    desk.replace_service()
    desk.issuer.published.clear()
    with pytest.raises(wifi.Unavailable, match="internet connection"):
        _ = await offer(desk.service, 47616)
    assert desk.service.pairing.current is None
    desk.issuer.offline = False
    assert await prepare(desk.service, 47616) == initial.address
    assert [order.issue for order in desk.issuer.orders] == [True, False, False, False]


async def test_a_new_network_changes_the_name_without_reissuing_the_certificate(tmp_path: Path) -> None:
    desk = NetworkAtDesk(tmp_path)
    first = await prepare(desk.service, 47616)
    desk.ips.reverse()
    assert await prepare(desk.service, 47616) == first
    desk.ips = ["192.168.1.13"]
    second = await prepare(desk.service, 47616)
    assert first != second
    initial, changed = desk.issuer.orders
    assert initial.issue
    assert not changed.issue
    assert initial.network.addresses == ("10.0.0.9", "192.168.1.22")
    assert changed.network.addresses == ("192.168.1.13",)
    assert desk.service.context(initial.host) is None
    assert desk.service.context(changed.host) is not None
    desk.ips.clear()
    with pytest.raises(wifi.Unavailable, match="same Wi-Fi"):
        _ = await prepare(desk.service, 47616)


def connecting_to(desk: NetworkAtDesk) -> asyncio.Task[str]:
    pending: Coroutine[object, object, str] = prepare(desk.service, 47616)
    return asyncio.create_task(pending)


async def test_concurrent_requests_share_the_loaded_certificate(tmp_path: Path) -> None:
    desk = NetworkAtDesk(tmp_path)
    desk.issuer.gate = Gate()
    first = connecting_to(desk)
    await desk.issuer.gate.reached
    second = connecting_to(desk)
    desk.issuer.gate.released.set_result(None)
    assert await first == await second
    assert len(desk.issuer.orders) == 1


async def test_changing_network_while_waiting_cannot_return_an_obsolete_code(tmp_path: Path) -> None:
    desk = NetworkAtDesk(tmp_path)
    desk.issuer.gate = Gate()
    connecting = connecting_to(desk)
    await desk.issuer.gate.reached
    desk.ips = ["10.0.0.10"]
    desk.issuer.gate.released.set_result(None)
    with pytest.raises(wifi.Unavailable, match="changed networks"):
        _ = await connecting
    assert desk.service.route is None
    fresh = await prepare(desk.service, 47616)
    assert urlsplit(fresh).hostname == desk.issuer.orders[-1].host


async def test_provider_failure_does_not_retire_a_working_route_or_offer_an_expired_one(tmp_path: Path) -> None:
    desk = NetworkAtDesk(tmp_path)
    desk.issuer.offline = True
    with pytest.raises(wifi.Unavailable, match="internet connection"):
        _ = await prepare(desk.service, 47616)
    desk.issuer.offline = False
    address = await prepare(desk.service, 47616)
    desk.clock.advance(65 * DAY)
    desk.issuer.offline = True
    assert await prepare(desk.service, 47616) == address
    desk.clock.advance(30 * DAY)
    assert desk.service.context(urlsplit(address).hostname) is None
    with pytest.raises(wifi.Unavailable, match="internet connection"):
        _ = await prepare(desk.service, 47616)
    desk.issuer.offline = False
    assert await prepare(desk.service, 47616) == address
    assert desk.service.context(urlsplit(address).hostname) is not None
    desk.unreachable = True
    with pytest.raises(wifi.Unavailable, match="DNS"):
        _ = await prepare(desk.service, 47616)


async def test_retry_restores_missing_dns_without_retiring_the_current_certificate(tmp_path: Path) -> None:
    desk = NetworkAtDesk(tmp_path)
    address = await prepare(desk.service, 47616)
    host = urlsplit(address).hostname
    original = desk.service.context(host)
    assert original is not None
    desk.issuer.published.clear()
    with pytest.raises(wifi.Unavailable, match="DNS"):
        _ = await prepare(desk.service, 47616)
    assert desk.service.context(host) is original
    assert await prepare(desk.service, 47616) == address
    assert [request.issue for request in desk.issuer.orders] == [True, False]


async def test_registration_outage_explains_a_missing_record_on_a_new_network(tmp_path: Path) -> None:
    desk = NetworkAtDesk(tmp_path)
    original = await prepare(desk.service, 47616)
    desk.ips = ["192.168.20.109"]
    desk.issuer.offline = True
    with pytest.raises(wifi.Unavailable, match="internet connection"):
        _ = await prepare(desk.service, 47616)
    assert desk.service.context(urlsplit(original).hostname) is not None
    desk.issuer.offline = False
    assert await prepare(desk.service, 47616) != original
