"""One invitation, one browser and one live Mac. Force the order of changes while work is outstanding."""

import asyncio
from collections.abc import Awaitable, Coroutine
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
from aiohttp import web
from aiohttp.test_utils import make_mocked_request
from aiortc import RTCPeerConnection, RTCSessionDescription
from test_completed_answers import Gate
from test_wifi import NetworkAtDesk

from hands.core.bearer import bearer
from hands.sessions.wide import begun
from hands.virtualclock import VirtualClock
from hands.voice import phone as calls
from hands.voice.bearerroute import PAIRING, Handler, bearer_only
from hands.voice.floorcontrol import FloorControl
from hands.voice.pairing import VALID_FOR, Grant, Invitation, Paired, Pairing
from hands.voice.phone import Asked, CallDeclined, Offer, Phone
from hands.voice.phonepage import Calls
from hands.voice.wifi import Unavailable, offer

ADDRESS = "https://phone.test:47616"


def issued(pairing: Pairing) -> Invitation:
    invite = pairing.invite(ADDRESS)
    assert isinstance(invite, Invitation)
    return invite


def test_a_scan_spends_the_code_and_only_its_own_revoke_can_end_access() -> None:
    clock = VirtualClock()
    pairing = Pairing(clock)
    first = issued(pairing)
    assert pairing.redeem("") is None
    assert pairing.redeem(bearer(first.code + "0")) is None
    clock.advance(VALID_FOR.total_seconds())
    assert pairing.redeem(bearer(first.code)) is None
    withdrawn = issued(pairing)
    assert pairing.revoke(withdrawn.reference) is None
    assert pairing.redeem(bearer(withdrawn.code)) is None
    live = issued(pairing)
    grant = pairing.redeem(bearer(live.code))
    assert grant is not None
    assert pairing.redeem(bearer(live.code)) is None
    assert pairing.invite(ADDRESS) == Paired(live.reference)
    assert grant.token not in repr(grant)
    assert live.code not in repr(live)
    with pytest.raises(ValueError, match="no longer available"):
        _ = pairing.revoke(withdrawn.reference)
    assert grant.active
    assert pairing.revoke(live.reference) is grant
    assert not grant.active


async def test_an_address_prepared_across_revocation_cannot_issue_another_code(tmp_path: Path) -> None:
    desk = NetworkAtDesk(tmp_path)
    wifi = desk.service
    first = await offer(wifi, 47616)
    assert isinstance(first, Invitation)
    assert await offer(wifi, 47616) == first
    desk.ips = ["10.0.1.55"]
    desk.issuer.gate = Gate()
    pending: Coroutine[object, object, Invitation | Paired] = offer(wifi, 47616)
    check = asyncio.create_task(pending)
    await desk.issuer.gate.reached
    assert wifi.pairing.revoke(first.reference) is None
    desk.issuer.gate.released.set_result(None)
    with pytest.raises(Unavailable, match="changed"):
        _ = await check
    assert wifi.pairing.current is None
    next_code = await offer(wifi, 47616)
    assert isinstance(next_code, Invitation)
    assert first.address != next_code.address


async def test_a_private_response_is_withheld_when_its_reader_was_disconnected() -> None:
    clock, app, gate = VirtualClock(), web.Application(), Gate()
    pairing = Pairing(clock)
    app[PAIRING] = pairing
    scan = issued(pairing)
    grant = pairing.redeem(bearer(scan.code))
    assert grant is not None
    request = make_mocked_request("GET", "/private", headers={"Authorization": bearer(grant.token)}, app=app)

    async def private(_request: web.Request) -> web.Response:
        gate.reached.set_result(None)
        await gate.released
        return web.Response(text="private")

    handler: Handler = private
    protected = bearer_only(clock, "test.private", lambda _: None, "installation")(handler)
    waiting = asyncio.ensure_future(protected(request))
    await gate.reached
    assert pairing.revoke(scan.reference) is grant
    gate.released.set_result(None)
    assert (await waiting).status == 401
    assert (await protected(request)).status == 401


class Negotiation:
    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.clock = VirtualClock()
        self.desk = FloorControl(self.clock, lambda _: None)
        self.calls: Calls = Phone(self.clock, self.desk, 16000, 24000, lambda _: None, lambda: False)
        self.pairing = Pairing(self.clock)
        self.scan = issued(self.pairing)
        grant = self.pairing.redeem(bearer(self.scan.code))
        assert grant is not None
        self.grant = grant
        self.answering = Gate()
        self.closures: list[AsyncMock] = []
        monkeypatch.setattr(calls, "RTCPeerConnection", self.peer)

    def peer(self, _configuration: object) -> Mock:
        peer = Mock(spec=RTCPeerConnection)
        close = AsyncMock()
        self.closures.append(close)
        peer.close = close
        peer.setRemoteDescription = AsyncMock()
        peer.createAnswer = self.description
        peer.setLocalDescription = AsyncMock()
        peer.localDescription = RTCSessionDescription("answer", "answer")
        return peer

    def description(self) -> Awaitable[RTCSessionDescription]:
        async def complete() -> RTCSessionDescription:
            if not self.answering.reached.done():
                self.answering.reached.set_result(None)
                await self.answering.released
            return RTCSessionDescription("answer", "answer")

        return complete()

    def answer(self, page: str, grant: Grant | None) -> Awaitable[RTCSessionDescription | CallDeclined]:
        proposal = Offer("offer", "offer", 48000, Asked(page, "take"))
        return self.calls.answer(proposal, "test", begun(self.clock), grant=grant)

    def withdraw(self) -> Awaitable[None]:
        assert self.pairing.revoke(self.scan.reference) is self.grant
        return self.calls.disconnect(self.grant)


async def test_revoked_while_answering_cannot_take_the_phone_from_a_legacy_client(monkeypatch: pytest.MonkeyPatch) -> None:
    desk = Negotiation(monkeypatch)
    old = asyncio.ensure_future(desk.answer("old", desk.grant))
    await desk.answering.reached
    await desk.withdraw()
    assert isinstance(await desk.answer("native", None), RTCSessionDescription)
    desk.answering.released.set_result(None)
    assert await old == CallDeclined()
    assert not desk.desk.gate.at_phone
    first, native = desk.closures
    first.assert_awaited_once()
    native.assert_not_awaited()


async def test_competing_page_cannot_take_an_offer_and_revoke_retires_it_before_arrival(monkeypatch: pytest.MonkeyPatch) -> None:
    desk = Negotiation(monkeypatch)
    desk.answering.released.set_result(None)
    assert isinstance(await desk.answer("paired", desk.grant), RTCSessionDescription)
    assert await desk.answer("second", desk.grant) == CallDeclined()
    original, other = desk.closures
    original.assert_not_awaited()
    other.assert_awaited_once()
    await desk.withdraw()
    original.assert_awaited_once()
    assert not desk.desk.gate.at_phone


async def test_stopping_the_service_does_not_wait_for_dns(tmp_path: Path) -> None:
    desk = NetworkAtDesk(tmp_path)
    desk.issuer.gate = Gate()
    pending: Coroutine[object, object, Invitation | Paired] = offer(desk.service, 47616)
    check = asyncio.create_task(pending)
    await desk.issuer.gate.reached
    desk.service.stop()
    with pytest.raises(asyncio.CancelledError):
        _ = await check
    assert desk.service.pairing.current is None
    with pytest.raises(Unavailable, match="changed"):
        _ = await offer(desk.service, 47616)


async def test_disconnect_before_the_last_byte_stops_a_control_from_acting() -> None:
    clock, app, gate = VirtualClock(), web.Application(), Gate()
    pairing = Pairing(clock)
    app[PAIRING] = pairing
    scan = issued(pairing)
    grant = pairing.redeem(bearer(scan.code))
    assert grant is not None

    async def read() -> bytes:
        if gate.reached.done():
            return b""
        gate.reached.set_result(None)
        await gate.released
        return b'{"turn":"turn-1"}'

    def piece() -> Awaitable[bytes]:
        return read()

    payload = Mock(readany=piece)
    request = make_mocked_request(
        "POST", "/brain/stop", headers={"Authorization": bearer(grant.token)}, app=app, payload=payload,
    )
    actions: list[str] = []

    async def stop(_request: web.Request) -> web.Response:
        actions.append("stop")
        return web.Response()

    handler: Handler = stop
    protected = bearer_only(clock, "brain.stop", lambda _: None, "installation")(handler)
    waiting = asyncio.ensure_future(protected(request))
    await gate.reached
    assert pairing.revoke(scan.reference) is grant
    gate.released.set_result(None)
    assert (await waiting).status == 401
    assert actions == []


def test_stopping_the_listener_ends_the_tab_and_any_unspent_invitation(tmp_path: Path) -> None:
    for connected in (False, True):
        service = NetworkAtDesk(tmp_path).service
        scan = issued(service.pairing)
        grant = service.pairing.redeem(bearer(scan.code)) if connected else None
        service.stop()
        assert service.pairing.current is None
        assert service.pairing.redeem(bearer(scan.code)) is None
        if connected:
            assert grant is not None
            assert not grant.active
