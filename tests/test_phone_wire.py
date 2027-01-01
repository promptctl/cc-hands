"""The phone HTTP provider, run separately from the browser consumer of the same fixtures."""

import asyncio
import json
import ssl
from collections.abc import AsyncGenerator, Awaitable, Mapping
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import NotRequired, Protocol, TypedDict, cast, override
from urllib.parse import urlsplit

import pytest
from aiohttp import web
from aiohttp.base_protocol import BaseProtocol
from aiohttp.streams import StreamReader
from aiohttp.test_utils import make_mocked_request
from aiortc import RTCSessionDescription

from hands.client import pairing as native_pairing
from hands.client.pairing import Pairing, read_link, save_pairing
from hands.core.bearer import bearer
from hands.sessions.wide import Begun
from hands.virtualclock import VirtualClock
from hands.voice.bearerroute import PAIRING
from hands.voice.pairing import REDEEM, VALID_FOR, Grant, Invitation
from hands.voice.phone import Offer
from hands.voice.phonepage import phone_routes
from hands.voice.wifi import Wifi
from hands.voice.wifi import routes as wifi_routes


class WireRequest(TypedDict):
    method: str
    path: str
    headers: dict[str, str]
    body: NotRequired[dict[str, object]]


class WireResponse(TypedDict):
    status: int
    headers: NotRequired[dict[str, str]]
    body: dict[str, object] | str | None


class Exchange(TypedDict):
    request: WireRequest
    response: WireResponse


class Router(Protocol):
    def resolve(self, request: web.Request) -> Awaitable[web.UrlMappingMatchInfo]: ...


class Peer(asyncio.Transport):
    def __init__(self, address: str) -> None:
        super().__init__()
        self.address = address

    @override
    def get_extra_info(self, name: str, default: object = None) -> object:
        return (self.address, 12345) if name == "peername" else default


async def routed(
    app: web.Application, method: str, path: str, headers: Mapping[str, str],
    body: dict[str, object] | None = None, *, loopback: bool = False,
) -> web.Response:
    loop = asyncio.get_running_loop()
    payload = StreamReader(BaseProtocol(loop), 2**16, loop=loop)
    if body is not None:
        _ = payload.feed_data(json.dumps(body).encode())
    payload.feed_eof()
    message = make_mocked_request(
        method, path, headers=headers, app=app, payload=payload,
        transport=Peer("127.0.0.1" if loopback else "192.0.2.20"),
    )
    router: Router = app.router
    match = await router.resolve(message)
    response = await match.handler(message)
    assert isinstance(response, web.Response)
    return response


class Calls:
    def __init__(self, answer_sdp: str) -> None:
        self.answer_sdp = answer_sdp
        self.offers: list[tuple[Offer, str, Begun, Grant | None]] = []
        self.disconnected: list[Grant] = []

    async def answer(
        self, offer: Offer, remote: str, began: Begun, *, grant: Grant | None = None
    ) -> RTCSessionDescription:
        self.offers.append((offer, remote, began, grant))
        return RTCSessionDescription(sdp=self.answer_sdp, type="answer")

    def disconnect(self, grant: Grant) -> asyncio.Future[None]:
        self.disconnected.append(grant)
        done: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        done.set_result(None)
        return done

    async def stop(self) -> None:
        raise AssertionError("The route contract does not run the listener")


def compare_json(response: web.Response, expected: object, *opaque: str) -> dict[str, str]:
    assert response.content_type == "application/json"
    assert isinstance(expected, dict)
    body = cast(dict[str, object], expected)
    value = cast(dict[str, object], json.loads(response.text or ""))
    identifiers: dict[str, str] = {}
    for field in opaque:
        identifier = value[field]
        assert isinstance(identifier, str)
        assert identifier, field
        identifiers[field] = identifier
    assert {**value, **{field: body[field] for field in opaque}} == body
    return identifiers


async def test_the_phone_serves_its_microphone_worklet_module() -> None:
    app = web.Application()
    _ = app.add_routes(phone_routes(VirtualClock(), Calls("answer-sdp"), "desktop-fixture", lambda _: None))
    router: Router = app.router
    request = make_mocked_request("GET", "/microphone-worklet.js", app=app)
    match = await router.resolve(request)
    response = await match.handler(request)

    assert isinstance(response, web.Response)
    assert (response.status, response.content_type) == (200, "text/javascript")
    assert response.headers["Cache-Control"] == "no-store"
    assert response.body


async def test_phone_routes_supply_the_browser_contract() -> None:
    wire = cast(
        dict[str, Exchange], json.loads(Path(__file__).with_name("fixtures").joinpath("phone_wire.json").read_text())
    )
    clock = VirtualClock(datetime(2026, 1, 1, tzinfo=UTC))
    wifi = Wifi(clock, started="run-fixture", addresses=lambda: ["192.0.2.10", "192.0.2.11"])
    calls = Calls("answer-sdp")
    app = web.Application()
    app[PAIRING] = wifi.pairing
    _ = app.add_routes(
        [
            *wifi_routes(wifi, "desktop-fixture", lambda _: None, calls.disconnect),
            *phone_routes(clock, calls, "desktop-fixture", lambda _: None),
        ]
    )

    # [LAW:effects-at-boundaries] The fixture names opaque credentials. In the provider replay, use what the real route issued.
    issued: dict[str, str] = {}

    async def exchange(name: str, *, send: str | None = None, loopback: bool = False) -> web.Response:
        request = wire[send or name]["request"]
        expected = wire[name]["response"]
        headers = {
            "Host": "127.0.0.1:47616",
            **{key: issued.get(value, value) for key, value in request["headers"].items()},
        }
        response = await routed(
            app, request["method"], request["path"], headers, request.get("body"), loopback=loopback,
        )
        assert response.status == expected["status"], (name, response.status, response.text)
        for header, value in expected.get("headers", {}).items():
            assert response.headers.get(header) == value, (name, header)
        body = expected["body"]
        if body is None:
            assert not response.body
        if isinstance(body, str):
            assert response.content_type == "text/plain"
            wording = response.text
            assert wording
            if expected["status"] >= 400:
                assert body.casefold() in wording.casefold(), (name, wording)
        return response

    invite = await exchange("invite", loopback=True)
    picked = compare_json(invite, wire["invite"]["response"]["body"], "reference", "code")
    assert picked["code"].startswith("join.")
    issued["fixture-reference"] = picked["reference"]
    issued["Bearer join.fixture"] = f"Bearer {picked['code']}"
    joined = await exchange("join")
    assert joined.text is not None
    assert joined.text.startswith("phone.")
    issued["Bearer phone.fixture"] = f"Bearer {joined.text}"
    _ = await exchange("spent")
    _ = await exchange("paired")

    take = compare_json(await exchange("take"), wire["take"]["response"]["body"], "call")
    resume = compare_json(await exchange("resume"), wire["resume"]["response"]["body"], "call")
    assert take["call"] != resume["call"]
    _ = await exchange("wrong_run", loopback=True)
    _ = await exchange("wrong_reference", loopback=True)
    assert calls.disconnected == []
    _ = await exchange("paired")
    _ = await exchange("revoke", loopback=True)
    _ = await exchange("revoked")
    _ = await exchange("revoked", send="resume")
    _ = await exchange("wrong_reference", send="revoke", loopback=True)

    [disconnected] = calls.disconnected
    for name, (offer, remote, began, grant), reply in zip(("take", "resume"), calls.offers, (take, resume), strict=True):
        assert {
            "sdp": offer.sdp, "type": offer.type, "rate": offer.rate,
            "page": offer.asked.page, "claim": offer.asked.claim, "device": offer.asked.device,
            "readback": "pcm" if offer.asked.drains else None, "gesture": "arm" if offer.asked.arms else None,
        } == wire[name]["request"].get("body")
        assert remote == "192.0.2.20"
        assert reply["call"] == began.span.traceparent
        assert grant is disconnected
    assert disconnected.token == joined.text
    assert not disconnected.active


async def test_a_native_invitation_is_saved_as_a_reusable_grant(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    clock = VirtualClock(datetime(2026, 1, 1, tzinfo=UTC))
    hosts: dict[str, web.Application] = {}
    exchanges: list[str] = []
    saved: list[Pairing] = []

    def offer_link(address: str) -> tuple[Invitation, Calls, web.Application]:
        wifi = Wifi(clock, addresses=lambda: [address])
        invite = wifi.offer(47616)
        assert isinstance(invite, Invitation)
        calls = Calls("answer-sdp")
        app = web.Application()
        app[PAIRING] = wifi.pairing
        _ = app.add_routes([
            *wifi_routes(wifi, "desktop-fixture", lambda _: None, calls.disconnect),
            *phone_routes(clock, calls, "desktop-fixture", lambda _: None),
        ])
        hosts[invite.address] = app
        return invite, calls, app

    class Reply:
        def __init__(self, response: web.Response) -> None:
            self.status = response.status
            self._text = response.text or ""

        async def text(self) -> str:
            return self._text

    class Session:
        @asynccontextmanager
        async def post(
            self, url: str, *, headers: dict[str, str], ssl: ssl.SSLContext, allow_redirects: bool,
        ) -> AsyncGenerator[Reply]:
            address = urlsplit(url)
            assert ssl.check_hostname and not allow_redirects
            exchanges.append(address.path)
            origin = f"{address.scheme}://{address.netloc}"
            yield Reply(await routed(hosts[origin], "POST", address.path, headers))

    @asynccontextmanager
    async def session() -> AsyncGenerator[Session]:
        yield Session()

    monkeypatch.setattr(native_pairing.aiohttp, "ClientSession", session)
    invite, calls, hub = offer_link("192.0.2.10")
    authority = tmp_path / "hub-ca.pem"
    confirmed = await save_pairing(read_link(invite.link), saved.append, authority, clock)
    assert saved == [confirmed]
    assert confirmed.token != invite.code

    with pytest.raises(ValueError, match="Disconnect the existing pairing"):
        _ = Pairing.read(invite.link)
    expired, _, _ = offer_link("192.0.2.11")
    clock.advance(VALID_FOR.total_seconds())
    with pytest.raises(ValueError, match="copy a fresh link"):
        _ = await save_pairing(read_link(expired.link), saved.append, authority, clock)

    unsaved, _, _ = offer_link("192.0.2.12")

    def keychain_failed(_pair: Pairing) -> None:
        raise RuntimeError("Keychain is locked.")

    with pytest.raises(RuntimeError, match="couldn't save it.*Disconnect the existing pairing"):
        _ = await save_pairing(read_link(unsaved.link), keychain_failed, authority, clock)
    assert saved == [confirmed]
    # Connect and reconnect use the stored grant through the same offer route that rejected the invitation.
    restored = Pairing.read(f"{saved[0].origin}/#{saved[0].token}")
    template = {"page": "mac-page", "device": "mac", "rate": 16000, "type": "offer", "sdp": "test-sdp"}
    denied = await routed(hub, "POST", "/offer", {"Authorization": bearer(invite.code)}, {**template, "claim": "take"})
    assert denied.status == 401
    for claim in ("take", "resume"):
        connected = await routed(
            hub, "POST", "/offer", {"Authorization": bearer(restored.token)}, {**template, "claim": claim},
        )
        assert connected.status == 200
    assert [each.asked.claim for each, _, _, _ in calls.offers] == ["take", "resume"]
    first, second = [grant for _, _, _, grant in calls.offers]
    assert first is not None and first is second and first.token == restored.token
    assert exchanges == [REDEEM, REDEEM, REDEEM]
