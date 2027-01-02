"""A phone address belongs to the listener the person requested it from, across renewal and changes of network."""

import asyncio
import ssl
from collections.abc import Awaitable, Coroutine
from pathlib import Path

import aiohttp
import pytest
from aiohttp import web
from conftest import RealWall, events
from served import DESK
from test_draft_review import BILL, SHOP, Conversation, start

from hands.core.bearer import bearer
from hands.daemon.playerlink import request as player_request
from hands.sessions.audit import Entry
from hands.sessions.focus import focused
from hands.sessions.home import Home
from hands.sessions.payload import Payload
from hands.voice import phonepage, wifi
from hands.voice.miniplayer import MiniPlayer
from hands.voice.pairing import Grant, Invitation, Paired
from hands.voice.phoneaddress import Untailed, phone_token
from hands.voice.phonepage import serve_phone
from hands.voice.playerpage import PlayerControls
from hands.voice.sessionpicker import SessionPicker
from hands.voice.wifi import body, current

pytestmark = pytest.mark.outside


async def test_the_listener_offers_lan_while_tailscale_is_pending(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = Home(tmp_path)
    clock = RealWall()
    token = phone_token(clock, home)
    blocked: asyncio.Future[Untailed] = asyncio.Future()
    listening: asyncio.Future[None] = asyncio.Future()
    service = wifi.Wifi(clock, addresses=lambda: ["127.0.0.1", "192.168.1.2"])
    pages = web.Application()
    recorded: list[Entry] = []
    pages[phonepage.WIFI] = service
    disconnected: list[Grant] = []

    def disconnect(grant: Grant) -> Awaitable[None]:
        disconnected.append(grant)
        done: asyncio.Future[None] = asyncio.Future()
        done.set_result(None)
        return done

    _ = pages.add_routes(wifi.routes(service, token, recorded.append, disconnect))
    monkeypatch.setattr(phonepage, "PHONE_HOST", "127.0.0.1")
    monkeypatch.setattr(Home, "phone_port", 0)

    def tailnet() -> Awaitable[Untailed]:
        return blocked

    serving_task: Coroutine[object, object, None] = serve_phone(
        clock, pages, home, tailnet, recorded.append, listening=lambda: listening.set_result(None),
    )
    server = asyncio.create_task(serving_task)
    try:
        await listening
        [serving] = events(recorded, "phone.served")
        port = serving.facts["port"]
        assert isinstance(port, int)
        with pytest.raises(wifi.Unavailable):
            _ = await current(home, "wrong", port=port)
        with pytest.raises(wifi.Unavailable, match="changed"):
            _ = await current(home, token, port=port, started="earlier")
        invitation = await current(home, token, port=port)
        assert isinstance(invitation, Invitation)
        assert invitation.address == f"https://127.0.0.1:{port}"
        assert invitation.alternatives == (f"https://192.168.1.2:{port}",)
        assert await current(home, token, port=port) == invitation
        assert not blocked.done()
        # The local client trusts this installation’s certificate. Phone browser trust is a live check.
        context = ssl.create_default_context(cafile=home.phone / "own.crt")
        async with (
            aiohttp.ClientSession() as client,
            client.post(
                invitation.address + wifi.REDEEM, ssl=context, headers={"Authorization": bearer(invitation.code)},
            ) as response,
        ):
            assert response.status == 200
            access = await body(response)
        grant = service.pairing.grant
        assert grant is not None
        assert access == grant.token
        assert await current(home, token, port=port) == Paired(invitation.reference)
        with pytest.raises(wifi.Unavailable):
            _ = await current(home, grant.token, port=port, revoke=invitation.reference)
        assert grant.active
        assert await current(home, token, port=port, revoke=invitation.reference) is None
        assert disconnected == [grant]
        assert not grant.active
        assert all(secret not in str(recorded) for secret in (token, invitation.code, grant.token))
    finally:
        _ = server.cancel()
        with pytest.raises(asyncio.CancelledError):
            await server


class DeskAudio:
    mic_muted = output_muted = False
    mic_available = output_available = True

    def mute_mic(self, muted: bool) -> None:
        self.mic_muted = muted

    def mute_output(self, muted: bool) -> None:
        self.output_muted = muted


async def test_the_player_reads_and_controls_only_its_voice_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    desk = Conversation(tmp_path)
    home, clock = desk.home, RealWall()
    token = phone_token(clock, home)
    audio, mini = DeskAudio(), MiniPlayer(clock)
    recorded: list[Entry] = []
    pages = web.Application()
    await start(desk)
    picker = SessionPicker(home, desk.sessions, desk.hosts, DESK)
    _ = pages.add_routes(PlayerControls(mini, audio, picker).routes(clock, token, recorded.append, "here"))
    monkeypatch.setattr(phonepage, "PHONE_HOST", "127.0.0.1")
    monkeypatch.setattr(Home, "phone_port", 0)
    listening: asyncio.Future[None] = asyncio.Future()
    blocked: asyncio.Future[Untailed] = asyncio.Future()
    serving: Coroutine[object, object, None] = serve_phone(
        clock, pages, home, lambda: blocked, recorded.append, listening=lambda: listening.set_result(None),
    )
    server = asyncio.create_task(serving)
    try:
        await listening
        [ready] = events(recorded, "phone.served")
        port = ready.facts["port"]
        assert isinstance(port, int)
        monkeypatch.setattr(Home, "phone_port", port)
        first = await player_request(clock, home, "here", None, None)
        assert not Payload.parse(first.view).fields["visible"]
        with pytest.raises(aiohttp.ClientResponseError) as stale:
            _ = await player_request(clock, home, "before", None, "mic")
        assert stale.value.status == 409
        assert not audio.mic_muted
        with pytest.raises(aiohttp.ClientResponseError) as unknown:
            _ = await player_request(clock, home, "here", None, "something else")
        assert unknown.value.status == 400
        mini.notice("Check your project")
        show = await player_request(clock, home, "here", None, "stay")
        assert Payload.parse(show.view).fields["pinned"]
        assert b"Check your project" in show.view
        mic = await player_request(clock, home, "here", None, "mic")
        assert audio.mic_muted
        assert not audio.output_muted
        assert Payload.parse(mic.view).fields["mic"]
        audio.mic_available = False
        changed = await player_request(clock, home, "here", mic.version, None)
        assert changed.version != mic.version
        assert not Payload.parse(changed.view).fields["mic_available"]
        assert "picker" not in Payload.parse(changed.view).fields
        opened = await player_request(clock, home, "here", None, "sessions")
        panel = Payload.of(Payload.parse(opened.view).fields["picker"], "picker")
        [billing, shop] = [Payload.of(row, "session") for row in panel.items("options")]
        chosen = await player_request(clock, home, "here", None, shop.text("action"))
        assert focused(home) == SHOP
        assert Payload.of(Payload.parse(chosen.view).fields["picker"], "picker").text("current") == "Shop"
        await desk.focus(BILL)
        external = await player_request(clock, home, "here", chosen.version, None)
        assert Payload.of(Payload.parse(external.view).fields["picker"], "picker").text("current") == billing.text("label")
        assert focused(home) == BILL
        assert external.version != chosen.version
        stale_click = await player_request(clock, home, "here", None, "focus/expired")
        assert Payload.of(Payload.parse(stale_click.view).fields["picker"], "picker").text("error")
        assert focused(home) == BILL
        closed = await player_request(clock, home, "here", None, "notices")
        assert "picker" not in Payload.parse(closed.view).fields
        assert "Shop" not in str(recorded)
        assert shop.text("action") not in str(recorded)
        _ = await player_request(clock, home, "here", None, "output")
        hidden = await player_request(clock, home, "here", None, "hide")
        assert not Payload.parse(hidden.view).fields["visible"]
        assert audio.mic_muted
        assert audio.output_muted
        assert "Check your project" not in str(recorded)
    finally:
        _ = server.cancel()
        with pytest.raises(asyncio.CancelledError):
            await server
