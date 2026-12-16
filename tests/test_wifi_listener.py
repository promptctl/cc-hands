"""A phone address belongs to the listener the person requested it from, across renewal and changes of network."""

import asyncio
import ssl
from collections.abc import Awaitable, Coroutine
from pathlib import Path

import aiohttp
import pytest
from aiohttp import web
from conftest import RealWall, events

from hands.core.bearer import bearer
from hands.sessions.audit import Entry
from hands.sessions.home import Home
from hands.voice import phonepage, wifi
from hands.voice.pairing import Grant, Invitation, Paired
from hands.voice.phoneaddress import Untailed, phone_token
from hands.voice.phonepage import serve_phone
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
    monkeypatch.setattr(phonepage, "PHONE_PORT", 0)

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
