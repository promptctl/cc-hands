"""A phone address belongs to the listener the person requested it from, across renewal and changes of network."""

import asyncio
import datetime
import socket
from collections.abc import Awaitable, Coroutine
from pathlib import Path
from typing import Protocol, override

import pytest
from aiohttp import web
from aiohttp.abc import AbstractResolver, ResolveResult
from conftest import RealWall, events
from playwright.async_api import Error as BrowserError
from test_wifi import ZONE, Issuer

from hands.sessions.audit import Entry
from hands.sessions.home import Home
from hands.voice import phonepage, wifi
from hands.voice.pairing import Grant, Invitation, Paired
from hands.voice.phoneaddress import Untailed, phone_token
from hands.voice.phonepage import serve_phone
from hands.voice.wifi import current, probe

pytestmark = pytest.mark.outside


class Tab(Protocol):
    def goto(self, url: str) -> Awaitable[object]: ...
    def close(self) -> Awaitable[None]: ...


class Browser(Protocol):
    def new_page(self) -> Awaitable[Tab]: ...


class LocalDNS(AbstractResolver):
    @override
    async def resolve(
        self, host: str, port: int = 0, family: socket.AddressFamily = socket.AF_INET,
    ) -> list[ResolveResult]:
        return [
            ResolveResult(hostname=host, host=ip, port=port, family=socket.AF_INET, proto=0, flags=0)
            for ip in ("127.0.0.2", "127.0.0.1")
        ]

    @override
    async def close(self) -> None:
        pass


async def test_a_real_listener_checks_the_issuer_and_name_while_the_tailnet_is_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, chrome: Browser,
) -> None:
    home = Home(tmp_path)
    clock = RealWall()
    token = phone_token(clock, home)
    blocked: asyncio.Future[Untailed] = asyncio.Future()
    listening: asyncio.Future[None] = asyncio.Future()
    issuer = Issuer(clock)
    issuer.age = datetime.timedelta(days=65)
    issuer.remaining = datetime.timedelta(days=25)
    dns = LocalDNS()

    def verified(address: str, listener: str) -> Awaitable[None]:
        return probe(address, listener, trust=issuer.trust(), resolver=dns)

    service = wifi.Wifi(
        clock, home.phone, ZONE, addresses=lambda: ["127.0.0.2", "127.0.0.1"], register=issuer.register, check=verified,
    )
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
        assert not issuer.orders
        with pytest.raises(wifi.Unavailable, match="changed"):
            _ = await current(home, token, port=port, started="earlier")
        invitation = await current(home, token, port=port)
        assert isinstance(invitation, Invitation)
        url = invitation.address
        assert url == f"https://{issuer.orders[0].host}:{port}"
        first = service.route
        assert first is not None
        issuer.age = datetime.timedelta(hours=1)
        issuer.remaining = datetime.timedelta(days=90)
        assert await current(home, token, port=port) == invitation
        assert service.route is not None
        assert service.route.chain.ends > first.chain.ends
        assert len(issuer.orders) == 2
        await verified(url, service.listener)
        with pytest.raises(wifi.Unavailable, match="verify"):
            await probe(url, service.listener, resolver=dns)
        with pytest.raises(wifi.Unavailable, match="verify"):
            await verified(f"https://another.{ZONE}:{port}", service.listener)
        with pytest.raises(wifi.Unavailable, match="Another listener"):
            await verified(url, "old-run")
        page = await chrome.new_page()
        try:
            with pytest.raises(BrowserError, match="ERR_CERT_AUTHORITY_INVALID"):
                _ = await page.goto(f"https://127.0.0.1:{port}/")
        finally:
            await page.close()
        assert not blocked.done()
        from hands.core.bearer import bearer

        grant = service.pairing.redeem(bearer(invitation.code))
        assert grant is not None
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
