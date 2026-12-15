"""On the authorized release Mac, provision a disposable installation and verify its public route."""

import asyncio
import sys
import tempfile
from collections.abc import Awaitable, Coroutine
from pathlib import Path

from aiohttp import web

from hands.clock import SYSTEM
from hands.daemon.desktop import environment
from hands.sessions.home import Home
from hands.voice.pairing import Grant, Invitation
from hands.voice.phoneaddress import Untailed, phone_token
from hands.voice.phonepage import WIFI, serve_phone
from hands.voice.wifi import Wifi, current, routes
from hands.voice.wifiname import ZONE


async def verify(home: Home, zone: str) -> None:
    if not zone or environment({}, home, Path(sys.prefix)).get(ZONE) != zone:
        raise ValueError("The installed service must match the operator’s zone.")
    token = phone_token(SYSTEM, home)
    service = Wifi(SYSTEM, home.phone, zone)
    pages = web.Application()
    pages[WIFI] = service
    listening: asyncio.Future[None] = asyncio.Future()

    def no_call(_grant: Grant) -> Awaitable[None]:
        raise AssertionError("A release check has no paired phone")

    def no_tailnet() -> Awaitable[Untailed]:
        return asyncio.Future()

    _ = pages.add_routes(routes(service, token, lambda _: None, no_call))
    async with asyncio.TaskGroup() as group:
        pending: Coroutine[object, object, None] = serve_phone(
            SYSTEM, pages, home, no_tailnet, lambda _: None, listening=lambda: listening.set_result(None)
        )
        server = group.create_task(pending)
        try:
            await listening
            if not isinstance(await current(home, token), Invitation):
                raise ValueError("The new installation did not obtain a phone address.")
        finally:
            service.stop()
            _ = server.cancel()
    print("A new Mac key obtained a trusted certificate and reached this listener through DNS.")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        check: Coroutine[object, object, None] = verify(Home(Path(directory), application=True), sys.argv[1])
        asyncio.run(check)
