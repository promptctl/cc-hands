"""On the authorized release Mac, provision a disposable installation and verify its public route."""

import asyncio
import subprocess
import sys
import tempfile
from asyncio import to_thread
from collections.abc import Awaitable, Coroutine
from pathlib import Path

from aiohttp import web

from hands.clock import SYSTEM
from hands.daemon.desktop import application_home, environment
from hands.sessions.home import PHONE_ZONE_VARIABLE
from hands.voice.pairing import Grant, Invitation
from hands.voice.phoneaddress import Untailed, phone_token
from hands.voice.phonepage import WIFI, serve_phone
from hands.voice.wifi import SERVICE_SECONDS, Wifi, routes


def terminal(account: Path) -> str:
    # The launcher selects its own data directory and reads its zone from the bundle.
    result = subprocess.run(
        [Path(sys.prefix) / "bin/hands", "phone"], capture_output=True, text=True,
        env={"HOME": str(account), "CFFIXED_USER_HOME": str(account), "PATH": "/usr/bin:/bin"},
        timeout=SERVICE_SECONDS + 60,
    )
    if result.returncode:
        raise ValueError("The installed hands phone command could not obtain an address.")
    return result.stdout


async def verify(account: Path, zone: str) -> None:
    home = application_home(account)
    if not zone or environment({}, home, Path(sys.prefix)).get(PHONE_ZONE_VARIABLE) != zone:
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
            output = await to_thread(terminal, account)
            invitation = service.pairing.current
            if not isinstance(invitation, Invitation) or invitation.link not in output.splitlines():
                raise ValueError("The installed command did not print this listener’s invitation.")
        finally:
            service.stop()
            _ = server.cancel()
    print("A new Mac key obtained a trusted certificate and reached this listener through DNS.")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        check: Coroutine[object, object, None] = verify(Path(directory).resolve(), sys.argv[1])
        asyncio.run(check)
