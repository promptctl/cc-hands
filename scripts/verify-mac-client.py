"""Launch the installed menu app and verify its private TLS call at both ends."""

import asyncio
import ssl
import subprocess
from collections.abc import Awaitable, Coroutine
from typing import Protocol
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from aiohttp import web
from aiohttp.test_utils import TestServer

from hands.clock import SYSTEM
from hands.core.place import ClientCall
from hands.sessions.payload import Payload
from hands.sessions.home import Home
from hands.sessions.wide import WideEvent
from hands.threads import off_loop
from hands.voice.floorcontrol import FloorControl
from hands.voice.phone import CallLeft, Phone
from hands.voice.phoneaddress import own_certificate, server_context
from hands.voice.phonepage import phone_routes


class Endpoint(Protocol):
    def start_server(self, *, ssl: ssl.SSLContext) -> Awaitable[None]: ...
    def close(self) -> Awaitable[None]: ...


class Stops(Protocol):
    def stop(self) -> Awaitable[None]: ...


async def verify(bundle: Path, directory: Path) -> None:
    ended: asyncio.Future[ClientCall] = asyncio.get_running_loop().create_future()

    def record(event: object) -> None:
        if isinstance(event, WideEvent) and isinstance(event.facts.get("ended"), CallLeft):
            client = event.facts["client"]
            assert isinstance(client, ClientCall)
            ended.set_result(client)

    phone = Phone(SYSTEM, FloorControl(SYSTEM, record), 16000, 24000, record, lambda: False)
    token = SYSTEM.token(32)
    app = web.Application()
    _ = app.add_routes(phone_routes(SYSTEM, phone, token, record))
    cert, key = own_certificate(SYSTEM, Home(directory))
    _ = shutil.copyfile(cert, directory / "hub-ca.pem")
    link = directory / "pairing"
    output = directory / "report"
    hub = TestServer(app, host="127.0.0.1", scheme="https")
    endpoint: Endpoint = hub
    service: Stops = phone
    await endpoint.start_server(ssl=server_context(cert, key))
    try:
        _ = link.write_text(str(hub.make_url("/")) + "#" + token)
        command = ["/usr/bin/open", "-n", "-W", "-a", str(bundle), "--args",
                   "--diagnose", str(output), "--check-connection", str(link)]
        _ = await off_loop(lambda: subprocess.run(command, check=True, timeout=60), "checking installed menu app")
        async with asyncio.timeout(10):
            report = Payload.parse(output.read_bytes())
            assert report.text("bundle") == "com.promptctl.hands.client" and Path(report.text("path")).samefile(bundle), report
            assert report.text("microphone") in {"undetermined", "authorized", "denied", "restricted"}, report
            assert isinstance(report.fields["input_monitoring"], bool) and report.fields.get("connected") is True, report
            assert (await ended).device == report.text("device"), report
        print("Installed menu app connected to the verified TLS hub and quit.")
    finally:
        await service.stop()
        await endpoint.close()


if __name__ == "__main__":
    with TemporaryDirectory() as temporary:
        run: Coroutine[object, object, None] = verify(Path(sys.argv[1]).resolve(), Path(temporary))
        # Keep the test hub on loopback, independent of the Mac's LAN, VPN and Local Network grant.
        with patch("aioice.ice.get_host_addresses", return_value=["127.0.0.1"]):
            asyncio.run(run)
