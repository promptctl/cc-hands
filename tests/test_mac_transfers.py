"""Network and process contracts for the installed app, with only a loopback origin and disposable home."""

import asyncio
import os
import subprocess
import sys
import threading
from collections.abc import Coroutine
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
from test_speech_setup import Mac

from hands.daemon import cli, speech
from hands.daemon.operations import Cancellation
from hands.daemon.speech import download


@pytest.mark.outside
@pytest.mark.parametrize("reply", ["range", "full", "wrong offset", "wrong body", "refused"])
def test_resume_negotiates_with_the_server_before_publishing(tmp_path: Path, reply: str) -> None:
    mac = Mac(tmp_path)
    body = mac.data["English"]
    requested: list[str | None] = []

    class Origin(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            requested.append(self.headers.get("Range"))
            if reply == "refused":
                self.send_error(416)
                return
            offset = 2 if reply == "wrong offset" else 3
            self.send_response(200 if reply == "full" else 206)
            if reply != "full":
                self.send_header("Content-Range", f"bytes {offset}-7/8")
            self.end_headers()
            _ = self.wfile.write(body if reply == "full" else b"wrong" if reply == "wrong body" else body[3:])

    with HTTPServer(("127.0.0.1", 0), Origin) as server:
        port = server.server_port
        worker = threading.Thread(target=server.serve_forever)
        worker.start()
        old = mac.assets[0]
        asset = replace(old, pin=replace(old.pin, url=f"http://127.0.0.1:{port}/english"))
        asset.path.parent.mkdir(parents=True, exist_ok=True)
        _ = asset.path.write_bytes(b"old")
        staging = speech.Staging()
        staging.partial = mac.home.root / f".speech-{asset.pin.digest}.part"
        _ = staging.partial.write_bytes(body[:3])
        receive: Coroutine[object, object, None] = download(staging, mac.home, speech.web_download, asset, lambda _: None, Cancellation())
        try:
            if reply in ("full", "range"):
                asyncio.run(receive)
                assert asset.path.read_bytes() == body
            else:
                with pytest.raises((speech.Incorrect, *speech.pinned.DOWNLOAD_FAILURES)):
                    asyncio.run(receive)
                assert asset.path.read_bytes() == b"old"
            assert requested == ["bytes=3-"]
            assert staging.partial is None
        finally:
            server.shutdown()
            worker.join()


@pytest.mark.outside
@pytest.mark.parametrize("outer_first", [True, False])
def test_account_and_speech_share_exclusion_through_the_last_exit(tmp_path: Path, outer_first: bool) -> None:
    from contextlib import ExitStack

    mac = Mac(tmp_path)
    owner = cli.SetupAccess(mac.clock, mac.home, mac.events.append)

    def another_process() -> bool:
        result = subprocess.run(
            [sys.executable, "-c", """
import fcntl, sys
with open(sys.argv[1], "a+b") as descriptor:
    try:
        fcntl.lockf(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit(3)
""", str(mac.home.lock)], check=False,
        )
        assert result.returncode in (0, 3)
        return result.returncode == 0

    with ExitStack() as first, ExitStack() as second:
        assert first.enter_context(owner.hold()) is None
        assert second.enter_context(owner.hold()) is None
        assert owner.holder() == os.getpid()
        assert not another_process()
        (first if outer_first else second).close()
        assert owner.holder() == os.getpid()
        assert not another_process()
    assert owner.holder() is None
    assert another_process()
