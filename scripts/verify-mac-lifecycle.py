"""Exercise the Finder guide in a disposable copy of Hands.app.

Run scripts/verify-mac-lifecycle.sh against a locally built app. The copy runs this
driver before the installed guide. Only the permission responses and the pipeline
are supplied. No project, login, personal microphone or keyboard is used.
"""

import ctypes
import os
import signal
import socket
import subprocess
import sys
import tempfile
from contextlib import suppress
from pathlib import Path
from typing import cast
from unittest.mock import patch

from hands.clock import SYSTEM
from hands.daemon import audiosetup, cli, service
from hands.daemon.starting import Ended, SettingsEdited, Start, Stop
from hands.sessions import audit, heartbeat
from hands.sessions.files import replace_whole
from hands.sessions.home import Home
from hands.sessions.payload import Payload
from hands.voice import phoneaddress, talkkey


def write(root: Path, name: str, value: str) -> None:
    replace_whole(root / name, value, 0o600)


def pipeline(root: Path, port: int, home: Home, heart: heartbeat.Heart, starting: Start) -> cli.Run:
    assert home.application
    assert os.environ["HF_HUB_OFFLINE"] == "1"
    assert os.environ["HF_HOME"] == str(home.root / "cache/huggingface")
    assert not sys.stdin.isatty()

    async def run(stop: Stop) -> Ended:
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", port))
            listener.listen()
            write(root, "child", str(os.getpid()))
            starting.ended(lambda _: None, None)
            if "--restarted" in sys.argv:
                # Hold the startup beat until the menu has displayed it.
                while (root / "control").read_text() == "resuming" and not stop.told:
                    await SYSTEM.sleep(0.05)
            # A new service has neither a turn nor permission to reuse a previous reply.
            request = ""
            while not stop.told:
                command = (root / "control").read_text()
                if command == "restart":
                    write(root, "control", "resuming")
                    stop.tell(SettingsEdited())
                    break
                if command == "crash":
                    raise RuntimeError("controlled pipeline failure")
                if command == "ask" and not request:
                    request = SYSTEM.token(8)
                    write(root, "reply", request)
                heart.beat("running", None, 0, listening=command == "listen", degraded=())
                await SYSTEM.sleep(0.05)
            write(root, "closed", (root / "control").read_text())
        return Ended(None, 0)

    return run


def controlled() -> None:
    import runpy

    root = Path.home()
    _ = audiosetup.Permissions.installed()
    port = int((root / "port").read_text())
    assert port > 1024
    managed = any(argument.startswith("--app-parent=") for argument in sys.argv)
    if not managed:
        assert len(sys.argv) == 1
        observer = ctypes.CDLL(str(Path(sys.prefix).parents[1] / "MacOS/Observe.dylib"))
        observer.Observe.argtypes = [ctypes.c_char_p]
        observer.Observe.restype = None
        observer.Observe(os.fsencode(root))

    def loaded(*args: object) -> cli.Run:
        home, heart, starting = args[2], args[6], args[10]
        assert isinstance(home, Home)
        assert isinstance(heart, heartbeat.Heart)
        assert isinstance(starting, Start)
        return pipeline(root, port, home, heart, starting)

    def forbidden() -> None:
        raise AssertionError("unexpected permission request")

    grant = audiosetup.Permissions(lambda: audiosetup.Authorization.AUTHORIZED, forbidden, lambda: True, forbidden)
    if managed and (root / "provider").is_file():
        from rehearsal_desk import child

        backend = patch.object(cli, "entry", child)
    else:
        backend = patch.object(cli, "loaded", loaded)
    with (
        patch.object(audiosetup.Permissions, "installed", return_value=grant),
        patch.object(phoneaddress, "PHONE_HOST", "127.0.0.1"),
        patch.object(phoneaddress, "PHONE_PORT", port),
        backend,
    ):
        _ = runpy.run_module("hands.daemon.installed_guide", run_name="__main__")


def rehearse(app: Path, root: Path) -> None:
    from hands.daemon.desktop import application_home

    root.mkdir(mode=0o700)
    home = application_home(root)
    desk = root / "Library/Application Support/Hands Client"
    write(home.root, "setup-speech", "ready")
    with socket.socket() as available:
        available.bind(("127.0.0.1", 0))
        port = cast(tuple[str, int], available.getsockname())[1]
    write(root, "port", str(port))
    env = {"HOME": str(root), "CFFIXED_USER_HOME": str(root), "PATH": "/usr/bin:/bin"}
    exe = app / "Contents/MacOS/Hands"

    def wait(name: str, prefix: str) -> str:
        deadline = SYSTEM.now() + 45
        seen = ""
        while SYSTEM.now() < deadline:
            if (root / "failure").exists():
                raise RuntimeError((root / "failure").read_text())
            if process.poll() is not None:
                raise RuntimeError(f"Guide exited early ({process.returncode})")
            with suppress(FileNotFoundError):
                seen = (root / name).read_text()
            if seen.startswith(prefix) and seen:
                return seen
            SYSTEM.sleep_blocking(0.05)
        raise RuntimeError(f"Waiting for {name} {prefix!r}, saw {seen!r}")

    def released() -> None:
        assert service.owner(home.lock) is None
        assert service.owner(talkkey.DeskAudio(desk).lock) is None
        with talkkey.ownership(desk) as key, socket.socket() as again:
            assert key
            again.bind(("127.0.0.1", port))

    def reaped(pid: int) -> None:
        children: list[int] = []
        for segment in home.audit.glob(audit.SEGMENT_GLOB):
            for line in segment.read_bytes().splitlines():
                event = Payload.parse(line)
                if event.optional_text("event") == "child.run":
                    facts = Payload.of(event.mapping("facts"), "child")
                    if facts.optional_text("ending") and (child := facts.optional_integer("pid")):
                        children.append(child)
        assert children.count(pid) == 1, (pid, children)

    def menu(command: str) -> None:
        write(root, "action", command)

    write(root, "control", "idle")
    with talkkey.ownership(desk) as key:
        assert key
        process = subprocess.Popen([exe], env=env, stdin=subprocess.DEVNULL)
        try:
            _ = wait("seen", "True|none|Voice couldn’t start|Another Hands or Hands Client")
            assert service.owner(home.lock) is None
            with talkkey.ownership(desk) as contender:
                assert not contender
        except BaseException:
            process.terminate()
            _ = process.wait(timeout=30)
            raise
    with process:
        try:
            with cli.during_setup(SYSTEM, talkkey.DeskAudio(desk), lambda _: None) as busy:
                assert busy is None
                menu("retry")
                _ = wait("seen", "True|none|Voice couldn’t start|Another Hands installation is using audio")
            with socket.socket() as occupied:
                occupied.bind(("127.0.0.1", port))
                occupied.listen()
                menu("retry")
                _ = wait("seen", "True|none|Voice couldn’t start|A network port")
                with (
                    socket.create_connection(("127.0.0.1", port), timeout=3) as connection,
                    occupied.accept()[0] as server,
                ):
                    connection.sendall(b"ok")
                    assert server.recv(2, socket.MSG_WAITALL) == b"ok"
                    connection.shutdown(socket.SHUT_WR)
                    assert not server.recv(1)
            menu("retry")
            _ = wait("seen", "True|✋|Hands is ready")
            pid = int(wait("child", ""))
            menu("quit")
            assert process.wait(timeout=30) == 0
            released()
            reaped(pid)
            print("Key, audio and port conflicts reached distinct explanations. Retry worked.", flush=True)
        finally:
            if process.poll() is None:
                process.terminate()

    for phase in ("listen", "idle"):
        write(root, "control", "idle")
        (root / "seen").unlink(missing_ok=True)
        (root / "child").unlink(missing_ok=True)
        (root / "closed").unlink(missing_ok=True)
        with subprocess.Popen([exe], env=env, stdin=subprocess.DEVNULL) as process:
            try:
                _ = wait("seen", "True|✋|Hands is ready")
                assert wait("identity", "com.promptctl.hands") == f"com.promptctl.hands {process.pid}"
                pid = int(wait("child", ""))
                assert service.owner(home.lock) == pid
                assert service.owner(talkkey.DeskAudio(desk).lock) == pid
                with talkkey.ownership(desk) as key:
                    assert not key
                menu("close")
                _ = wait("seen", "False|✋|")
                _ = subprocess.run([exe], env=env, stdin=subprocess.DEVNULL, check=True, timeout=30)
                assert service.owner(home.lock) == pid
                _ = wait("seen", "True|✋|Hands is ready")
                assert service.owner(home.lock) == pid
                if phase == "listen":
                    before = heartbeat.read(home.status)
                    assert before
                    write(root, "control", "restart")
                    _ = wait("seen", "True|Hands…|")
                    write(root, "control", "idle")
                    _ = wait("seen", "True|✋|Hands is ready")
                    after = heartbeat.read(home.status)
                    assert after
                    assert after.pid == before.pid
                    assert after.started_at > before.started_at
                    assert service.owner(home.lock) == pid
                    write(root, "control", "crash")
                    _ = wait("seen", "True|none|Voice couldn’t start")
                    released()
                    reaped(pid)
                    write(root, "control", "idle")
                    menu("retry")
                    _ = wait("seen", "True|✋|Hands is ready")
                    new = int(wait("child", ""))
                    assert service.owner(home.lock) == new != pid
                    pid = new
                    write(root, "control", phase)
                    _ = wait("seen", "True|✋ 🎙|")
                else:
                    assert not (root / "reply").exists()
                    write(root, "control", "ask")
                    _ = wait("reply", "")
                    write(root, "control", phase)
                menu("quit")
                assert process.wait(timeout=30) == 0
                released()
                reaped(pid)
                assert (root / "closed").read_text() == phase
                print(
                    f"One com.promptctl.hands menu, closed window and quit during {phase}. Desk, key and port free.",
                    flush=True,
                )
            finally:
                if process.poll() is None:
                    process.send_signal(signal.SIGTERM)
    print("Reopened through the same controller. Exec kept the owner. Crash required Retry.")


if __name__ == "__main__":
    if __package__ == "hands.daemon":
        controlled()
    else:
        with tempfile.TemporaryDirectory(prefix="hands-lifecycle-") as fixture:
            rehearse(Path(sys.argv[1]), Path(fixture).resolve() / "account")
