"""A no-project voice turn in the disposable app. See verify-mac-lifecycle.sh.

The app still owns the desk, tap lifetime, brain, proxy, pipeline and menu. This
fixture supplies the keyboard and audio callbacks and the upstream account. Only
the local test provider is reachable. The speaker's PCM is the evidence of a reply.
"""

import asyncio
import ctypes
import json
import os
import runpy
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
from collections.abc import Callable, Coroutine
from pathlib import Path
from typing import cast
from unittest.mock import patch

from hands.clock import SYSTEM, Clock
from hands.daemon.cli import entry
from hands.sessions.files import replace_whole
from hands.sessions.home import Home
from hands.sessions.payload import Payload
from hands.voice.pushtotalk import KeyEvent, Pressed, Released
from hands.voice.talkkey import Side


class Stream:
    """A callback device. The driver supplies a single recorded question after the hand shows the microphone."""

    def __init__(
        self, rate: int, frames: int, channels: int, input: bool, callback: Callable[..., tuple[bytes | None, int]]
    ) -> None:
        assert channels == 1
        self.rate = rate
        self.frames = frames
        self.input = input
        self.callback = callback
        self.stopping = threading.Event()
        self.thread = threading.Thread(target=self.buffers, daemon=True)
        self.thread.start()

    def buffers(self) -> None:
        root = Path.home()
        size = self.frames * 2
        incoming = b""
        asked = False
        if self.input:
            assert self.rate == 16000
        else:
            replace_whole(root / "rate", str(self.rate), 0o600)
        period = self.frames / self.rate
        at = SYSTEM.now() + period
        with (root / ("microphone" if self.input else "speaker")).open("wb", buffering=0) as out:
            while not self.stopping.wait(max(0, at - SYSTEM.now())):
                if self.input and not asked and (root / "speak").exists():
                    incoming = (root / "question").read_bytes() + bytes(self.rate // 2)
                    asked = True
                if incoming and len(incoming) <= size:
                    replace_whole(root / "release", "yes", 0o600)
                captured = incoming[:size].ljust(size, b"\0")
                incoming = incoming[size:]
                # [LAW:one-source-of-truth] Device time follows the PCM sample count.
                # Map both directions to the clock that dates the synthetic key events.
                timing = {"current_time": at, "output_buffer_dac_time": at, "input_buffer_adc_time": at - period}
                played, code = self.callback(captured if self.input else None, self.frames, timing, 0)
                at += period
                assert code == 0
                if played and (root / "release").exists():
                    _ = out.write(played)

    def start_stream(self) -> None:
        assert self.thread.is_alive()

    def stop_stream(self) -> None:
        self.stopping.set()
        self.thread.join()

    def close(self) -> None:
        self.stop_stream()
        replace_whole(Path.home() / ("input-closed" if self.input else "output-closed"), "yes", 0o600)


class Audio:
    def open(
        self,
        *,
        rate: int,
        frames_per_buffer: int,
        channels: int,
        stream_callback: Callable[..., tuple[bytes | None, int]],
        input: bool = False,
        **_: object,
    ) -> Stream:
        return Stream(rate, frames_per_buffer, channels, input, stream_callback)

    def get_default_input_device_info(self) -> object:
        return {"name": "Fixture microphone"}

    def get_default_output_device_info(self) -> object:
        return {"name": "Fixture speaker"}

    def get_format_from_width(self, width: int) -> int:
        assert width == 2
        return 8

    def terminate(self) -> None:
        pass


def tap(
    clock: Clock, into: Callable[[KeyEvent], None], *, side: Side, interrupted: Callable[[], None] | None = None,
) -> Callable[[], None]:
    assert side == Side.RIGHT
    assert interrupted is None
    root = Path.home()
    done = threading.Event()

    def listen() -> None:
        for name in ("press", "release"):
            while not (root / name).exists():
                if done.wait(0.02):
                    return
            at = clock.now()
            into(Pressed(at) if name == "press" else Released(at))

    thread = threading.Thread(target=listen, daemon=True)
    thread.start()

    def close() -> None:
        done.set()
        thread.join()
        replace_whole(root / "tap-closed", "yes", 0o600)

    return close


def child(home: Home | None) -> int:
    """Called in place of cli.entry *after* the real launcher has set the app environment."""
    from hands.voice import eventtap

    root = Path.home()
    assert home
    assert home.application
    assert home.root.is_relative_to(root)
    address = (root / "provider").read_text()
    assert address.startswith("http://127.0.0.1:")
    os.environ.update(
        HTTPS_PROXY=address,
        HTTP_PROXY=address,
        NODE_EXTRA_CA_CERTS=(root / "ca").read_text(),
        NO_PROXY="127.0.0.1,localhost",
        CLAUDE_CODE_DISABLE_OFFICIAL_MARKETPLACE_AUTOINSTALL="1",
    )
    with (root / "voice.log").open("w") as log:
        _ = os.dup2(log.fileno(), 2)
    from hands.daemon import run
    from hands.voice import phonepage

    with (
        patch("pyaudio.PyAudio", Audio),
        patch.object(eventtap, "tap", tap),
        patch.object(run, "HUB_HOST", "127.0.0.1"),
        patch.object(Home, "hub_port", 0),
        patch.object(run, "UPSTREAM", address),
        patch.object(phonepage, "PHONE_HOST", "127.0.0.1"),
        patch.object(Home, "phone_port", int((root / "port").read_text())),
    ):
        return entry(home)


async def record(root: Path) -> None:
    import numpy as np
    from numpy import asarray

    from hands.voice.render import Saying, render
    from hands.voice.voicechoice import DEFAULT
    from hands.voice.voices import hands_tts

    [asked] = await render(SYSTEM, hands_tts(SYSTEM, DEFAULT), [Saying(DEFAULT, "Which sessions are open?")])
    _ = (root / "question").write_bytes(asarray(asked.audio * 30000, dtype=np.int16).tobytes())


def turn(app: Path, root: Path, home: Home) -> None:
    import numpy as np
    from numpy import asarray
    from soxr import resample

    from hands.daemon import cli
    from hands.voice import mlxthread, talkkey, transcription
    from hands.voice.clips import RATE, decoded

    env = {"HOME": str(root), "CFFIXED_USER_HOME": str(root), "PATH": "/usr/bin:/bin"}
    exe = app / "Contents/MacOS/Hands"
    with subprocess.Popen([exe], env=env, stdin=subprocess.DEVNULL) as guide:

        def until(ready: Callable[[str], bool]) -> None:
            end = SYSTEM.now() + 150
            state = ""
            while SYSTEM.now() < end and guide.poll() is None:
                if (root / "seen").exists():
                    state = (root / "seen").read_text()
                    if ready(state):
                        return
                    if "couldn’t start" in state or "Repair local speech" in state:
                        break
                SYSTEM.sleep_blocking(0.05)
            raise RuntimeError(f"Unexpected guide state {state[:200]!r}")

        try:
            until(lambda state: state == "✋|Hands is ready|visible|regular")
            assert (root / "identity").read_text() == f"com.promptctl.hands {guide.pid}"
            owner = cli.lock_owner(home.lock)
            assert owner
            replace_whole(root / "action", "dismiss", 0o600)
            until(lambda state: state == "✋|Hands is ready|hidden|accessory")
            assert cli.lock_owner(home.lock) == owner
            replace_whole(root / "press", "yes", 0o600)
            until(lambda state: state == "✋ 🎙|Hands is listening|hidden|accessory")
            replace_whole(root / "speak", "yes", 0o600)
            until(lambda state: "✋|Hands is ready" in state and (root / "release").exists())
            rate = int((root / "rate").read_text())

            def speaking(_: str) -> bool:
                samples = decoded((root / "speaker").read_bytes())
                # Ignore silence and short cues. Quit in the middle of sustained speech.
                return bool(
                    len(samples) > rate * 2
                    and np.count_nonzero(np.abs(samples) > 0.015) > rate
                    and np.max(np.abs(samples[-rate // 10 :])) > 0.05
                )

            until(speaking)
            replace_whole(root / "action", "reopen", 0o600)
            until(lambda state: state.endswith("|visible|regular"))
            assert cli.lock_owner(home.lock) == owner
            replace_whole(root / "action", "quit", 0o600)
            assert guide.wait(timeout=25) == 0
        finally:
            if guide.poll() is None:
                guide.terminate()
    assert cli.lock_owner(home.lock) is None
    with talkkey.ownership(home.root) as key:
        assert key
    for name in ("tap", "input", "output"):
        assert (root / f"{name}-closed").read_text() == "yes", name
    response = asarray(resample(decoded((root / "speaker").read_bytes()), rate, RATE), dtype=np.float32)
    weights = transcription.weights()
    said = mlxthread.call(lambda on: transcription.segments(on, weights, response, None))
    words = " ".join(part.text for part in said)
    assert "no sessions" in words.lower(), words
    print(
        f"Installed speech, mock upstream, no projects. Speaker heard {words!r}. Quit released both streams and the key.",
        flush=True,
    )


def rehearse(root: Path, app: Path, source: Path, pin: Path, mock: Path) -> None:
    from hands.brain import pinned, process
    from hands.daemon import desktop
    from hands.voice.speechfiles import inventory

    root.mkdir(mode=0o700)
    home = desktop.application_home(root)
    env = desktop.environment({"HOME": str(root)}, home, Path(sys.prefix))
    os.environ.clear()
    os.environ.update(env)
    for asset in inventory(home):
        asset.path.parent.mkdir(parents=True, exist_ok=True)
        _ = shutil.copyfile(source / asset.path.relative_to(home.root), asset.path)
    target = pinned.PIN.claude(home.brain)
    target.parent.mkdir(parents=True, exist_ok=True)
    _ = shutil.copy2(pin, target)
    _ = pinned.PIN.verified(home.brain)
    _ = subprocess.run(
        [mock, "login", home.brain, "--trust", process.workdir(home.brain).resolve()],
        env=env,
        check=True,
        capture_output=True,
    )
    assert process.starting_settings(home.brain)
    process.select_billing(home.brain, "claudeai")
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        replace_whole(root / "port", str(cast(tuple[str, int], free.getsockname())[1]), 0o600)
    scenarios = root / "scenarios"
    scenarios.mkdir()
    reply = "No sessions are open. Open a new terminal and start Claude in your project. You can also talk to me here."
    replace_whole(
        scenarios / "sessions.json",
        json.dumps(
            {
                "match": {"lastUserContains": ["sessions"]},
                "reply": {"kind": "message", "content": [{"type": "text", "text": reply}], "stop_reason": "end_turn"},
            }
        ),
        0o600,
    )
    work: Coroutine[object, object, None] = record(root)
    asyncio.run(work)
    with (
        (root / "mock.log").open("w") as log,
        subprocess.Popen(
            [mock, "serve", "--port", "0", "--scenarios", scenarios], env=env, stdout=subprocess.PIPE, stderr=log
        ) as provider,
    ):
        try:
            assert provider.stdout
            ready = Payload.parse(provider.stdout.readline())
            replace_whole(root / "provider", f"http://127.0.0.1:{ready.integer('port')}", 0o600)
            replace_whole(root / "ca", ready.text("ca"), 0o600)
            turn(app, root, home)
        except BaseException:
            if (root / "voice.log").exists():
                print((root / "voice.log").read_text()[-2200:], file=sys.stderr)
            raise
        finally:
            provider.terminate()


def installed() -> None:
    """Only the disposable copy uses this bootstrap in place of daemon.desktop."""
    from hands.daemon import audiosetup, cli
    from hands.voice import phoneaddress

    root = Path.home()
    _ = audiosetup.Permissions.installed()
    if not any(arg.startswith("--app-parent=") for arg in sys.argv):
        assert len(sys.argv) == 1
        observer = ctypes.CDLL(str(Path(sys.prefix).parents[1] / "MacOS/Observe.dylib"))
        observer.Observe.argtypes = [ctypes.c_char_p]
        observer.Observe.restype = None
        observer.Observe(os.fsencode(root))

    def forbidden() -> None:
        raise AssertionError("unexpected permission request")

    grants = audiosetup.Permissions(
        lambda: audiosetup.Authorization.AUTHORIZED, forbidden, lambda: True, forbidden,
        lambda: audiosetup.ITermAutomation.NOT_RUNNING, forbidden,
    )
    with (
        patch.object(audiosetup.Permissions, "installed", return_value=grants),
        patch.object(phoneaddress, "PHONE_HOST", "127.0.0.1"),
        patch.object(Home, "phone_port", int((root / "port").read_text())),
        patch.object(cli, "entry", child),
    ):
        _ = runpy.run_module("hands.daemon.installed_guide", run_name="__main__")


if __name__ == "__main__":
    if __package__ == "hands.daemon":
        installed()
    else:
        with tempfile.TemporaryDirectory(prefix="hands-voice-") as fixture:
            rehearse(Path(fixture).resolve() / "account", *(Path(arg).resolve() for arg in sys.argv[1:]))
