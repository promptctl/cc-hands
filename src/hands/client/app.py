"""The installed Hands Client menu bar application."""

import argparse
import asyncio
import json
import ssl
import threading
from collections.abc import AsyncGenerator, Awaitable, Callable, Coroutine
from concurrent.futures import Future
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Protocol

from hands.client.call import call
from hands.client.controller import Recognize, Render
from hands.client.media import Devices
from hands.client.native import Native
from hands.client.pairing import Pairing
from hands.clock import SYSTEM, Clock
from hands.sessions.audit import AuditLog
from hands.tasks import cancel_and_wait
from hands.threads import off_loop, tell
from hands.voice import eventtap, talkkey
from hands.voice.keys import tapped
from hands.voice.phone import Claim
from hands.voice.pushtotalk import KeyEvent


type Command = tuple[Pairing | None, Claim] | None


class Commands(Protocol):
    def get(self) -> Awaitable[Command]: ...


@asynccontextmanager
async def global_key(clock: Clock, into: Callable[[KeyEvent], None]) -> AsyncGenerator[None]:
    async with tapped(clock, into):
        yield


class CallTasks(Protocol):
    def load(self) -> Awaitable[None]: ...
    def serve(self, pair: Pairing, claim: Claim) -> Coroutine[object, object, None]: ...
    def change(self, pair: Pairing | None, claim: Claim) -> Coroutine[object, object, None]: ...


class Arguments(argparse.Namespace):
    diagnose: Path | None = None


class Calls:
    def __init__(self, native: Native, device: str, clock: Clock) -> None:
        self.tasks: CallTasks = self
        self.native = native
        self.device = device
        self.clock = clock
        self.page = clock.token(16)
        self.recognize: Recognize | None = None
        self.render: Render | None = None
        self.loaded = False
        self.active: asyncio.Task[None] | None = None
        self.changes = asyncio.Lock()

    async def load(self) -> None:
        from hands.client import speech

        root = talkkey.directory()
        records = AuditLog(root / "logs", self.clock.wall)
        try:
            self.recognize = await off_loop(lambda: speech.recognizer(self.clock, records.record), "loading client Whisper")
        except Exception as error:
            self.native.status(f"Using hub recognition. Local Whisper could not load ({type(error).__name__}).")
        try:
            self.render = await off_loop(speech.renderer, "loading client speech")
        except Exception as error:
            self.native.status(f"Using hub speech. Local Pocket TTS could not load ({type(error).__name__}).")
        self.loaded = True

    async def serve(self, pair: Pairing, claim: Claim) -> None:
        try:
            with talkkey.ownership(talkkey.directory()) as owned:
                if not owned:
                    self.native.status("The hub at this desk owns Right Shift. Use its desk microphone.")
                    return
                if not self.loaded:
                    self.native.status("Loading local speech models…")
                    await self.tasks.load()
                trusted = ssl.create_default_context()
                authority = talkkey.directory() / "hub-ca.pem"
                if authority.is_file():
                    trusted.load_verify_locations(cafile=authority)
                self.native.status(f"Connecting to {pair.origin}…")
                hardware = Devices(self.clock)
                try:
                    await call(
                        pair,
                        self.device,
                        self.page,
                        claim,
                        trusted,
                        self.clock,
                        hardware,
                        global_key,
                        self.recognize,
                        self.render,
                        self.native.status,
                    )
                finally:
                    hardware.close()
        except Exception as error:
            self.native.status(f"Disconnected. {error}")

    async def change(self, pair: Pairing | None, claim: Claim) -> None:
        async with self.changes:
            if self.active is not None:
                await cancel_and_wait(self.active)
                self.active = None
            if pair is None:
                self.native.status("Disconnected.")
            else:
                serving: Coroutine[object, object, None] = self.tasks.serve(pair, claim)
                self.active = asyncio.create_task(serving)


def main() -> None:
    parser = argparse.ArgumentParser()
    _ = parser.add_argument(
        "--diagnose", type=Path, help="write the running app identity and consent states, then quit"
    )
    args, _ = parser.parse_known_args(namespace=Arguments())
    native = Native()
    if isinstance(args.diagnose, Path):
        _ = args.diagnose.write_text(
            json.dumps(
                {
                    "bundle": native.identifier().decode(),
                    "path": native.path().decode(),
                    "microphone": native.microphone(),
                    "input_monitoring": eventtap.granted(),
                }
            )
        )
        return
    calls: CallTasks = Calls(native, native.device(), SYSTEM)
    ready: Future[tuple[asyncio.AbstractEventLoop, asyncio.Queue[Command]]] = Future()

    async def worker() -> None:
        queue: asyncio.Queue[Command] = asyncio.Queue()
        ready.set_result((asyncio.get_running_loop(), queue))
        commands: Commands = queue
        while (command := await commands.get()) is not None:
            await calls.change(*command)
        await calls.change(None, "take")

    def drive() -> None:
        run: Coroutine[object, object, None] = worker()
        asyncio.run(run)

    thread = threading.Thread(target=drive, name="Hands Client call", daemon=True)
    thread.start()
    loop, queue = ready.result()

    def change(pair: Pairing | None, claim: Claim) -> None:
        _ = tell(loop, queue.put_nowait, (pair, claim))

    def act(action: bytes, value: bytes) -> None:
        try:
            if action == b"disconnect":
                change(None, "take")
                return
            if action == b"pair":
                native.save(Pairing.read(value.decode()))
            if native.microphone() != "authorized" or not eventtap.granted():
                if action != b"ready":
                    if native.microphone() == "undetermined":
                        native.ask_microphone()
                    if not eventtap.granted():
                        eventtap.ask()
                native.status(
                    "Allow Microphone and Input Monitoring for Hands Client in System Settings, then Connect."
                )
                return
            pair = native.pairing()
            if pair is None:
                native.status("Choose Pair with Hub and paste the link from hands phone.")
            else:
                change(pair, "resume" if action == b"ready" else "take")
        except (ValueError, RuntimeError, OSError) as error:
            native.status(str(error))

    try:
        native.run(act)
    finally:
        _ = tell(loop, queue.put_nowait, None)
        thread.join()


if __name__ == "__main__":
    main()
