"""The installed Hands Client menu bar application."""

import argparse
import asyncio
import json
import threading
from collections.abc import AsyncGenerator, Awaitable, Callable, Coroutine
from concurrent.futures import Future
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

from loguru import logger

from hands.client.call import call
from hands.client.controller import Recognize, Render
from hands.client.media import Devices
from hands.client.native import Native
from hands.client.pairing import Pairing, PairingLink, hub_trust, read_link, save_pairing
from hands.clock import Clock
from hands.sessions.audit import AuditLog
from hands.tasks import cancel_and_wait
from hands.threads import off_loop, tell
from hands.voice import eventtap, talkkey
from hands.voice.callprotocol import Claim
from hands.voice.keys import tapped
from hands.voice.pushtotalk import KeyEvent

_ALLOW_INPUTS = "Allow Microphone and Input Monitoring for Hands Client in System Settings, then Connect."


@dataclass(frozen=True)
class PairHub:
    link: PairingLink
    connect: bool


@dataclass(frozen=True)
class ConnectHub:
    claim: Claim


type Command = PairHub | ConnectHub | Literal["diagnose", "disconnect"] | None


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
    check_connection: Path | None = None


class Calls:
    def __init__(self, status: Callable[[str], None], device: str, clock: Clock) -> None:
        self.tasks: CallTasks = self
        self.status = status
        self.device = device
        self.clock = clock
        self.page = clock.token(16)
        self.recognize: Recognize | None = None
        self.render: Render | None = None
        self.loaded = False
        self._loading: asyncio.Future[None] | None = None
        self.active: asyncio.Task[None] | None = None
        self.changes = asyncio.Lock()

    async def load(self) -> None:
        from hands.client import speech

        root = talkkey.directory()
        records = AuditLog(root / "logs", self.clock.wall)
        try:
            self.recognize = await off_loop(lambda: speech.recognizer(self.clock, records.record), "loading client Whisper")
        except Exception as error:
            self.status(f"Using hub recognition. Local Whisper could not load ({type(error).__name__}).")
        try:
            self.render = await off_loop(speech.renderer, "loading client speech")
        except Exception as error:
            self.status(f"Using hub speech. Local Pocket TTS could not load ({type(error).__name__}).")
        self.loaded = True

    def _loaded(self, loading: asyncio.Future[None]) -> None:
        self._loading = None
        if not loading.cancelled() and (error := loading.exception()) is not None:
            logger.opt(exception=error).error("loading Hands Client speech failed")

    async def serve(self, pair: Pairing, claim: Claim) -> None:
        try:
            with talkkey.ownership(talkkey.directory()) as owned:
                if not owned:
                    self.status("The hub at this desk owns Right Shift. Use its desk microphone.")
                    return
                if not self.loaded:
                    self.status("Loading local speech models…")
                    loading = self._loading
                    if loading is None:
                        loading = self._loading = asyncio.ensure_future(self.tasks.load())
                        loading.add_done_callback(self._loaded)
                    # [LAW:carrying-cost] The client reuses the model workers across calls. Cancelling this call's
                    # wait must leave their one load available for its replacement.
                    await asyncio.shield(loading)
                trusted = hub_trust(talkkey.directory() / "hub-ca.pem")
                self.status(f"Connecting to {pair.origin}…")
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
                        self.status,
                    )
                finally:
                    hardware.close()
        except Exception as error:
            self.status(f"Disconnected. {error or type(error).__name__}")

    async def change(self, pair: Pairing | None, claim: Claim) -> None:
        async with self.changes:
            if self.active is not None:
                await cancel_and_wait(self.active)
                self.active = None
            if pair is None:
                self.status("Disconnected.")
            else:
                serving: Coroutine[object, object, None] = self.tasks.serve(pair, claim)
                self.active = asyncio.create_task(serving)


def main() -> None:
    parser = argparse.ArgumentParser()
    _ = parser.add_argument(
        "--diagnose", type=Path, help="write the running app identity and consent states, then quit"
    )
    _ = parser.add_argument("--check-connection", type=Path, help="check the HTTPS link in this private file without opening audio devices")
    args, _ = parser.parse_known_args(namespace=Arguments())
    native = Native()
    # [LAW:effects-at-boundaries] the client's process binds the machine's clock here, where it starts.
    from hands.clock import SYSTEM

    clock = SYSTEM
    output = args.diagnose
    link = args.check_connection
    if link and not output:
        parser.error("--check-connection needs --diagnose for its result")
    device = clock.token(16) if output else native.device()
    report: dict[str, str | bool] = {}
    if output:
        report.update(bundle=native.identifier().decode(), path=native.path().decode(),
                      microphone=native.microphone(), input_monitoring=eventtap.granted())
    calls: CallTasks = Calls(native.status, device, clock)
    ready: Future[tuple[asyncio.AbstractEventLoop, asyncio.Queue[Command]]] = Future()

    async def diagnose() -> None:
        assert output is not None
        try:
            if link is not None:
                pair = Pairing.read(link.read_text())
                trusted = hub_trust(link.parent / "hub-ca.pem")
                await call(pair, device, clock.token(16), "resume", trusted, clock, None,
                           global_key, None, None, native.status)
                report.update(connected=True, device=device)
        except Exception as error:
            report["error"] = str(error) or type(error).__name__
        finally:
            try:
                _ = output.write_text(json.dumps(report))
            finally:
                native.finish()

    async def worker() -> None:
        queue: asyncio.Queue[Command] = asyncio.Queue()
        ready.set_result((asyncio.get_running_loop(), queue))
        commands: Commands = queue
        while (command := await commands.get()) is not None:
            try:
                match command:
                    case "diagnose":
                        await diagnose()
                    case "disconnect":
                        await calls.change(None, "take")
                    case PairHub(link=pasted, connect=connect):
                        native.status(f"Pairing with {pasted.origin}…")
                        paired = await save_pairing(pasted, native.save, talkkey.directory() / "hub-ca.pem", clock)
                        if connect:
                            await calls.change(paired, "take")
                        else:
                            native.status(f"Paired with {paired.origin}. {_ALLOW_INPUTS}")
                    case ConnectHub(claim=claim):
                        if (pair := native.pairing()) is None:
                            native.status("Choose Pair with Hub and paste the link from hands phone.")
                        else:
                            await calls.change(pair, claim)
            except (ValueError, RuntimeError, OSError) as error:
                native.status(str(error))
        await calls.change(None, "take")

    def drive() -> None:
        run: Coroutine[object, object, None] = worker()
        asyncio.run(run)

    thread = threading.Thread(target=drive, name="Hands Client call", daemon=True)
    thread.start()
    loop, queue = ready.result()

    def enqueue(command: Command) -> None:
        _ = tell(loop, queue.put_nowait, command)

    def act(action: bytes, value: bytes) -> None:
        try:
            if output is not None:
                if action != b"ready":
                    return
                enqueue("diagnose")
                return
            if action == b"disconnect":
                enqueue("disconnect")
                return
            pasted = read_link(value.decode()) if action == b"pair" else None
            allowed = native.microphone() == "authorized" and eventtap.granted()
            if not allowed:
                if action != b"ready":
                    if native.microphone() == "undetermined":
                        native.ask_microphone()
                    if not eventtap.granted():
                        eventtap.ask()
            if pasted is not None:
                enqueue(PairHub(pasted, allowed))
            elif allowed:
                enqueue(ConnectHub("resume" if action == b"ready" else "take"))
            else:
                native.status(_ALLOW_INPUTS)
        except (ValueError, RuntimeError, OSError) as error:
            native.status(str(error))

    try:
        native.run(act)
    finally:
        _ = tell(loop, queue.put_nowait, None)
        thread.join()


if __name__ == "__main__":
    main()
