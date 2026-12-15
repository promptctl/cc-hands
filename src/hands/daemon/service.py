"""The Finder controller's voice service. Only the child this process started can be stopped."""

import asyncio
import os
import threading
from collections.abc import Callable, Coroutine, Generator, Mapping
from concurrent.futures import Future
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from hands.daemon import cli
from hands.daemon.starting import Remedy, invocation
from hands.sessions import child, heartbeat
from hands.sessions.home import Home
from hands.sessions.waitstatus import Exited


class Voice(Protocol):
    @property
    def pid(self) -> int: ...
    def ended(self) -> child.Ending | child.Lost | None: ...
    def stop(self) -> bool: ...


class Process(Protocol):
    @property
    def pid(self) -> int: ...
    def stopped(self, grace: float) -> Coroutine[object, object, child.Ending | child.Lost | child.Unreaped]: ...


@dataclass(frozen=True)
class Owned:
    loop: asyncio.AbstractEventLoop
    running: Process
    result: Future[child.Ending | child.Lost]

    @property
    def pid(self) -> int:
        return self.running.pid

    def ended(self) -> child.Ending | child.Lost | None:
        return self.result.result() if self.result.done() else None

    def stop(self) -> bool:
        stopping: Coroutine[object, object, child.Ending | child.Lost | child.Unreaped] = self.running.stopped(12)
        outcome = asyncio.run_coroutine_threadsafe(stopping, self.loop).result()
        return not isinstance(outcome, (child.Unreaped, child.Lost))


type Launch = Callable[[], Voice | child.NeverStarted]


@contextmanager
def launcher(children: child.SpawnedChildren, home: Home, environment: Mapping[str, str]) -> Generator[Launch]:
    """[LAW:effects-at-boundaries] The child and its reaper have one loop across all the guide's callbacks."""
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, name="Hands service supervision")
    thread.start()

    async def start() -> Voice | child.NeverStarted:
        argv = invocation(home, "run", f"--app-parent={os.getpid()}")
        running = children.start(argv, home.root, environment, child.Null())
        if isinstance(running, child.NeverStarted):
            return running
        result: Future[child.Ending | child.Lost] = Future()
        running.ended.add_done_callback(lambda done: result.set_result(done.result()))
        return Owned(loop, running, result)

    def launch() -> Voice | child.NeverStarted:
        work: Coroutine[object, object, Voice | child.NeverStarted] = start()
        return asyncio.run_coroutine_threadsafe(work, loop).result()

    try:
        yield launch
    finally:
        _ = loop.call_soon_threadsafe(loop.stop)
        thread.join()
        loop.close()


def owner(path: Path) -> int | None:
    """Inspect the service lock only from the controller, never from the process holding it."""
    try:
        with path.open("rb") as lock:
            return cli.holder(lock.fileno())
    except FileNotFoundError:
        return None


@dataclass(frozen=True)
class Observed:
    child: Voice
    verdict: heartbeat.Up | heartbeat.Unresponsive

    @property
    def expired(self) -> bool:
        return any(item.kind == heartbeat.LOGIN_EXPIRED.kind for item in heartbeat.last_said(self.verdict))


@dataclass(frozen=True)
class Starting:
    """The service has no matching live heartbeat yet."""


type State = Observed | Starting | Remedy


class Service:
    """AppKit's Quit can run even when the guide is waiting for Terminal. Keep that decision across exec."""

    def __init__(self, launch: Launch, holder: Callable[[], int | None], look: Callable[[], heartbeat.Verdict]) -> None:
        self._launch = launch
        self._holder = holder
        self._look = look
        self._child: Voice | None = None
        self._lock = threading.Lock()
        self._quitting = False

    @property
    def active(self) -> bool:
        with self._lock:
            return self._child is not None

    def start(self) -> State:
        with self._lock:
            if self._quitting:
                return Remedy.BUSY
            if self._child is None:
                if self._holder() is not None:
                    return Remedy.BUSY
                launched = self._launch()
                if isinstance(launched, child.NeverStarted):
                    return Remedy.START
                self._child = launched
            return self._read(self._child)

    def read(self) -> State:
        with self._lock:
            if self._child is None:
                return Remedy.START
            return self._read(self._child)

    def _read(self, voice: Voice) -> State:
        # [LAW:single-enforcer] No standalone heartbeat or directory marker can identify an app-owned service.
        verdict = self._look()
        holder = self._holder()
        if (ending := voice.ended()) is not None:
            self._child = None
            if isinstance(ending, Exited) and ending.code in Remedy:
                return Remedy(ending.code)
            return Remedy.START
        if (
            isinstance(verdict, (heartbeat.Up, heartbeat.Unresponsive))
            and isinstance(verdict.status.writer, heartbeat.Run)
            and verdict.status.pid == holder == voice.pid
        ):
            return Observed(voice, verdict)
        return Starting()

    def stop_expired(self, offered: Observed) -> bool:
        with self._lock:
            if self._quitting or self._child is not offered.child:
                return False
            latest = self._read(offered.child)
            if not isinstance(latest, Observed) or not latest.expired:
                return False
            if latest.verdict.status.started_at != offered.verdict.status.started_at:
                return False
            return self._stop()

    def quit(self) -> bool:
        with self._lock:
            self._quitting = True
            return self._stop()

    def _stop(self) -> bool:
        if self._child is not None:
            if not self._child.stop():
                return False
            self._child = None
        return True
