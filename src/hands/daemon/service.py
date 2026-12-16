"""The Finder controller's voice service. Only the child this process started can be stopped."""

import asyncio
import os
import threading
from collections.abc import Awaitable, Callable, Coroutine, Generator, Mapping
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
from hands.threads import tell


class Voice(Protocol):
    @property
    def pid(self) -> int: ...
    def ended(self) -> child.Ending | child.Lost | None: ...
    def stop(self) -> bool: ...


class Process(Protocol):
    @property
    def pid(self) -> int: ...
    def stopped(self, grace: float) -> Coroutine[object, object, child.Ending | child.Lost | child.Unreaped]: ...


def submit[T](loop: asyncio.AbstractEventLoop, work: Callable[[], Awaitable[T]]) -> Future[T]:
    """Start a guide request on the supervisor. A withdrawn request may still be winding down."""
    result = Future[T]()

    def completed(done: asyncio.Future[T]) -> None:
        # Keep cancellation available until the last step. Claim publication atomically,
        # after taking the task's outcome even if its page has gone.
        try:
            value = done.result()
        except BaseException as error:
            if result.set_running_or_notify_cancel():
                result.set_exception(error)
        else:
            if result.set_running_or_notify_cancel():
                result.set_result(value)

    def schedule() -> None:
        if result.cancelled():
            return
        try:
            task = asyncio.ensure_future(work())
        except BaseException as error:
            if result.set_running_or_notify_cancel():
                result.set_exception(error)
            return

        def finished(page: Future[T]) -> None:
            if page.cancelled():
                _ = tell(loop, task.cancel)

        task.add_done_callback(completed)
        result.add_done_callback(finished)

    if not tell(loop, schedule):
        raise RuntimeError("The Hands supervisor is closed.")
    return result


def on_supervisor[T](loop: asyncio.AbstractEventLoop, work: Callable[[], Awaitable[T]]) -> T:
    """Launch and stop wait off the main thread for the supervisor's result."""
    return submit(loop, work).result()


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
        outcome = on_supervisor(self.loop, lambda: self.running.stopped(12))
        # The worker waits for the same reaper after the grace period. AppKit keeps
        # showing Stopping until the kernel actually gives up the process.
        if isinstance(outcome, child.Unreaped):
            outcome = self.result.result()
        return not isinstance(outcome, child.Lost)


type Launch = Callable[[], Voice | child.NeverStarted]


@contextmanager
def launcher(children: child.SpawnedChildren, home: Home, environment: Mapping[str, str]) -> Generator[tuple[Launch, asyncio.AbstractEventLoop]]:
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

    def launching() -> Awaitable[Voice | child.NeverStarted]:
        return start()

    def launch() -> Voice | child.NeverStarted:
        return on_supervisor(loop, launching)

    try:
        yield launch, loop
    finally:
        if not tell(loop, loop.stop):
            raise RuntimeError("The Hands supervisor closed unexpectedly.")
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
    history_gap: bool

    def same_run(self, state: "State") -> bool:
        return (
            isinstance(state, Observed) and self.child is state.child
            and self.verdict.status.started_at == state.verdict.status.started_at
        )

    @property
    def expired(self) -> bool:
        return any(item.kind == heartbeat.LOGIN_EXPIRED.kind for item in heartbeat.last_said(self.verdict))


@dataclass(frozen=True)
class Starting:
    """The service has no matching live heartbeat yet."""


type State = Observed | Starting | Remedy | heartbeat.Unreadable


class Service:
    """AppKit's Quit can run even when the guide is waiting for Terminal. Keep that decision across exec."""

    def __init__(self, launch: Launch, holder: Callable[[], int | None], look: Callable[[], heartbeat.Verdict]) -> None:
        self._launch = launch
        self._holder = holder
        self._look = look
        self._child: Voice | None = None
        self._lock = threading.Lock()
        self._quitting = False
        self._stopped = Remedy.START
        self._history_gap = False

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
                    self._stopped = Remedy.BUSY
                    return self._stopped
                launched = self._launch()
                if isinstance(launched, child.NeverStarted):
                    self._stopped = Remedy.START
                    return self._stopped
                self._child = launched
            return self._read(self._child)

    def read(self) -> State:
        with self._lock:
            if self._child is None:
                return self._stopped
            return self._read(self._child)

    def _read(self, voice: Voice) -> State:
        # [LAW:single-enforcer] No standalone heartbeat or directory marker can identify an app-owned service.
        verdict = self._look()
        holder = self._holder()
        if (ending := voice.ended()) is not None:
            self._child = None
            self._stopped = Remedy(ending.code) if isinstance(ending, Exited) and ending.code in Remedy else Remedy.START
            return self._stopped
        if isinstance(verdict, heartbeat.Unreadable) and holder == voice.pid:
            return verdict
        if (
            isinstance(verdict, (heartbeat.Up, heartbeat.Unresponsive))
            and isinstance(verdict.status.writer, heartbeat.Run)
            and verdict.status.pid == holder == voice.pid
        ):
            # [LAW:no-silent-failure] A replacement after local playback starts a fresh log writer.
            # Its successful writes cannot repair a missing receipt observed by this controller.
            self._history_gap |= any(item.kind == heartbeat.HISTORY_GAP.kind for item in heartbeat.last_said(verdict))
            return Observed(voice, verdict, self._history_gap)
        return Starting()

    def stop_for_setup(self, offered: Observed) -> bool:
        with self._lock:
            if self._quitting or self._child is not offered.child:
                return False
            latest = self._read(offered.child)
            if not isinstance(latest, Observed) or not offered.same_run(latest) or latest.expired:
                return False
            return self._stop()

    def stop_expired(self, offered: Observed) -> bool:
        with self._lock:
            if self._quitting or self._child is not offered.child:
                return False
            latest = self._read(offered.child)
            if not isinstance(latest, Observed) or not latest.expired:
                return False
            if not offered.same_run(latest):
                return False
            return self._stop()

    def pause(self) -> bool:
        """Release this controller's voice child for an explicit settings change."""
        with self._lock:
            return not self._quitting and self._stop()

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
