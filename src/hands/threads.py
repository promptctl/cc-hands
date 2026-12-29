"""Blocking work run off the event loop on threads the process does not wait for, and a queue from threads to the loop.

asyncio.to_thread's executor threads are joined at exit, so work that never returns — a model still loading, a
write to an audio device that is gone — would hold a stopped daemon open for as long as it hangs.
"""

import asyncio
import concurrent.futures
import queue
import threading
from collections.abc import AsyncGenerator, Awaitable, Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from types import TracebackType
from typing import Protocol, Self, final, override

from loguru import logger


@contextmanager
def pending_input[T](value: T) -> Generator[Callable[[], T | None]]:
    """Let a worker claim the input once. Leaving the scope releases it if the worker has yet to take it."""
    ownership = threading.Lock()
    waiting: T | None = value

    def claim() -> T | None:
        nonlocal waiting
        with ownership:
            claimed, waiting = waiting, None
        return claimed

    try:
        yield claim
    finally:
        # [LAW:carrying-cost] The queued callable can outlive the waiter without keeping the unclaimed input.
        _ = claim()


async def off_loop[T](work: Callable[[], T], name: str) -> T:
    """The result of work run on a daemon thread of its own."""
    return await settles_off_loop(work, name)


def settles_off_loop[T](work: Callable[[], T], name: str) -> asyncio.Future[T]:
    """A future settled with work's outcome once a daemon thread of its own has run it.

    Not a task, so the loop's shutdown does not cancel it: a caller cancelled while waiting can still wait for it.
    """
    loop = asyncio.get_running_loop()
    done = _Future[T](name)
    settled = _awaited(loop, done)
    threading.Thread(target=_answered, args=(done, work), name=name, daemon=True).start()
    return settled


@dataclass(frozen=True)
class Serving:
    """What a serial thread is doing, said with no clock: how many pieces of work it has begun, whether the last of them
    is still running, its waiter not yet told how it ended, and how many wait behind it.

    [LAW:effects-at-boundaries] how long a piece has run is its reader's to say, on the reader's own clock (`still`)."""

    begun: int
    running: bool
    waiting: int

    def still(self, earlier: "Serving") -> bool:
        """Whether the piece running now was already running at `earlier`: then it has run at least as long as lies
        between the two readings, by whatever clock their reader read them on."""
        return earlier.running and self.running and earlier.begun == self.begun


@dataclass(frozen=True)
class Sighting[At]:
    """A serial thread seen doing `serving`, `at` a moment on its reader's own clock."""

    serving: Serving
    at: At


def sighted[At](earlier: Sighting[At] | None, serving: Serving, at: At) -> Sighting[At]:
    """[LAW:single-enforcer] the first sighting of the piece `serving` runs: `earlier`, where that piece was already
    running then, and this one, `at`, where it is another, or none runs."""
    match earlier:
        case Sighting(serving=seen) if serving.still(seen):
            return earlier
        case _:
            return Sighting(serving, at)


class SerialThread:
    """One daemon thread that runs the work it is given one piece at a time, in the order given.

    For work that must never overlap, such as writes to one audio stream: a caller cancelled while its work runs
    does not stop the work, and the next piece still waits for it to finish.
    """

    def __init__(self, name: str) -> None:
        # Each piece of work, its future bound in: run in turn, each for its own type.
        self._queue: queue.SimpleQueue[Callable[[], None] | None] = queue.SimpleQueue()
        # [LAW:one-source-of-truth] what the thread is doing, one value changed and read under `_changed` alone, by the
        # thread as it takes and ends each piece and by whatever gives it one: what `serving` says and `drain` waits on.
        self._changed = threading.Condition()
        self._serving = Serving(0, False, 0)
        self._closed = False
        self._thread = _Worker(self, self._serve, name)
        self._thread.start()

    def _serve(self) -> None:
        while (piece := self._queue.get()) is not None:
            try:
                piece()
            finally:
                # [LAW:carrying-cost] An idle worker may wait indefinitely. Release the completed callable and its
                # future before reporting idle or blocking in the next queue read.
                del piece
                self._now(lambda now: replace(now, running=False))

    def _run[T](self, done: "_Future[T]", work: Callable[[], T]) -> None:
        # A piece cancelled before its turn never begins.
        begins = done.set_running_or_notify_cancel()
        self._now(lambda now: Serving(now.begun + int(begins), begins, now.waiting - 1))
        if begins:
            _answered(done, work)

    def _now(self, change: Callable[[Serving], Serving]) -> None:
        with self._changed:
            self._serving = change(self._serving)
            self._changed.notify_all()

    @property
    def name(self) -> str:
        """What the thread is called: its thread's own name."""
        return self._thread.name

    @property
    def closed(self) -> bool:
        """Whether this takes no more work: everything given before it was closed still runs."""
        return self._closed

    def serving(self) -> Serving:
        """What this thread is doing now."""
        with self._changed:
            return self._serving

    def give(self, work: Callable[[], None]) -> None:
        """Queue work behind everything given before it, and return without waiting for it to run: nothing waits for
        what it comes to, so a failure it comes to is said."""
        self._submitted(work).let_go()

    async def __aenter__(self) -> Self:
        return self

    def __aexit__(
        self, _exc_type: type[BaseException] | None, _exc: BaseException | None, _tb: TracebackType | None
    ) -> Awaitable[None]:
        return self.close()

    async def close(self) -> None:
        """Once everything given before this has run and the thread has ended, whichever close asked first."""
        with self._changed:
            if not self._closed:
                self._closed = True
                self._queue.put(None)
        await off_loop(self._thread.join, f"ending {self.name}")

    def idle(self) -> bool:
        """Whether every piece given this thread has run to its end, its waiter told."""
        return _idle(self.serving())

    def drain(self) -> None:
        """Once every piece given this thread has run to its end, its waiter told, waited for on the calling thread:
        those given while it waits too."""
        if self.here():
            # [LAW:no-silent-failure] this thread waiting for its own work to end would wait forever.
            raise RuntimeError(f"work on {self.name} waited for the work on {self.name} to end, which is forever")
        with self._changed:
            _ = self._changed.wait_for(lambda: _idle(self._serving))

    def here(self) -> bool:
        """Whether the thread asking is this one."""
        return threading.current_thread() is self._thread

    def submit[T](self, work: Callable[[], T]) -> concurrent.futures.Future[T]:
        """A future completed with work's outcome, the work queued now, behind everything given before it: not run where
        the future is cancelled before its turn, as an executor's is, and once it runs, a cancel lets go of its outcome,
        so a failure it comes to is said."""
        return self._submitted(work)

    def _submitted[T](self, work: Callable[[], T]) -> "_Future[T]":
        done = _Future[T](self.name)
        with self._changed:
            if self._closed:
                # [LAW:no-silent-failure] queued behind the end of the thread, it would never run, and a waiter never wake.
                raise RuntimeError(f"{self.name} is closed")
            # Counted and queued as one, under the lock a close takes, so nothing given lands behind the end.
            self._serving = replace(self._serving, waiting=self._serving.waiting + 1)
            self._queue.put(lambda: self._run(done, work))
        return done

    def settles[T](self, work: Callable[[], T]) -> asyncio.Future[T]:
        """A future settled with work's outcome, the work queued now, behind everything given before it: what is given
        after this returns runs after it. Cancelling it stops only the wait: the work still runs in its turn, and a
        failure it comes to is said."""
        # The loop first: asked for where none runs, this raises before the work is queued with nobody to wait for it.
        loop = asyncio.get_running_loop()
        return _awaited(loop, self._submitted(work))

    def call[T](self, work: Callable[[], T]) -> T:
        """The result of work, once everything given before it has finished and it has run, waited for on the calling
        thread, which is not an event loop's: a thread that cannot await waits here. A wait broken off, as a signal's
        exception breaks it, cancels the work where it has not begun, and lets go of it where it has, so a failure it
        comes to is said."""
        if self.here():
            # [LAW:no-silent-failure] work this thread runs waiting on work queued behind it would wait forever.
            raise RuntimeError(
                f"work on {self.name} called for more work on {self.name}, which would wait for it forever"
            )
        done = self._submitted(work)
        try:
            # The wait alone: it raises only where it is broken off, never with what the work came to.
            _ = concurrent.futures.wait((done,))
        except BaseException:
            _ = done.cancel()
            raise
        return done.result()


def _idle(serving: Serving) -> bool:
    return not serving.running and serving.waiting == 0


def serial_threads() -> list[SerialThread]:
    """Every serial thread whose thread has not ended, read off the threads the process runs: no registry of its own."""
    return [thread.serial for thread in threading.enumerate() if isinstance(thread, _Worker)]


@final
class _Worker(threading.Thread):
    """A serial thread's worker thread, the one that runs its pieces, which knows the serial thread it is."""

    def __init__(self, serial: SerialThread, serve: Callable[[], None], name: str) -> None:
        super().__init__(target=serve, name=name, daemon=True)
        self.serial = serial


def _answered[T](done: "_Future[T]", work: Callable[[], T]) -> None:
    """[LAW:single-enforcer] the one place work's outcome is taken: run it on this thread, and complete `done` with what
    it returned or raised."""
    try:
        result = work()
    except BaseException as error:
        done.set_exception(error)
    else:
        done.set_result(result)


@final
class _Future[T](concurrent.futures.Future[T]):
    """Work's future, which knows when nobody will read it. [LAW:single-enforcer] the one place a failure with no reader
    is said, however its reader left or never was: work given with no waiter, a `call` broken off, a `settles` whose waiter
    was cancelled or whose loop has closed, or an executor's future cancelled once its work ran."""

    def __init__(self, name: str) -> None:
        super().__init__()
        self._name = name
        # Whether nobody will read this: set once, however many of the ways a reader leaves come to pass.
        self._let_go = False
        self._letting_go = threading.Lock()

    @override
    def cancel(self) -> bool:
        """Its reader leaving: work not yet begun never runs, and the outcome of work that has is let go of, as asyncio
        leaves the future of `run_in_executor` when the task awaiting it is cancelled."""
        cancelled = super().cancel()
        if not cancelled:
            self.let_go()
        return cancelled

    def let_go(self) -> None:
        """Nobody will read this: a failure it has come to, or comes to, is said."""
        with self._letting_go:
            if self._let_go:
                return
            self._let_go = True
        self.add_done_callback(self._said)

    def _said(self, done: concurrent.futures.Future[T]) -> None:
        if not done.cancelled() and (error := done.exception()) is not None:
            logger.opt(exception=error).error(f"work on {self._name} failed with nothing waiting for its outcome")


def _awaited[T](loop: asyncio.AbstractEventLoop, done: _Future[T]) -> asyncio.Future[T]:
    """A future of `loop`'s, settled with `done`'s outcome once it has one: cancelling it lets go of the wait, never of
    the work."""
    settled: asyncio.Future[T] = loop.create_future()
    settled.add_done_callback(lambda settled: done.let_go() if settled.cancelled() else None)
    done.add_done_callback(lambda _: _handed(loop, done, settled))
    return settled


def _handed[T](loop: asyncio.AbstractEventLoop, done: _Future[T], settled: asyncio.Future[T]) -> None:
    """Hand `done`'s outcome to the loop `settled` is awaited on, from the thread that completed it: where the loop has
    closed, nobody is left to read it, so it is let go of. A result is let go of with the loop."""
    if not tell(loop, _copied, done, settled):
        done.let_go()


def _copied[T](done: concurrent.futures.Future[T], settled: asyncio.Future[T]) -> None:
    """Settle `settled` with `done`'s outcome, on the loop that awaits it, unless its waiter has gone, which let go of
    `done` as it went."""
    match done.exception(), settled.cancelled():
        case None, False:
            settled.set_result(done.result())
        case error, False:
            settled.set_exception(error)
        case _, True:
            pass


class _EventWaiter(Protocol):
    def wait(self) -> Awaitable[bool]: ...


class ThreadsafeQueue[Item]:
    """A multi-producer, single-consumer (MPSC) FIFO queue, consumed once: any thread may put, and one consumer on the event
    loop receives every item in the order put.

    [LAW:no-ambient-temporal-coupling] a put needs no loop, unlike a `tell` onto an `asyncio.Queue`: what is put before
    the consumer begins, from any thread, waits for it in order. Once it closes, pending and later items are released."""

    def __init__(self) -> None:
        self._items: queue.SimpleQueue[Item] | None = queue.SimpleQueue()
        # Wakes the one consumer after a put, for as long as it is subscribed.
        self._wake_consumer: Callable[[], None] | None = None

    def put(self, item: Item) -> None:
        """Queue `item` behind everything put before it, from any thread, until the consumer closes."""
        if (items := self._items) is None:
            return
        items.put(item)
        # Closing detaches the queue even if a producer is still notifying the loop.
        del items
        match self._wake_consumer:
            case None:
                pass
            case wake:
                wake()

    async def consume(self) -> AsyncGenerator[Item]:
        """Every item put, from the first, in the order put, on the loop this runs on, until it is closed.

        [LAW:single-enforcer] consumed once: an item is read in the context of every item before it, so a second
        consumer, beside the first or after it, raises rather than begin partway through."""
        if (items := self._items) is None or self._wake_consumer is not None:
            raise RuntimeError("this queue has already been consumed, and is consumed once")
        loop, put = asyncio.get_running_loop(), asyncio.Event()
        waiting: _EventWaiter = put

        def wake() -> None:
            # A put once the loop has closed is let go of with the run: no consumer is left to take it.
            _ = tell(loop, put.set)

        self._wake_consumer = wake
        try:
            while True:
                put.clear()
                while not items.empty():
                    yield items.get_nowait()
                await waiting.wait()
        finally:
            self.close()

    def close(self) -> None:
        """Release the queue once its reader has stopped or will never start."""
        self._items = None
        self._wake_consumer = None


def tell[*Args](loop: asyncio.AbstractEventLoop, callback: Callable[[*Args], object], *args: *Args) -> bool:
    """Whether `callback` was put on `loop` to run, from whichever thread: not where the loop has closed, which is only
    once the run has ended.

    [LAW:single-enforcer] the one hop onto a loop from another thread in hands (tests/test_threads_boundary.py), so a
    loop that has closed is met here alone. [LAW:nothing-unseen] what letting go of a callback means is its caller's to
    say, as only the caller knows what it carried: a failure is said, with its exception, and news that came after the
    run ended, a key, a buffer captured, an answer whose asker is gone, is let go of with the run."""
    try:
        loop.call_soon_threadsafe(callback, *args)
    except RuntimeError:
        # The one RuntimeError the hop raises is for a loop that has closed.
        return False
    return True
