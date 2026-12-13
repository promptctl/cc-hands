"""Blocking work run off the event loop on threads the process does not wait for, and a queue from threads to the loop.

asyncio.to_thread's executor threads are joined at exit, so work that never returns — a model still loading, a
write to an audio device that is gone — would hold a stopped daemon open for as long as it hangs.
"""

import asyncio
import concurrent.futures
import queue
import threading
from collections.abc import AsyncGenerator, Awaitable, Callable
from dataclasses import dataclass
from functools import partial
from types import TracebackType
from typing import Self, final, override

from loguru import logger


async def off_loop[T](work: Callable[[], T], name: str) -> T:
    """The result of work run on a daemon thread of its own."""
    return await settles_off_loop(work, name)


def settles_off_loop[T](work: Callable[[], T], name: str) -> asyncio.Future[T]:
    """A future settled with work's outcome once a daemon thread of its own has run it.

    Not a task, so the loop's shutdown does not cancel it: a caller cancelled while waiting can still wait for it.
    """
    loop = asyncio.get_running_loop()
    done = _Answer[T](name)
    settled = _awaited(loop, done)
    threading.Thread(target=_complete, args=(done, work), name=name, daemon=True).start()
    return settled


@dataclass(frozen=True)
class Serving:
    """What a serial thread is doing, said with no clock: how many pieces of work it has begun, whether the last of them
    is still running, and how many wait behind it.

    [LAW:effects-at-boundaries] how long a piece has run is its reader's to say, on the reader's own clock: the piece a
    thread has begun the same number of while it runs at two readings has run at least as long as lies between them."""

    begun: int
    running: bool
    waiting: int


class SerialThread:
    """One daemon thread that runs the work it is given one piece at a time, in the order given.

    For work that must never overlap, such as writes to one audio stream: a caller cancelled while its work runs
    does not stop the work, and the next piece still waits for it to finish.
    """

    def __init__(self, name: str) -> None:
        self._name = name
        # [LAW:one-source-of-truth] the queue counts every piece given until it has run to its end, its waiter told: what
        # `idle` reads and `drain` waits out.
        self._queue: queue.Queue[_Piece | None] = queue.Queue()
        self._closed = False
        # [LAW:no-shared-mutable-globals] pieces begun and whether the last is running, written only by the thread itself,
        # as one value, so a reader on any thread never sees one of the two without the other.
        self._now = (0, False)
        self._thread = _Serving(self, self._serve, name)
        self._thread.start()

    def _serve(self) -> None:
        while (piece := self._queue.get()) is not None:
            self._run(piece)
            self._queue.task_done()
        # The close's own, so a drain asked for after it waits for the end and no longer.
        self._queue.task_done()

    def _run(self, piece: "_Piece") -> None:
        if not piece.begins():
            # Cancelled before its turn: it never begins.
            return
        begun = self._now[0] + 1
        self._now = (begun, True)
        try:
            tell_waiter = piece.run()
        except BaseException:
            # [LAW:single-enforcer] work given without a waiter fails here, said, and the thread outlives it, however
            # it failed: everything queued behind it, and everything given later, still runs.
            logger.exception(f"work on {self._name} failed")
            tell_waiter = _nobody
        # Ended before its waiter wakes, so a waiter that has its answer finds this thread no longer running it.
        self._now = (begun, False)
        tell_waiter()

    @property
    def name(self) -> str:
        """What the thread is called: its thread's own name."""
        return self._name

    @property
    def closed(self) -> bool:
        """Whether this takes no more work: everything given before it was closed still runs."""
        return self._closed

    def serving(self) -> Serving:
        """What this thread is doing now."""
        begun, running = self._now
        return Serving(begun, running, self._queue.qsize())

    def give(self, work: Callable[[], None]) -> None:
        """Queue work behind everything given before it, and return without waiting for it to run."""
        self._put(_Piece(_always, partial(_unwaited, work)))

    def _put(self, piece: "_Piece") -> None:
        if self._closed:
            # [LAW:no-silent-failure] queued behind the end of the thread, it would never run, and a waiter never wake.
            raise RuntimeError(f"{self._name} is closed")
        self._queue.put(piece)

    async def __aenter__(self) -> Self:
        return self

    def __aexit__(
        self, _exc_type: type[BaseException] | None, _exc: BaseException | None, _tb: TracebackType | None
    ) -> Awaitable[None]:
        return self.close()

    async def close(self) -> None:
        """Once everything given before this has run and the thread has ended, whichever close asked first."""
        self._closed = True
        self._queue.put(None)
        await off_loop(self._thread.join, f"ending {self._name}")

    def idle(self) -> bool:
        """Whether every piece given this thread has run to its end, its waiter told."""
        return self._queue.unfinished_tasks == 0

    def drain(self) -> None:
        """Once every piece given this thread has run to its end, its waiter told, waited for on the calling thread:
        those given while it waits too."""
        if self.here():
            # [LAW:no-silent-failure] this thread waiting for its own work to end would wait forever.
            raise RuntimeError(f"work on {self._name} waited for the work on {self._name} to end, which is forever")
        self._queue.join()

    async def run[T](self, work: Callable[[], T]) -> T:
        """The result of work, once everything given before it has finished and it has run."""
        return await self.settles(work)

    def here(self) -> bool:
        """Whether the thread asking is this one."""
        return threading.current_thread() is self._thread

    def submit[T](self, work: Callable[[], T]) -> concurrent.futures.Future[T]:
        """A future completed with work's outcome, the work queued now, behind everything given before it: not run where
        the future is cancelled before its turn, as an executor's is, and once it runs, a cancel lets go of its outcome,
        so a failure it comes to is said."""
        return self._submitted(work)

    def _submitted[T](self, work: Callable[[], T]) -> "_Answer[T]":
        done = _Answer[T](self._name)
        self._put(_Piece(done.set_running_or_notify_cancel, partial(_answered, done, work)))
        return done

    def settles[T](self, work: Callable[[], T]) -> asyncio.Future[T]:
        """A future settled with work's outcome, the work queued now, behind everything given before it: what is given
        after this returns runs after it, which a coroutine of `run` does not promise until it is first awaited. Cancelling
        it stops only the wait: the work still runs in its turn, and a failure it comes to is said."""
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
                f"work on {self._name} called for more work on {self._name}, which would wait for it forever"
            )
        done = self.submit(work)
        try:
            return done.result()
        except BaseException as error:
            # The wait broken off, not the work's own failure, which `result` has just handed its one reader.
            if not done.done() or done.exception() is not error:
                _ = done.cancel()
            raise


def serial_threads() -> list[SerialThread]:
    """Every serial thread whose thread has not ended, read off the threads the process runs: no registry of its own."""
    return [thread.serial for thread in threading.enumerate() if isinstance(thread, _Serving)]


@final
class _Serving(threading.Thread):
    """A serial thread's own thread, which knows the serial thread it runs."""

    def __init__(self, serial: SerialThread, serve: Callable[[], None], name: str) -> None:
        super().__init__(target=serve, name=name, daemon=True)
        self.serial = serial


@dataclass(frozen=True)
class _Piece:
    """A piece of work given a serial thread: whether it begins in its turn, and running it, which gives back what tells
    its waiter how it ended, so the thread marks it ended first."""

    begins: Callable[[], bool]
    run: Callable[[], Callable[[], None]]


def _always() -> bool:
    return True


def _nobody() -> None:
    """Tells nobody: the work had no waiter."""


def _unwaited(work: Callable[[], None]) -> Callable[[], None]:
    """Run work given with no waiter: its failure is the serving thread's to say."""
    work()
    return _nobody


def _answered[T](done: "_Answer[T]", work: Callable[[], T]) -> Callable[[], None]:
    """Run work and give back what hands its outcome to `done`'s waiter."""
    try:
        result = work()
    except BaseException as error:
        # Bound now: the name `error` is gone once the handler ends.
        return partial(done.set_exception, error)
    return partial(done.set_result, result)


@final
class _Answer[T](concurrent.futures.Future[T]):
    """Work's future, which knows when nobody will read it. [LAW:single-enforcer] the one place a failure with no reader
    is said, however its waiter left: a `call` broken off, a `settles` whose waiter was cancelled or whose loop has closed,
    or an executor's future cancelled once its work ran."""

    def __init__(self, name: str) -> None:
        super().__init__()
        self._name = name
        self._let_go = False
        self._letting_go = threading.Lock()

    @override
    def cancel(self) -> bool:
        """Cancelled before its work begins, the work never runs; once it has, its outcome is let go of."""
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
            logger.opt(exception=error).error(f"work on {self._name} failed after its waiter had gone")


def _complete[T](done: _Answer[T], work: Callable[[], T]) -> None:
    """Run work on this thread, unless its future was cancelled first, as an executor's worker does, and complete the
    future with what it returned or raised."""
    if done.set_running_or_notify_cancel():
        _answered(done, work)()


def _awaited[T](loop: asyncio.AbstractEventLoop, done: _Answer[T]) -> asyncio.Future[T]:
    """A future of `loop`'s, settled with `done`'s outcome once it has one: cancelling it lets go of the wait, never of
    the work."""
    settled: asyncio.Future[T] = loop.create_future()
    settled.add_done_callback(lambda settled: done.let_go() if settled.cancelled() else None)
    done.add_done_callback(lambda _: _handed(loop, done, settled))
    return settled


def _handed[T](loop: asyncio.AbstractEventLoop, done: _Answer[T], settled: asyncio.Future[T]) -> None:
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


class ThreadsafeQueue[Item]:
    """A multi-producer, single-consumer (MPSC) FIFO queue, consumed once: any thread may put, and one consumer on the event
    loop receives every item in the order put.

    [LAW:no-ambient-temporal-coupling] a put needs no loop, unlike a `tell` onto an `asyncio.Queue`: what is put before
    the consumer begins, from any thread, waits for it in order."""

    def __init__(self) -> None:
        self._items: queue.SimpleQueue[Item] = queue.SimpleQueue()
        # Wakes the one consumer after a put; None until it begins, and kept once it has closed, so none begins again.
        self._wake_consumer: Callable[[], None] | None = None

    def put(self, item: Item) -> None:
        """Queue `item` behind everything put before it, from any thread."""
        self._items.put(item)
        match self._wake_consumer:
            case None:
                pass
            case wake:
                wake()

    async def consume(self) -> AsyncGenerator[Item]:
        """Every item put, from the first, in the order put, on the loop this runs on, until it is closed.

        [LAW:single-enforcer] consumed once: an item is read in the context of every item before it, so a second
        consumer, beside the first or after it, raises rather than begin partway through."""
        if self._wake_consumer is not None:
            raise RuntimeError("this queue has already been consumed, and is consumed once")
        loop, put = asyncio.get_running_loop(), asyncio.Event()

        def wake() -> None:
            # A put once the loop has closed is let go of with the run: no consumer is left to take it.
            _ = tell(loop, put.set)

        self._wake_consumer = wake
        while True:
            put.clear()
            while not self._items.empty():
                yield self._items.get_nowait()
            await put.wait()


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
