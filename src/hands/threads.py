"""Blocking work run off the event loop on threads the process does not wait for, and a queue from threads to the loop.

asyncio.to_thread's executor threads are joined at exit, so work that never returns — a model still loading, a
write to an audio device that is gone — would hold a stopped daemon open for as long as it hangs.
"""

import asyncio
import concurrent.futures
import queue
import threading
from collections.abc import AsyncGenerator, Awaitable, Callable
from types import TracebackType
from typing import Self

from loguru import logger


async def off_loop[T](work: Callable[[], T], name: str) -> T:
    """The result of work run on a daemon thread of its own."""
    return await settles_off_loop(work, name)


def settles_off_loop[T](work: Callable[[], T], name: str) -> asyncio.Future[T]:
    """A future settled with work's outcome once a daemon thread of its own has run it.

    Not a task, so the loop's shutdown does not cancel it: a caller cancelled while waiting can still wait for it.
    """
    loop = asyncio.get_running_loop()
    done: concurrent.futures.Future[T] = concurrent.futures.Future()
    settled = _awaited(loop, done, name)
    threading.Thread(target=_complete, args=(done, work), name=name, daemon=True).start()
    return settled


class SerialThread:
    """One daemon thread that runs the work it is given one piece at a time, in the order given.

    For work that must never overlap, such as writes to one audio stream: a caller cancelled while its work runs
    does not stop the work, and the next piece still waits for it to finish.
    """

    def __init__(self, name: str) -> None:
        self._name = name
        self._queue: queue.SimpleQueue[Callable[[], None] | None] = queue.SimpleQueue()
        self._closed = False
        self._thread = threading.Thread(target=self._serve, name=name, daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        while (work := self._queue.get()) is not None:
            try:
                work()
            except BaseException:
                # [LAW:single-enforcer] work given without a waiter fails here, said, and the thread outlives it, however
                # it failed: everything queued behind it, and everything given later, still runs.
                logger.exception(f"work on {self._name} failed")

    @property
    def closed(self) -> bool:
        """Whether this takes no more work: everything given before it was closed still runs."""
        return self._closed

    @property
    def waiting(self) -> int:
        """How many pieces of work given wait behind the one running."""
        return self._queue.qsize()

    def give(self, work: Callable[[], None]) -> None:
        """Queue work behind everything given before it, and return without waiting for it to run."""
        if self._closed:
            # [LAW:no-silent-failure] queued behind the end of the thread, it would never run, and a waiter never wake.
            raise RuntimeError(f"{self._name} is closed")
        self._queue.put(work)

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

    async def run[T](self, work: Callable[[], T]) -> T:
        """The result of work, once everything given before it has finished and it has run."""
        return await self.settles(work)

    def here(self) -> bool:
        """Whether the thread asking is this one."""
        return threading.current_thread() is self._thread

    def submit[T](self, work: Callable[[], T]) -> concurrent.futures.Future[T]:
        """A future completed with work's outcome, the work queued now, behind everything given before it, and not run
        where the future is cancelled before its turn, as an executor's is."""
        done: concurrent.futures.Future[T] = concurrent.futures.Future()
        self.give(lambda: _complete(done, work))
        return done

    def settles[T](self, work: Callable[[], T]) -> asyncio.Future[T]:
        """A future settled with work's outcome, the work queued now, behind everything given before it: what is given
        after this returns runs after it, which a coroutine of `run` does not promise until it is first awaited. Cancelling
        it stops only the wait: the work still runs in its turn."""
        # The loop first: asked for where none runs, this raises before the work is queued with nobody to wait for it.
        loop = asyncio.get_running_loop()
        return _awaited(loop, self.submit(work), self._name)

    def call[T](self, work: Callable[[], T]) -> T:
        """The result of work, once everything given before it has finished and it has run, waited for on the calling
        thread, which is not an event loop's: a thread that cannot await waits here."""
        if self.here():
            # [LAW:no-silent-failure] work this thread runs waiting on work queued behind it would wait forever.
            raise RuntimeError(
                f"work on {self._name} called for more work on {self._name}, which would wait for it forever"
            )
        return self.submit(work).result()


def _complete[T](done: concurrent.futures.Future[T], work: Callable[[], T]) -> None:
    """[LAW:single-enforcer] the one place work's outcome is taken: run it on this thread, unless its future was cancelled
    first, as an executor's worker does, and complete the future with what it returned or raised."""
    if not done.set_running_or_notify_cancel():
        return
    try:
        result = work()
    except BaseException as error:
        done.set_exception(error)
    else:
        done.set_result(result)


def _awaited[T](loop: asyncio.AbstractEventLoop, done: concurrent.futures.Future[T], name: str) -> asyncio.Future[T]:
    """A future of `loop`'s, settled with `done`'s outcome once it has one: cancelling it lets go of the wait, never of
    the work, which runs on `name`."""
    settled: asyncio.Future[T] = loop.create_future()
    done.add_done_callback(lambda done: _handed(loop, done, settled, name))
    return settled


def _handed[T](
    loop: asyncio.AbstractEventLoop, done: concurrent.futures.Future[T], settled: asyncio.Future[T], name: str
) -> None:
    """Hand `done`'s outcome to the loop `settled` is awaited on, from the thread that completed it. [LAW:no-silent-failure]
    work that failed after its loop had closed is said here, with its exception, as `_copied` says work that failed after
    its waiter had gone: no `_copied` will run to say it. A result is let go of with the loop, as `_copied` lets go of one
    whose waiter has gone."""
    if not tell(loop, _copied, done, settled, name) and (error := done.exception()) is not None:
        logger.opt(exception=error).error(f"work on {name} failed after its loop had closed")


def _copied[T](done: concurrent.futures.Future[T], settled: asyncio.Future[T], name: str) -> None:
    """Settle `settled` with `done`'s outcome, on the loop that awaits it, unless its waiter has gone. [LAW:no-silent-failure]
    work that failed once nobody waited for it any more is said here, as `_serve` says work given with no waiter."""
    match done.exception(), settled.cancelled():
        case None, False:
            settled.set_result(done.result())
        case None, True:
            pass
        case error, False:
            settled.set_exception(error)
        case error, True:
            logger.opt(exception=error).error(f"work on {name} failed after its waiter had gone")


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
