"""The one clock hands reads: monotonic time a unit reads its deadlines off and waits them out on, the wall clock Claude
Code stamps its statuses and records with, the calls scheduled on that time, and the ids and randomness minted beside it.

[LAW:effects-at-boundaries] `SystemClock` is the only reader of the machine's time, ids, and randomness in hands
(tests/test_clock_boundary.py holds every other module to it), and `hands.virtualclock.VirtualClock` is the same
interface on a time a test moves. A budget's deadline and the wait that enforces it are one clock's: read off one and
enforced on another, a test that stops time still loses to a loaded machine's real seconds.
"""

from __future__ import annotations

import asyncio
import queue
import secrets
import threading
import time
import uuid
from collections import deque
from collections.abc import Awaitable, Callable, Collection
from contextlib import AbstractAsyncContextManager
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Literal, Protocol

from hands.core.status import Stamp

if TYPE_CHECKING:
    from types import TracebackType


class Scheduled(Protocol):
    """A call the clock will make, until it is cancelled."""

    def cancel(self) -> None: ...


class Timeout(AbstractAsyncContextManager["Timeout"], Protocol):
    """`asyncio.Timeout` on a clock: the block it guards is cancelled at its next wait once `now()` reaches its deadline,
    and raises `TimeoutError`; a deadline of None never comes.

    [LAW:no-ambient-temporal-coupling] a block entered once its deadline has come does not run, and raises `TimeoutError` as
    it is entered: asyncio's runs it, so one that never waits would end ok past its deadline, and what a budget spent
    before its work began came to would hang on the work's shape."""

    def reschedule(self, when: float | None) -> None: ...

    def expired(self) -> bool:
        """Whether the deadline came due, so the block was cancelled by it or never ran."""
        ...


class Clock(Protocol):
    def now(self) -> float:
        """Monotonic seconds, on the timeline `sleep` and `call_at` count."""
        ...

    def wall(self) -> datetime:
        """The wall clock, in UTC."""
        ...

    def sleep(self, seconds: float) -> Awaitable[None]:
        """Ends once `seconds` have passed since it was asked for."""
        ...

    def call_at(self, when: float, callback: Callable[[], object]) -> Scheduled:
        """Calls `callback` on the running loop once `now()` reaches `when`."""
        ...

    def timeout(self, seconds: float | None) -> Timeout:
        """Guards a block with a deadline `seconds` from now."""
        ...

    def token(self, nbytes: int) -> str:
        """`nbytes` random bytes, as 2 * `nbytes` hex digits."""
        ...

    def uuid(self) -> str:
        """A fresh id, as 32 hex digits."""
        ...

    def sleep_blocking(self, seconds: float) -> None:
        """Blocks the calling thread until `seconds` have passed: the wait of code that runs off any event loop."""
        ...

    def wait_on(self, condition: threading.Condition, predicate: Callable[[], bool], seconds: float | None) -> bool:
        """A wait on a condition variable, timed on this clock: blocks the calling thread, which holds `condition`, until
        `predicate` holds or `seconds` have passed, None never, and says whether it held, as `threading.Condition.wait_for`
        does. Whatever makes it hold notifies `condition`."""
        ...


class Queue[T]:
    """Items handed from thread to thread, first in first out, waited for on `clock`.

    [LAW:one-source-of-truth] the one queue a wait bounded by a Clock takes from: its wait is its clock's `wait_on`, so a
    VirtualClock ends it as its time is moved, as it ends a sleep, and a queue the clock cannot wake is no wait on it."""

    def __init__(self, clock: Clock) -> None:
        self._clock = clock
        self._items: deque[T] = deque()
        self._put = threading.Condition()

    def put(self, item: T) -> None:
        with self._put:
            self._append(item)

    def offer(self, item: T, *, limit: int) -> bool:
        """Append if fewer than `limit` items are queued, without waiting for space."""
        with self._put:
            if len(self._items) >= limit:
                return False
            self._append(item)
            return True

    def _append(self, item: T) -> None:
        self._items.append(item)
        self._put.notify()

    def get(self, seconds: float | None = None) -> T:
        """The first item, waited for at most `seconds` on the queue's clock, or for as long as it takes where None;
        raises `queue.Empty` once they have passed with nothing to take."""
        with self._put:
            if not self._clock.wait_on(self._put, lambda: bool(self._items), seconds):
                raise queue.Empty
            return self._items.popleft()

    def drained(self) -> list[T]:
        """Every item queued, taken at once, with no wait."""
        with self._put:
            taken = list(self._items)
            self._items.clear()
            return taken


def stamp(clock: Clock) -> Stamp:
    """The wall clock in the milliseconds Claude Code stamps its statuses with."""
    return Stamp(int(clock.wall().timestamp() * 1000))


def dashed(clock: Clock) -> str:
    """A fresh id in the 8-4-4-4-12 form Claude Code requires of a session's."""
    return str(uuid.UUID(hex=clock.uuid()))


class SystemClock:
    """The machine's clocks, a sleep on the loop's timer, and the operating system's randomness."""

    def now(self) -> float:
        return time.monotonic()

    def wall(self) -> datetime:
        return datetime.now(UTC)

    def sleep(self, seconds: float) -> asyncio.Future[None]:
        # Armed as it is asked for, as `asyncio.wait(timeout=)` arms its own: an `asyncio.sleep` is armed only at its first
        # step, a step after the deadline it was measured from.
        loop = asyncio.get_running_loop()
        woken = loop.create_future()
        armed = loop.call_later(seconds, _wake, woken)
        woken.add_done_callback(lambda _: armed.cancel())
        return woken

    def call_at(self, when: float, callback: Callable[[], object]) -> Scheduled:
        # The loop's time is `time.monotonic`, the timeline `now` reads.
        return asyncio.get_running_loop().call_at(when, callback)

    def timeout(self, seconds: float | None) -> Timeout:
        return _SystemTimeout(asyncio.timeout(seconds))

    def token(self, nbytes: int) -> str:
        return secrets.token_hex(nbytes)

    def uuid(self) -> str:
        return uuid.uuid4().hex

    def sleep_blocking(self, seconds: float) -> None:
        time.sleep(seconds)

    def wait_on(self, condition: threading.Condition, predicate: Callable[[], bool], seconds: float | None) -> bool:
        return condition.wait_for(predicate, seconds)


class _SystemTimeout:
    """`asyncio.Timeout`, held to the Clock's `Timeout`: a block entered once its deadline has come does not run."""

    def __init__(self, timeout: asyncio.Timeout) -> None:
        self._timeout = timeout
        self._refused = False

    async def __aenter__(self) -> _SystemTimeout:
        when = self._timeout.when()
        if when is not None and when <= asyncio.get_running_loop().time():
            self._refused = True
            raise TimeoutError
        await self._timeout.__aenter__()
        return self

    async def __aexit__(
        self, kind: type[BaseException] | None, error: BaseException | None, trace: TracebackType | None
    ) -> bool | None:
        return await self._timeout.__aexit__(kind, error, trace)

    def reschedule(self, when: float | None) -> None:
        self._timeout.reschedule(when)

    def expired(self) -> bool:
        return self._refused or self._timeout.expired()


SYSTEM = SystemClock()


async def wait_all(clock: Clock, futures: Collection[asyncio.Future[Any]], seconds: float) -> None:
    """`asyncio.wait(futures, timeout=seconds)` on `clock`: until every one of `futures` is done or `seconds` have passed,
    cancelling none of them, so what is still running when the time is up runs on for whoever reads it next."""
    await _waited(clock, futures, seconds, "ALL_COMPLETED")


async def wait_first(clock: Clock, futures: Collection[asyncio.Future[Any]], seconds: float) -> None:
    """As `wait_all`, until the first of `futures` is done or `seconds` have passed."""
    await _waited(clock, futures, seconds, "FIRST_COMPLETED")


async def _waited(
    clock: Clock,
    futures: Collection[asyncio.Future[Any]],
    seconds: float,
    until: Literal["ALL_COMPLETED", "FIRST_COMPLETED"],
) -> None:
    # [LAW:one-source-of-truth] the two waits differ only in when `asyncio.wait` returns; how either ends is said here.
    from hands.tasks import cancel_and_wait

    # The sleep is asked first: a clock that raises as it is asked leaves nothing of the wait begun.
    timer = asyncio.ensure_future(clock.sleep(seconds))
    every = asyncio.ensure_future(asyncio.wait(futures, return_when=until))
    try:
        await asyncio.wait((every, timer), return_when=asyncio.FIRST_COMPLETED)
    except GeneratorExit:
        # A coroutine being closed cannot await: both are cancelled, and end without it.
        every.cancel()
        timer.cancel()
        raise
    except BaseException:
        await cancel_and_wait(every, timer)
        raise
    # Both over before this returns, so nothing of the wait outlives it.
    await cancel_and_wait(every, timer)
    # [LAW:no-silent-failure] a sleep that raised is its clock failing, never the time running out, and a wait that raised
    # (on no futures at all, as `asyncio.wait` does) is that mistake, never the wait over. A future that ended in failure is
    # done, as `asyncio.wait` counts it: what it raised is its reader's.
    for side in (every, timer):
        if not side.cancelled():
            side.result()


def _wake(woken: asyncio.Future[None]) -> None:
    # A sleep cancelled in the step its timer fires in is over already; its timer is not cancelled until the next.
    if not woken.cancelled():
        woken.set_result(None)
