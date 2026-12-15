"""`Clock` on a time a test moves, and ids and randomness from a seed, the same on every run."""

import asyncio
import random
import threading
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from hands.clock import Scheduled, Timeout
from hands.threads import tell


@dataclass(frozen=True, eq=False)
class _Blocked:
    """A thread's wait on this clock: on `condition`, which a move of the time notifies, until `until`, None never."""

    condition: threading.Condition
    until: float | None


class VirtualClock:
    """Time that passes only when a test moves it, on a wall clock that starts at `epoch` and moves with it: `sleep`,
    `call_at` and a thread's `wait_for` come due as `advance` reaches them, and ids and randomness come from `seed`."""

    def __init__(self, epoch: datetime = datetime(2026, 1, 1, tzinfo=UTC), seed: int = 0) -> None:
        self._at = 0.0
        self._epoch = epoch
        self._random = random.Random(seed)
        self._sleeps: list[tuple[float, asyncio.Future[None]]] = []
        self._watched: list[tuple[Callable[[], bool], asyncio.Future[None]]] = []
        self._calls: list[_Call] = []
        self._begun: list[float] = []
        self._blocked: list[_Blocked] = []
        # [LAW:no-ambient-temporal-coupling] where a move of the time, a thread's wait beginning or ending, and a watch of
        # what waits meet, from whichever thread each comes: a wait is never begun past a move it did not see.
        self._lock = threading.RLock()

    @property
    def at(self) -> float:
        """Where the time stands. [LAW:single-enforcer] moved by `advance`, `advance_to` and `sleep_blocking` alone, so
        every move wakes what waits on it."""
        return self._at

    def now(self) -> float:
        return self.at

    def wall(self) -> datetime:
        return self._epoch + timedelta(seconds=self.at)

    def sleep(self, seconds: float) -> asyncio.Future[None]:
        woken = asyncio.get_running_loop().create_future()
        self._sleeps.append((self.at + seconds, woken))
        self._begun.append(seconds)
        # A sleep ends by waking or by its waiter's cancel, and a watch for fewer sleeps waiting reads the ending.
        woken.add_done_callback(lambda _: self._seen())
        self._seen()
        # A sleep already due wakes at once, as `asyncio.sleep(0)` does.
        self._wake()
        return woken

    def call_at(self, when: float, callback: Callable[[], object]) -> Scheduled:
        call = _Call(when, callback)
        self._calls.append(call)
        self._seen()
        self._wake()
        return call

    def timeout(self, seconds: float | None) -> Timeout:
        return _VirtualTimeout(self, None if seconds is None else self.at + seconds)

    def token(self, nbytes: int) -> str:
        return self._random.randbytes(nbytes).hex()

    def uuid(self) -> str:
        return uuid.UUID(int=self._random.getrandbits(128), version=4).hex

    def sleep_blocking(self, seconds: float) -> None:
        # Off any loop, nothing waits on this clock's sleeps to be woken: the time moves, and no real second passes. A
        # sleep or call a loop waits on would come due unwoken, so a clock shared that way is refused, not run; a thread's
        # wait is woken by the move, from whichever thread makes it.
        if self._asleep or any(call.live for call in self._calls):
            raise RuntimeError(
                "sleep_blocking moves a clock a loop is waiting on; that loop's test moves it with advance"
            )
        self._move(self.at + seconds)

    def wait_for(self, condition: threading.Condition, predicate: Callable[[], bool], seconds: float | None) -> bool:
        """[LAW:one-source-of-truth] a thread's wait means what a sleep means here: it ends as `predicate` comes to hold,
        or as a move of the time reaches `seconds` after it began, never by a real second and never at once. While it
        waits it is one of `waking`, so a test moves the time only once the wait is under way."""
        blocked = _Blocked(condition, None if seconds is None else self.at + seconds)
        if predicate() or self._due(blocked):
            return predicate()
        with self._lock:
            self._blocked.append(blocked)
            self._begun.extend(() if seconds is None else (seconds,))
        self._told()
        try:
            # The caller holds `condition` from the look above until this waits, so neither a put nor a move between
            # them is missed: a move reads the waits after it sets the time, and notifies each.
            condition.wait_for(lambda: predicate() or self._due(blocked))
        finally:
            with self._lock:
                self._blocked.remove(blocked)
            self._told()
        return predicate()

    def advance(self, seconds: float) -> None:
        self.advance_to(self.at + seconds)

    def advance_to(self, when: float) -> None:
        """The clock at `when` exactly, waking what comes due by then."""
        self._move(when)
        self._wake()

    def _move(self, when: float) -> None:
        with self._lock:
            # Monotonic, as the time it stands in for: a rewind would stamp what follows before what came first, and a
            # NaN would leave every sleep and call never due.
            if not when >= self._at:
                raise ValueError(f"a clock moves only forward; {when} is not on or after {self._at}")
            self._at = when
            blocked = tuple(self._blocked)
        # Notified with the lock let go of, as a waiter holds its condition as it takes the lock.
        for each in blocked:
            with each.condition:
                each.condition.notify_all()

    def _due(self, blocked: _Blocked) -> bool:
        return blocked.until is not None and self._at >= blocked.until

    async def sleeping(self, until: float, count: int = 1) -> None:
        """Once `count` sleeps that wake at `until` are waiting on this clock, however long the unit takes to come to them:
        a test moves the clock only once the deadline it spends is being waited out [LAW:no-ambient-temporal-coupling],
        and a unit that never comes to it is ended by the suite's timeout."""
        await self._watch(lambda: self.waking.count(until) >= count)

    async def down_to(self, until: float, count: int, of: int) -> None:
        """Once `of` sleeps that wake at `until` have been waiting on this clock together and only `count` of them still
        are: the others ended first, as a git that fails ends its own wait. The `of` is awaited before the `count`, so a
        count the sleeps have not yet come to is not read as the others having ended [LAW:no-ambient-temporal-coupling]."""
        await self.sleeping(until, of)
        await self._watch(lambda: self.waking.count(until) == count)

    async def scheduled(self, until: float, count: int = 1) -> None:
        """Once `count` calls that come due at `until`, as a timeout's deadline does, are scheduled on this clock: as
        `sleeping`, for what `call_at` waits out."""
        await self._watch(lambda: [call.when for call in self._calls if call.live].count(until) >= count)

    async def _watch(self, ready: Callable[[], bool]) -> None:
        seen = asyncio.get_running_loop().create_future()
        with self._lock:
            self._watched.append((ready, seen))
        self._seen()
        await seen

    @property
    def begun(self) -> tuple[float, ...]:
        """How long each sleep ever begun on this clock was to last, done or not, a thread's bounded wait among them: what
        a test reads to say one never began."""
        with self._lock:
            return tuple(self._begun)

    @property
    def waking(self) -> tuple[float, ...]:
        """When each sleep still waiting wakes, on this clock: a loop's, then a thread's."""
        with self._lock:
            return self._asleep + tuple(each.until for each in self._blocked if each.until is not None)

    @property
    def _asleep(self) -> tuple[float, ...]:
        """When each sleep a loop still waits on wakes."""
        return tuple(until for until, woken in self._sleeps if not woken.done())

    def _wake(self) -> None:
        for until, woken in self._sleeps:
            if until <= self.at and not woken.done():
                woken.set_result(None)
        self._sleeps = [(until, woken) for until, woken in self._sleeps if not woken.done()]
        if not any(call.when <= self.at for call in self._calls):
            return
        # Read before a due call is taken off, so a clock moved off the loop raises with every call still scheduled.
        loop = asyncio.get_running_loop()
        due = [call for call in self._calls if call.when <= self.at]
        self._calls = [call for call in self._calls if call.when > self.at]
        for call in sorted(due, key=lambda call: call.when):
            call.fire(loop)

    def _seen(self) -> None:
        with self._lock:
            for ready, seen in self._watched:
                if not seen.done() and ready():
                    seen.set_result(None)
            self._watched = [watch for watch in self._watched if not watch[1].done()]

    def _told(self) -> None:
        """Each watch looks again, on its own loop, at what waits: a thread's wait begins and ends off the loop that
        watches it."""
        with self._lock:
            loops = {seen.get_loop() for _, seen in self._watched}
        for loop in loops:
            # A watch whose loop has closed ended with its test, and nothing is left to tell.
            _ = tell(loop, self._seen)


class _Call:
    def __init__(self, when: float, callback: Callable[[], object]) -> None:
        self.when = when
        self._callback: Callable[[], object] | None = callback

    def cancel(self) -> None:
        self._callback = None

    @property
    def live(self) -> bool:
        return self._callback is not None

    def fire(self, loop: asyncio.AbstractEventLoop) -> None:
        # Run on the loop's next step, as the loop's own timers are, never inside the `advance` that brought it due; a
        # call cancelled before that step never runs, as a loop timer's handle cancelled after it came due does not.
        loop.call_soon(self._run)

    def _run(self) -> None:
        if self._callback is not None:
            self._callback()


class _VirtualTimeout:
    """The Clock's `Timeout` on a `VirtualClock`: the task is cancelled when its deadline comes due, and that one
    cancellation leaves the block as `TimeoutError`, however the block itself ended; a block entered once its deadline
    has come does not run."""

    def __init__(self, clock: VirtualClock, when: float | None) -> None:
        self._clock = clock
        self._when = when
        self._task: asyncio.Task[object] | None = None
        self._cancelling = 0
        self._due: Scheduled | None = None
        self._expired = False
        self._exited = False

    async def __aenter__(self) -> "_VirtualTimeout":
        if self._when is not None and self._when <= self._clock.at:
            self._expired = True
            raise TimeoutError
        self._task = asyncio.current_task()
        assert self._task is not None, "a timeout guards a block inside a task"
        self._cancelling = self._task.cancelling()
        self.reschedule(self._when)
        return self

    async def __aexit__(self, kind: type[BaseException] | None, error: BaseException | None, trace: object) -> None:
        self._release()
        self._exited = True
        # As `asyncio.Timeout` does: the cancel it sent is taken back whenever it expired, and is the block's own
        # TimeoutError only when no other cancellation, older than the block or sent within it, is still pending.
        if (
            self._expired
            and self._task is not None
            and self._task.uncancel() <= self._cancelling
            and kind is asyncio.CancelledError
        ):
            raise TimeoutError from error

    def reschedule(self, when: float | None) -> None:
        # As `asyncio.Timeout` refuses: a deadline moves only while the block it guards runs, before it came due.
        if self._task is None or self._exited:
            raise RuntimeError("a timeout is rescheduled only inside the block it guards")
        if self._expired:
            raise RuntimeError("a timeout that came due cannot be rescheduled")
        self._release()
        self._when = when
        self._due = None if when is None else self._clock.call_at(when, self._expire)

    def expired(self) -> bool:
        return self._expired

    def _release(self) -> None:
        if self._due is not None:
            self._due.cancel()
        self._due = None

    def _expire(self) -> None:
        assert self._task is not None, "a timeout comes due only inside the block it guards"
        self._expired = True
        self._task.cancel()
