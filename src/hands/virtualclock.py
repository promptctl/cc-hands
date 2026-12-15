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


def _due(until: float | None, at: float) -> bool:
    """[LAW:one-source-of-truth] whether what waits to `until`, None never, has come due with the time at `at`: a sleep, a
    call, a thread's wait and a timeout's deadline alike."""
    return until is not None and at >= until


@dataclass(frozen=True, eq=False)
class _Asleep:
    """A loop's sleep on this clock, until `until`. [LAW:types-are-the-program] equal to itself alone (eq=False), as each
    wait is, so a wait that ends takes out only its own entry, never another's to the same time."""

    until: float
    woken: asyncio.Future[None]

    @property
    def waiting(self) -> bool:
        # Not once its waiter has cancelled it, though the cancel's callback has yet to take it out.
        return not self.woken.done()

    def wake(self) -> None:
        # Settled on its own loop, whichever thread moved the time.
        _ = tell(self.woken.get_loop(), _settled, self.woken)


@dataclass(frozen=True, eq=False)
class _Blocked:
    """A thread's wait on this clock: on `condition`, until `until`, None never."""

    condition: threading.Condition
    until: float | None

    @property
    def waiting(self) -> bool:
        # Taken out as its thread stops waiting.
        return True

    def wake(self) -> None:
        with self.condition:
            self.condition.notify_all()


def _settled(woken: asyncio.Future[None]) -> None:
    # A sleep or watch its waiter cancelled before the hop stays cancelled.
    if not woken.done():
        woken.set_result(None)


class VirtualClock:
    """Time that passes only when a test moves it, on a wall clock that starts at `epoch` and moves with it: `sleep`,
    `call_at` and a thread's `wait_on` come due as `advance` reaches them, and ids and randomness come from `seed`.

    [LAW:no-ambient-temporal-coupling] whichever thread moves the time, each wait it reaches is woken its own way: a loop's
    sleep and call on that loop, a thread's wait through its condition. A blocking sleep moves only a clock nothing else
    waits on, so the test is the one mover of a clock anything waits on."""

    def __init__(self, epoch: datetime = datetime(2026, 1, 1, tzinfo=UTC), seed: int = 0) -> None:
        self._at = 0.0
        self._epoch = epoch
        self._random = random.Random(seed)
        # [LAW:one-source-of-truth] every sleep and thread's wait still waiting, in the order each began: what `waking`
        # tells. Each leaves at the move that reaches it, or as its waiter ends it, whichever comes first.
        self._waits: dict[_Asleep | _Blocked, None] = {}
        self._calls: list[_Call] = []
        self._watched: list[tuple[Callable[[], bool], asyncio.Future[None]]] = []
        self._begun: list[float] = []
        # [LAW:single-enforcer] the one lock on the time and on every record of what waits on it (the waits, the calls,
        # what has begun, and the watches of them), from whichever thread each is read or written: a move and a wait it
        # should end never pass each other. Nothing is woken under it, as a thread's waiter holds its condition as it
        # takes it.
        self._lock = threading.RLock()

    @property
    def at(self) -> float:
        """Where the time stands. [LAW:single-enforcer] moved by `advance`, `advance_to` and `sleep_blocking` alone, each
        then waking what it reached."""
        return self._at

    def now(self) -> float:
        return self.at

    def wall(self) -> datetime:
        return self._epoch + timedelta(seconds=self.at)

    def sleep(self, seconds: float) -> asyncio.Future[None]:
        woken = asyncio.get_running_loop().create_future()
        with self._lock:
            self._begun.append(seconds)
            asleep = _Asleep(self._at + seconds, woken)
            self._waits[asleep] = None
        # Ended by its waiter's cancel or by its waking, either way it leaves `waking`.
        woken.add_done_callback(lambda _: self._left(asleep))
        # One already due wakes at once, on the loop's next step, as `asyncio.sleep(0)` does.
        self._wake()
        return woken

    def call_at(self, when: float, callback: Callable[[], object]) -> Scheduled:
        call = _Call(when, callback, asyncio.get_running_loop())
        with self._lock:
            self._calls.append(call)
        self._wake()
        return call

    def timeout(self, seconds: float | None) -> Timeout:
        return _VirtualTimeout(self, None if seconds is None else self.at + seconds)

    def token(self, nbytes: int) -> str:
        return self._random.randbytes(nbytes).hex()

    def uuid(self) -> str:
        return uuid.UUID(int=self._random.getrandbits(128), version=4).hex

    def sleep_blocking(self, seconds: float) -> None:
        # [LAW:one-source-of-truth] the time moves, and no real second passes: on a clock nothing else waits on, the
        # sleeper is its only mover. One that moved a clock the test moves would end the other waits on it at whatever
        # moment its thread ran, so it is refused, not run, under the look that found nothing waiting.
        with self._lock:
            if self.waking or any(call.live for call in self._calls):
                raise RuntimeError(
                    "sleep_blocking moves a clock something else waits on; its test moves it with advance"
                )
            self._set(self._at + seconds)
        self._wake()

    def wait_on(self, condition: threading.Condition, predicate: Callable[[], bool], seconds: float | None) -> bool:
        """[LAW:one-source-of-truth] a thread's wait means what a sleep means here: begun as it is asked, it ends as
        `predicate` comes to hold, or at the move of the time that reaches `seconds` after it was asked, never by a real
        second and never at once. While it waits it is one of `waking`, so a test moves the time only once the wait is
        under way, and one that need not wait never is."""
        # The caller holds `condition` from here until it waits, and whatever makes `predicate` hold takes it first, so
        # what this reads holds still; a move between reads the waits under the lock this registers under.
        held = predicate()
        with self._lock:
            self._begun.extend(() if seconds is None else (seconds,))
            blocked = _Blocked(condition, None if seconds is None else self._at + seconds)
            if held or _due(blocked.until, self._at):
                return held
            self._waits[blocked] = None
        try:
            self._look()
            condition.wait_for(lambda: predicate() or _due(blocked.until, self._at))
        finally:
            self._left(blocked)
        return predicate()

    def advance(self, seconds: float) -> None:
        self.advance_to(self.at + seconds)

    def advance_to(self, when: float) -> None:
        """The clock at `when` exactly, waking what comes due by then, from whichever thread moves it."""
        self._set(when)
        self._wake()

    def _set(self, when: float) -> None:
        with self._lock:
            # Monotonic, as the time it stands in for: a rewind would stamp what follows before what came first, and a
            # NaN would leave every sleep and call never due.
            if not when >= self._at:
                raise ValueError(f"a clock moves only forward; {when} is not on or after {self._at}")
            self._at = when

    def _wake(self) -> None:
        """Wake each wait and call the time has reached, each its own way, and take it out of what waits."""
        with self._lock:
            waits = [wait for wait in self._waits if _due(wait.until, self._at)]
            for wait in waits:
                del self._waits[wait]
            calls = sorted((call for call in self._calls if _due(call.until, self._at)), key=lambda call: call.until)
            self._calls = [call for call in self._calls if not _due(call.until, self._at)]
        for each in (*waits, *calls):
            each.wake()
        self._look()

    def _left(self, wait: _Asleep | _Blocked) -> None:
        """`wait` is over: out of what waits, where the move that reached it has not already taken it."""
        with self._lock:
            _ = self._waits.pop(wait, None)
        self._look()

    # Each watch is a future, settled once what it watches for holds, and watching from the moment it is asked for.
    # [LAW:types-are-the-program] not a coroutine, whose type carries unknown types for what it yields and is sent.

    def sleeping(self, until: float, count: int = 1) -> asyncio.Future[None]:
        """Once `count` sleeps that wake at `until` are waiting on this clock, however long the unit takes to come to them:
        a test moves the clock only once the deadline it spends is being waited out [LAW:no-ambient-temporal-coupling],
        and a unit that never comes to it is ended by the suite's timeout."""
        return self._watch(lambda: self.waking.count(until) >= count)

    def down_to(self, until: float, count: int, of: int) -> asyncio.Future[None]:
        """Once `of` sleeps that wake at `until` have been waiting on this clock together and only `count` of them still
        are: the others ended first, as a git that fails ends its own wait. The `of` is seen before the `count`, so a
        count the sleeps have not yet come to is not read as the others having ended [LAW:no-ambient-temporal-coupling]."""
        all_of = False

        def ready() -> bool:
            nonlocal all_of
            waiting = self.waking.count(until)
            all_of = all_of or waiting >= of
            return all_of and waiting == count

        return self._watch(ready)

    def scheduled(self, until: float, count: int = 1) -> asyncio.Future[None]:
        """Once `count` calls that come due at `until`, as a timeout's deadline does, are scheduled on this clock: as
        `sleeping`, for what `call_at` waits out."""
        return self._watch(lambda: [call.until for call in self._calls if call.live].count(until) >= count)

    def _watch(self, ready: Callable[[], bool]) -> asyncio.Future[None]:
        seen = asyncio.get_running_loop().create_future()
        with self._lock:
            self._watched.append((ready, seen))
        self._look()
        return seen

    @property
    def begun(self) -> tuple[float, ...]:
        """How long each sleep ever begun on this clock was to last, done or not, a thread's bounded wait among them: what
        a test reads to say one never began."""
        with self._lock:
            return tuple(self._begun)

    @property
    def waking(self) -> tuple[float, ...]:
        """When each sleep still waiting wakes, on this clock, a thread's among them, in the order each began."""
        with self._lock:
            return tuple(wait.until for wait in self._waits if wait.until is not None and wait.waiting)

    def _look(self) -> None:
        """[LAW:no-ambient-temporal-coupling] each watch looks at what waits there and then, at every change to it, on the
        thread that made the change, so no wait that begins and ends between two of a loop's steps goes unseen. One that
        holds is settled on its own loop."""
        with self._lock:
            held = [seen for ready, seen in self._watched if not seen.done() and ready()]
            self._watched = [(ready, seen) for ready, seen in self._watched if not seen.done() and seen not in held]
        for seen in held:
            # A watch whose loop has closed ended with its test, and nothing is left to settle.
            _ = tell(seen.get_loop(), _settled, seen)


class _Call:
    def __init__(self, until: float, callback: Callable[[], object], loop: asyncio.AbstractEventLoop) -> None:
        self.until = until
        self._callback: Callable[[], object] | None = callback
        self._loop = loop

    def cancel(self) -> None:
        self._callback = None

    @property
    def live(self) -> bool:
        return self._callback is not None

    def wake(self) -> None:
        # Run on its loop's next step, as the loop's own timers are, never inside the move that brought it due; a call
        # cancelled before that step never runs, as a loop timer's handle cancelled after it came due does not.
        _ = tell(self._loop, self._run)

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
        if _due(self._when, self._clock.at):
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
