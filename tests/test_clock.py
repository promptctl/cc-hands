"""Waiting on a clock a test moves: what is awaited is never cancelled, and the time is up only when the clock says so."""

import asyncio
import contextlib
import queue
import threading
import uuid
from collections.abc import Callable, Collection, Coroutine
from typing import Any

import pytest
from fixtures.clocks import BrokenClock, Interrupting

from hands.clock import SYSTEM, Clock, Queue, dashed, wait_all, wait_first
from hands.threads import settles_off_loop
from hands.virtualclock import VirtualClock

type Wait = Callable[[Clock, Collection[asyncio.Future[Any]], float], Coroutine[Any, Any, None]]


async def test_a_wait_ends_once_everything_it_waits_on_is_done_however_little_time_has_passed() -> None:
    clock = VirtualClock()
    first, second = asyncio.get_running_loop().create_future(), asyncio.get_running_loop().create_future()
    waiting = asyncio.create_task(wait_all(clock, (first, second), 5.0))
    first.set_result("one")
    await clock.sleeping(5.0)
    assert not waiting.done()
    second.set_result("two")
    await waiting
    # Its timer is over with it.
    assert clock.waking == ()


EITHER_WAIT = pytest.mark.parametrize("wait", [wait_all, wait_first])


@EITHER_WAIT
async def test_a_wait_whose_time_is_up_leaves_what_it_waited_on_running(wait: Wait) -> None:
    clock = VirtualClock()
    reading = asyncio.get_running_loop().create_future()
    waiting = asyncio.create_task(wait(clock, (reading,), 5.0))
    await clock.sleeping(5.0)
    clock.advance(4.9)
    assert clock.waking == (5.0,)
    clock.advance(0.1)
    await waiting
    assert not reading.done()
    reading.set_result("still read, for whoever comes for it")


@EITHER_WAIT
async def test_a_wait_cancelled_is_cancelled_and_leaves_neither_its_timer_nor_what_it_waited_on_ended(
    wait: Wait,
) -> None:
    clock = VirtualClock()
    reading = asyncio.get_running_loop().create_future()
    waiting = asyncio.create_task(wait(clock, (reading,), 5.0))
    await clock.sleeping(5.0)
    waiting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiting
    assert (clock.waking, reading.done()) == ((), False)
    reading.set_result("still read, for whoever comes for it")


async def test_a_wait_for_the_first_ends_once_any_one_is_done_and_leaves_the_rest_running() -> None:
    clock = VirtualClock()
    first, second = asyncio.get_running_loop().create_future(), asyncio.get_running_loop().create_future()
    waiting = asyncio.create_task(wait_first(clock, (first, second), 5.0))
    await clock.sleeping(5.0)
    second.set_result("two")
    await waiting
    assert not first.done()
    assert clock.waking == ()
    first.set_result("one, for whoever comes for it")


@EITHER_WAIT
async def test_a_clock_that_fails_is_a_failure_and_not_the_time_running_out(wait: Wait) -> None:
    with pytest.raises(RuntimeError, match="no timer"):
        await wait(BrokenClock(), (asyncio.get_running_loop().create_future(),), 5.0)


async def test_a_wait_on_nothing_is_a_mistake_and_not_everything_done() -> None:
    with pytest.raises(ValueError, match="Set of Tasks/Futures is empty"):
        await wait_all(VirtualClock(), (), 5.0)


async def test_a_sleep_already_due_wakes_without_the_clock_moving() -> None:
    clock = VirtualClock()
    await asyncio.wait_for(clock.sleep(0.0), timeout=1.0)
    assert clock.waking == ()


async def test_a_system_sleep_cancelled_as_its_timer_fires_is_over_with_nothing_raised() -> None:
    loop = asyncio.get_running_loop()
    raised: list[dict[str, object]] = []
    previous = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, context: raised.append(context))
    try:
        sleep = SYSTEM.sleep(0)
        # Both timers are ready this turn. Cancellation runs first, and the task resumes after both timers have run.
        _ = loop.call_soon(sleep.cancel)
        ready: asyncio.Future[None] = loop.create_future()
        _ = loop.call_later(0, ready.set_result, None)
        await ready
        assert sleep.cancelled()
        assert raised == []
    finally:
        loop.set_exception_handler(previous)


@pytest.mark.parametrize("make", [lambda: SYSTEM, VirtualClock], ids=["system", "virtual"])
async def test_a_block_entered_once_its_deadline_has_come_never_runs_and_is_timed_out(
    make: Callable[[], Clock],
) -> None:
    ran: list[str] = []
    bound = make().timeout(0.0)
    with pytest.raises(TimeoutError):
        async with bound:
            ran.append("ran")
    assert (ran, bound.expired()) == ([], True)


async def test_a_virtual_timeout_left_before_its_due_cancel_runs_leaves_no_cancel_behind() -> None:
    clock = VirtualClock()
    async with clock.timeout(1.0):
        # Due here, its cancel runs on the loop's next step, after the block has ended.
        clock.advance(1.0)
    await asyncio.sleep(0)
    assert asyncio.current_task().cancelling() == 0


async def test_a_virtual_timeout_that_expired_takes_its_cancel_back_however_the_block_ended() -> None:
    clock = VirtualClock()
    async with clock.timeout(1.0):
        clock.advance(1.0)
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.sleep(0)
    assert asyncio.current_task().cancelling() == 0


async def test_a_virtual_timeout_inside_a_task_already_cancelling_expires_as_asyncio_s_own_does() -> None:
    # `asyncio.Timeout` counts the task's cancellations from where they stood as the block began: its own taken back, the
    # count is back there, and the block leaves as its TimeoutError with the older cancel still pending.
    clock = VirtualClock()
    task = asyncio.current_task()
    assert task is not None
    task.cancel()

    async def expire() -> None:
        async with clock.timeout(1.0):
            clock.advance(1.0)
            await asyncio.sleep(0)

    with pytest.raises(TimeoutError):
        await expire()
    assert task.uncancel() == 0


async def test_a_virtual_timeout_that_came_due_refuses_a_new_deadline_as_asyncio_s_own_does() -> None:
    clock = VirtualClock()

    async def reschedule_once_due() -> None:
        async with clock.timeout(1.0) as limit:
            clock.advance(1.0)
            try:
                await asyncio.sleep(0)
            except asyncio.CancelledError:
                limit.reschedule(5.0)

    with pytest.raises(RuntimeError, match="came due"):
        await reschedule_once_due()


def test_a_blocking_sleep_on_a_virtual_clock_moves_its_time() -> None:
    clock = VirtualClock()
    clock.sleep_blocking(30.0)
    assert clock.now() == 30.0


def test_a_queue_on_a_virtual_clock_gives_what_is_queued_and_a_wait_of_no_seconds_finds_it_empty_moving_no_time() -> (
    None
):
    clock = VirtualClock()
    waiting: Queue[str] = Queue(clock)
    waiting.put("queued")
    assert waiting.get(5.0) == "queued"
    with pytest.raises(queue.Empty):
        waiting.get(0)
    # Each wait begun as it was asked, as a sleep is, whether or not it had to wait.
    assert (clock.now(), clock.waking, clock.begun) == (0.0, (), (5.0, 0))


def test_a_queue_drained_gives_every_item_queued_in_order_and_leaves_it_empty_moving_no_time() -> None:
    clock = VirtualClock()
    waiting: Queue[str] = Queue(clock)
    waiting.put("first")
    waiting.put("second")
    assert (waiting.drained(), waiting.drained()) == (["first", "second"], [])
    assert (clock.now(), clock.begun) == (0.0, ())


async def test_a_blocking_wait_on_a_virtual_clock_nobody_moves_ends_only_as_what_it_waits_on_arrives() -> None:
    clock = VirtualClock()
    waiting: Queue[str] = Queue(clock)
    getting = settles_off_loop(lambda: waiting.get(5.0), "the blocking wait")
    await clock.sleeping(5.0)
    assert not getting.done()
    waiting.put("arrived")
    assert await getting == "arrived"
    assert (clock.now(), clock.waking, clock.begun) == (0.0, (), (5.0,))


async def test_a_blocking_wait_on_a_virtual_clock_runs_out_at_the_move_that_reaches_its_bound_and_not_one_short_of_it() -> (
    None
):
    clock = VirtualClock()
    waiting: Queue[str] = Queue(clock)
    short = settles_off_loop(lambda: waiting.get(5.0), "the blocking wait")
    await clock.sleeping(5.0)
    clock.advance(4.0)
    # A move takes each wait it reaches out of `waking` as it moves, so this reads what the move decided.
    assert clock.waking == (5.0,)
    waiting.put("arrived")
    assert await short == "arrived"
    bounded = settles_off_loop(lambda: waiting.get(5.0), "the blocking wait")
    await clock.sleeping(9.0)
    clock.advance(5.0)
    assert clock.waking == ()
    with pytest.raises(queue.Empty):
        await bounded


async def test_a_blocking_wait_and_a_sleep_of_the_same_length_on_a_virtual_clock_come_due_at_the_same_move() -> None:
    clock = VirtualClock()
    blocking = settles_off_loop(lambda: Queue[str](clock).get(5.0), "the blocking wait")
    asleep = clock.sleep(5.0)
    await clock.sleeping(5.0, count=2)
    clock.advance(5.0)
    await asleep
    with pytest.raises(queue.Empty):
        await blocking


async def test_a_blocking_sleep_while_a_thread_waits_on_the_clock_is_refused_and_moves_nothing() -> None:
    clock = VirtualClock()
    waiting: Queue[str] = Queue(clock)
    getting = settles_off_loop(lambda: waiting.get(5.0), "the blocking wait")
    await clock.sleeping(5.0)
    with pytest.raises(RuntimeError, match="something else waits on"):
        clock.sleep_blocking(5.0)
    assert clock.now() == 0.0
    waiting.put("arrived")
    assert await getting == "arrived"


async def test_a_watch_sees_a_sleep_that_begins_and_is_woken_before_the_loop_runs_again() -> None:
    clock = VirtualClock()
    watching = clock.sleeping(3.0)
    asleep = clock.sleep(3.0)
    clock.advance(3.0)
    await watching
    await asleep


async def test_a_watch_sees_a_threads_wait_that_begins_and_ends_before_the_loop_runs_again() -> None:
    clock = VirtualClock()
    ended = clock.down_to(5.0, count=0, of=1)
    condition = threading.Condition()
    arrived = False
    looks = 0
    waiting = threading.Event()

    def holds() -> bool:
        nonlocal looks
        looks += 1
        # The second look is the wait's own, once it is one of `waking`.
        if looks == 2:
            waiting.set()
        return arrived

    def wait() -> None:
        with condition:
            _ = clock.wait_on(condition, holds, 5.0)

    thread = threading.Thread(target=wait)
    thread.start()
    # The loop takes no step from here until the wait has begun and ended.
    waiting.wait()
    with condition:
        arrived = True
        condition.notify_all()
    thread.join()
    assert (clock.begun, clock.waking) == ((5.0,), ())
    await ended


async def test_a_sleep_its_waiter_cancelled_is_no_longer_waking() -> None:
    clock = VirtualClock()
    asleep = clock.sleep(3.0)
    asleep.cancel()
    assert clock.waking == ()


async def test_a_virtual_clock_moved_from_another_thread_wakes_each_sleep_and_call_it_reaches_on_their_own_loop() -> (
    None
):
    clock = VirtualClock()
    ran: list[int] = []
    asleep = clock.sleep(5.0)
    clock.call_at(5.0, lambda: ran.append(threading.get_ident()))
    await settles_off_loop(lambda: clock.advance(5.0), "a move off the loop")
    await asleep
    # The call ran on the loop's step before the sleep's waiter was resumed, as the loop's own timers run.
    assert (ran, clock.waking) == ([threading.get_ident()], ())


def test_a_queue_on_the_system_clock_waits_for_what_is_queued() -> None:
    waiting: Queue[str] = Queue(SYSTEM)
    waiting.put("queued")
    assert waiting.get(5.0) == "queued"


def test_a_dashed_id_is_the_uuid_its_clock_minted() -> None:
    assert uuid.UUID(dashed(VirtualClock(seed=1))) == uuid.UUID(VirtualClock(seed=1).uuid())


def test_a_blocking_sleep_after_every_wait_on_the_clock_ended_moves_it() -> None:
    clock = VirtualClock()

    async def waited() -> None:
        async with clock.timeout(5):
            pass

    asyncio.run(waited())
    clock.sleep_blocking(1)
    assert clock.now() == 1


def test_a_blocking_sleep_while_a_loop_waits_on_the_clock_is_refused() -> None:
    clock = VirtualClock()

    async def waiting() -> None:
        sleeping = clock.sleep(5)
        with pytest.raises(RuntimeError):
            clock.sleep_blocking(1)
        sleeping.cancel()

    asyncio.run(waiting())


def test_a_virtual_clock_moves_only_forward() -> None:
    clock = VirtualClock()
    clock.advance(2.0)
    with pytest.raises(ValueError, match="only forward"):
        clock.advance(-1.0)
    assert clock.now() == 2.0


async def test_a_deadline_is_waited_on_as_many_times_as_it_is_scheduled_and_never_stands_in_for_a_sleep() -> None:
    clock = VirtualClock()
    sleeping = clock.sleeping(3.0)
    scheduled = clock.scheduled(3.0, count=2)
    clock.call_at(3.0, lambda: None)
    await asyncio.sleep(0)
    assert not scheduled.done()
    assert not sleeping.done()
    clock.call_at(3.0, lambda: None)
    await scheduled
    assert not sleeping.done()
    clock.sleep(3.0)
    await sleeping
    assert clock.begun == (3.0,)


async def test_a_clock_is_down_to_a_count_once_the_sleeps_that_began_together_have_ended_to_it_however_they_ended() -> (
    None
):
    clock = VirtualClock()
    down = clock.down_to(3.0, count=1, of=3)
    # Two waiting is below the three it waits to see begin: it is not yet the others having ended.
    first, second = clock.sleep(3.0), clock.sleep(3.0)
    await _turns(3)
    assert not down.done()
    third = clock.sleep(3.0)
    await _turns(3)
    assert not down.done()
    first.cancel()
    await _turns(3)
    assert not down.done()
    second.set_exception(RuntimeError("ended another way"))
    await down
    assert clock.waking == (3.0,)
    second.exception()
    third.cancel()


async def _turns(count: int) -> None:
    # Enough loop turns for a done callback to run, and the task it releases to run after it.
    for _ in range(count):
        await asyncio.sleep(0)


def test_a_blocking_sleep_on_a_virtual_clock_moves_it_only_forward_and_never_onto_nan() -> None:
    clock = VirtualClock()
    with pytest.raises(ValueError, match="only forward"):
        clock.sleep_blocking(-1.0)
    with pytest.raises(ValueError, match="only forward"):
        clock.advance(float("nan"))
    assert clock.now() == 0.0


# Each kind of wait the Clock has, begun on `clock`.
WAITS: dict[str, Callable[[Clock], object]] = {
    "sleep": lambda clock: clock.sleep(1),
    "call_at": lambda clock: clock.call_at(1, lambda: None),
    "timeout": lambda clock: clock.timeout(1),
    "sleep_blocking": lambda clock: clock.sleep_blocking(1),
    "wait_on": lambda clock: Queue[str](clock).get(1),
}


@pytest.mark.parametrize("first", WAITS)
async def test_an_interrupting_clock_s_first_wait_of_any_kind_is_a_ctrl_c_and_a_wait_after_it_is_the_handed_clock_s(
    first: str,
) -> None:
    virtual = VirtualClock()
    clock = Interrupting(virtual)
    with pytest.raises(KeyboardInterrupt):
        WAITS[first](clock)
    # The wait the Ctrl-C stopped never began, and Ctrl-C was pressed once.
    assert (virtual.begun, virtual.now()) == ((), 0)
    with pytest.raises(queue.Empty):
        Queue[str](clock).get(0)


async def test_a_wait_on_a_clock_whose_sleep_raises_as_it_is_asked_leaves_nothing_of_it_running() -> None:
    reading = asyncio.get_running_loop().create_future()
    with pytest.raises(KeyboardInterrupt):
        await wait_all(Interrupting(VirtualClock()), (reading,), 5.0)
    assert asyncio.all_tasks() == {asyncio.current_task()}


def test_a_timeout_with_no_deadline_on_an_interrupting_clock_is_no_wait() -> None:
    assert Interrupting(VirtualClock()).timeout(None).expired() is False
