"""tests/breakoff.py: a signal sent from another thread at a step lands in that step, read in this process at a loop's
select, where pytest-timeout's bound is fired by hand in the spawned suites (tests/test_timeouts_contract_spawned.py), and
an act done at a wait on a condition until a predicate holds, where those suites act as a serial thread's drain
waits, is done inside it."""

import asyncio
import signal
import sys
import threading
import traceback
from collections.abc import Coroutine
from types import FrameType
from typing import NoReturn

import pytest
from breakoff import acting_inside, in_a_condition_wait_for, in_select, signalled_inside


class Landed(Exception):
    """What the test's handler raises where the signal landed."""


def landed(_signum: int, _frame: FrameType | None) -> NoReturn:
    raise Landed


def test_a_signal_sent_at_a_loops_select_lands_in_it_once_the_loop_waits_there() -> None:
    async def waits() -> None:
        # Resolved by nothing: the loop waits in its select until the signal lands.
        never: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        with signalled_inside(in_select, signal.SIGUSR1) as send:
            threading.Thread(target=send, daemon=True).start()
            await never

    waiting: Coroutine[object, object, None] = waits()
    previous = signal.signal(signal.SIGUSR1, landed)
    try:
        with pytest.raises(Landed) as raised:
            asyncio.run(waiting)
    finally:
        _ = signal.signal(signal.SIGUSR1, previous)
    assert any(in_select(frame.f_code) for frame, _ in traceback.walk_tb(raised.value.__traceback__))


def test_an_act_at_a_conditions_wait_for_is_done_while_the_thread_waits_there_and_not_as_it_starts_a_thread() -> None:
    changed, waiting, seen = threading.Condition(), threading.get_ident(), list[bool]()

    def release() -> None:
        # sys documents it, the one view of another thread's frame.
        frame = sys._current_frames()[waiting]
        with changed:
            seen.append(any(in_a_condition_wait_for(each.f_code) for each, _ in traceback.walk_stack(frame)))
            changed.notify_all()

    with acting_inside(in_a_condition_wait_for) as act_inside:
        # Started inside the watch: a thread's start waits on an event, which is not the step.
        threading.Thread(target=act_inside, args=(release,), daemon=True).start()
        with changed:
            # Ended by nothing but the act, so the wait ends only once the act is done.
            _ = changed.wait_for(lambda: seen)
    assert seen == [True]


def test_a_sender_still_waiting_as_its_block_ends_returns_having_sent_nothing() -> None:
    # A step the thread never enters: the sender waits until the block's end releases it, or finds it ended already.
    with signalled_inside(lambda _code: False, signal.SIGUSR1) as send:
        sender = threading.Thread(target=send)
        sender.start()
    sender.join()
