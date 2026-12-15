"""tests/breakoff.py: a signal sent from another thread at a step lands in that step, read in this process at a loop's
select, where pytest-timeout's bound is fired by hand in the spawned suites (tests/test_timeouts_contract_spawned.py)."""

import asyncio
import signal
import threading
import traceback
from collections.abc import Coroutine
from types import FrameType
from typing import NoReturn

import pytest
from breakoff import in_select, signalled_inside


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


def test_a_sender_still_waiting_as_its_block_ends_returns_having_sent_nothing() -> None:
    # A step the thread never enters: the sender waits until the block's end releases it, or finds it ended already.
    with signalled_inside(lambda _code: False, signal.SIGUSR1) as send:
        sender = threading.Thread(target=send)
        sender.start()
    sender.join()
