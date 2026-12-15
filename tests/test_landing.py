"""tests/landing.py: where a signal lands on the main thread's event loop, read in this process from each place a run
steps."""

import asyncio
import inspect
from collections.abc import Coroutine
from typing import cast

from landing import InMainTask, Landing, NoLoop, NoMainTask, OffMainTask, landing, main_task


async def test_a_signal_lands_in_the_main_task_in_the_tests_own_coroutine_alone() -> None:
    loop, main = asyncio.get_running_loop(), cast(asyncio.Task[object], asyncio.current_task())

    async def in_a_side_task() -> Landing:
        return landing(loop, inspect.currentframe())

    side: Coroutine[object, object, Landing] = in_a_side_task()
    stepped = asyncio.create_task(side)
    in_a_callback: asyncio.Future[Landing] = loop.create_future()
    _ = loop.call_soon(lambda: in_a_callback.set_result(landing(loop, inspect.currentframe())))
    assert (
        main_task(inspect.currentframe()) is main,
        landing(loop, inspect.currentframe()),
        await stepped,
        await in_a_callback,
        landing(None, inspect.currentframe()),
        # No frame of run_until_complete's outward of it, as on a loop run forever.
        landing(loop, None),
    ) == (
        True,
        InMainTask(main),
        OffMainTask(loop, main, stepped),
        OffMainTask(loop, main, None),
        NoLoop(),
        NoMainTask(loop, main),
    )
