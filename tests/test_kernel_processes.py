"""KernelProcesses' watch on a process's exit and its signal to a group, on real processes: `outside`."""

import asyncio
import signal
import subprocess

import pytest

from hands.sessions.kernel import KERNEL
from hands.sessions.processes import parse_pid

pytestmark = pytest.mark.outside


async def test_a_watch_on_a_process_is_done_once_it_exits_and_at_once_for_one_that_has() -> None:
    sleeper = await asyncio.create_subprocess_exec("/bin/sleep", "60")
    watch = KERNEL.exited(sleeper.pid)
    await asyncio.sleep(0.1)
    assert not watch.done()
    sleeper.kill()
    async with asyncio.timeout(5):
        await watch
    await sleeper.wait()
    # Gone, its pid no process's: a watch on it is done as it is asked.
    assert KERNEL.exited(sleeper.pid).done()


async def test_a_watch_cancelled_watches_no_more_and_the_process_runs_on() -> None:
    sleeper = await asyncio.create_subprocess_exec("/bin/sleep", "60")
    try:
        watch = KERNEL.exited(sleeper.pid)
        _ = watch.cancel()
        await asyncio.sleep(0.1)
        assert (watch.cancelled(), sleeper.returncode) == (True, None)
    finally:
        sleeper.kill()
        await sleeper.wait()


async def test_a_signal_to_a_group_reaches_its_every_process() -> None:
    # A leader of a group of its own, and the process it started in it.
    leader = await asyncio.create_subprocess_exec(
        "/bin/sh", "-c", "/bin/sleep 60 & echo $!; wait", stdout=subprocess.PIPE, start_new_session=True
    )
    assert leader.stdout is not None
    member = int(await leader.stdout.readline())
    watches = (KERNEL.exited(leader.pid), KERNEL.exited(member))
    assert KERNEL.signal_group(parse_pid(leader.pid), signal.SIGKILL)
    async with asyncio.timeout(5):
        await asyncio.gather(*watches)
    await leader.wait()


async def test_a_signal_to_a_group_no_process_is_in_says_it_reached_none() -> None:
    # Its one process killed and reaped by the test, so no process, not even one exited, is left in it.
    sleeper = await asyncio.create_subprocess_exec("/bin/sleep", "60", start_new_session=True)
    sleeper.kill()
    await sleeper.wait()
    assert not KERNEL.signal_group(parse_pid(sleeper.pid), signal.SIGKILL)
