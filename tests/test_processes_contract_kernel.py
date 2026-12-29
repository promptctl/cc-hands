"""The processes contract (processescontract.py) held to the platform's kernel adapter, on processes the
test starts: `outside`."""

import asyncio
import os
import subprocess
import sys
from collections.abc import AsyncGenerator
from contextlib import suppress
from pathlib import Path

import pytest
from processescontract import ProcessesContract

from hands.brain import configdir
from hands.daemon.cli import parties_on
from hands.sessions.processes import Pid, Processes, parse_pid

pytestmark = pytest.mark.outside

# A parent that never reaps: it starts a child that leads a group of its own and exits at once, says the child's pid
# once the kernel says it has exited (its NOTE_EXIT, or ESRCH for one exited already), and holds it unreaped until the
# parent is killed.
_UNREAPED = """
import os, select, sys
pid = os.fork()
if pid == 0:
    os.setsid()
    os._exit(0)
if hasattr(os, "waitid"):
    os.waitid(os.P_PID, pid, os.WEXITED | os.WNOWAIT)
else:
    watch = select.kqueue()
    try:
        # Armed apart from the wait, so a refusal raises: one asked to wait as well comes back as an event instead.
        watch.control(
            [select.kevent(pid, select.KQ_FILTER_PROC, select.KQ_EV_ADD | select.KQ_EV_ONESHOT, select.KQ_NOTE_EXIT)], 0
        )
    except ProcessLookupError:
        pass
    else:
        watch.control(None, 1)
print(pid, flush=True)
sys.stdin.read()
"""


def test_only_the_open_descriptor_counts(tmp_path: Path) -> None:
    processes = parties_on(configdir.this_machine()).processes
    this = processes.table()[os.getpid()]
    marker = tmp_path.resolve() / "loaded.lock"
    with marker.open("w"):
        files = processes.open_files(this)
        assert isinstance(files, set)
        assert marker in files
    remaining = processes.open_files(this)
    assert isinstance(remaining, set)
    assert marker not in remaining


class Kernel:
    """The kernel's processes, each one the test starts leading a group of its own, and killed at the test's end."""

    def __init__(self) -> None:
        self._started: dict[int, asyncio.subprocess.Process] = {}
        self._processes = parties_on(configdir.this_machine()).processes

    @property
    def processes(self) -> Processes:
        return self._processes

    async def _start(self, *argv: str) -> asyncio.subprocess.Process:
        started = await asyncio.create_subprocess_exec(
            *argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, start_new_session=True
        )
        self._started[started.pid] = started
        return started

    async def running(self) -> Pid:
        return parse_pid((await self._start("/bin/sleep", "60")).pid)

    async def group(self) -> tuple[Pid, Pid]:
        leader = await self._start("/bin/sh", "-c", "/bin/sleep 60 & echo $!; wait")
        assert leader.stdout is not None
        return parse_pid(leader.pid), parse_pid(int(await leader.stdout.readline()))

    async def ended(self, pid: Pid) -> None:
        started = self._started[pid]
        started.kill()
        _ = await started.wait()

    async def exited_unreaped(self) -> Pid:
        parent = await self._start(sys.executable, "-I", "-c", _UNREAPED)
        assert parent.stdout is not None
        return parse_pid(int(await parent.stdout.readline()))

    async def close(self) -> None:
        for started in self._started.values():
            # One the test ended, or the kernel did at its signal, is only reaped.
            with suppress(ProcessLookupError):
                started.kill()
            _ = await started.wait()


@pytest.fixture
async def world() -> AsyncGenerator[Kernel]:
    kernel = Kernel()
    try:
        yield kernel
    finally:
        await kernel.close()


class TestKernelProcesses(ProcessesContract):
    pass
