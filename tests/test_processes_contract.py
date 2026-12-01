"""The processes contract (processescontract.py) held to the fake (fakeprocesses.py): in `make check`."""

import pytest
from fakeprocesses import FakeProcesses, Running, processes
from processescontract import ProcessesContract

from hands.sessions.processes import Pid, parse_pid


class Fake:
    """A fake table, each process a test starts given the next pid, and ended by the fake as the kernel would end it.
    The fake keeps nothing of a process that has exited, so one not yet reaped is one gone."""

    def __init__(self) -> None:
        self.fake: FakeProcesses = processes()
        self._next = 5000

    @property
    def processes(self) -> FakeProcesses:
        return self.fake

    def _pid(self) -> Pid:
        self._next += 1
        return parse_pid(self._next)

    async def running(self) -> Pid:
        pid = self._pid()
        self.fake.add(Running(pid))
        return pid

    async def group(self) -> tuple[Pid, Pid]:
        leader, member = self._pid(), self._pid()
        self.fake.add(Running(leader), Running(member, parent=leader, leader=leader))
        return leader, member

    async def ended(self, pid: Pid) -> None:
        self.fake.end(pid)

    async def exited_unreaped(self) -> Pid:
        pid = await self.running()
        self.fake.end(pid)
        return pid


@pytest.fixture
def world() -> Fake:
    return Fake()


class TestFakeProcesses(ProcessesContract):
    pass
