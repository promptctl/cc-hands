"""The contract every Processes keeps of a process's exit and a signal to a group, run against the fake
(test_processes_contract.py) and the kernel (test_processes_contract_kernel.py): a watch on a process is done once it
exits, at once for one gone, and watches no more once cancelled; a signal to a group reaches each of its processes, and
says it reached none where no process of the group is left to take it, one exited and not yet reaped among them."""

import asyncio
import signal
from typing import Protocol

from hands.sessions.processes import Pid, Processes


class World(Protocol):
    """A Processes, and the processes a test starts and ends under it, each the leader of a group of its own."""

    @property
    def processes(self) -> Processes: ...

    async def running(self) -> Pid:
        """A process that runs until it is signalled."""
        ...

    async def group(self) -> tuple[Pid, Pid]:
        """A process that runs until it is signalled, and another it started in its group, which does too."""
        ...

    async def ended(self, pid: Pid) -> None:
        """The process `pid` exits, and is reaped."""
        ...

    async def exited_unreaped(self) -> Pid:
        """A process that has exited and is not yet reaped, the one process of its group."""
        ...


class ProcessesContract:
    """Subclassed with a `world` fixture of the World under test."""

    async def test_a_watch_on_a_process_is_done_once_it_exits_and_at_once_for_one_gone(self, world: World) -> None:
        pid = await world.running()
        watch = world.processes.exited(pid)
        # A turn of the loop, which reads whatever the watch waits on.
        await asyncio.sleep(0)
        assert not watch.done()
        await world.ended(pid)
        await watch
        assert world.processes.exited(pid).done()

    async def test_a_watch_cancelled_watches_no_more_and_the_process_runs_on(self, world: World) -> None:
        pid = await world.running()
        watch = world.processes.exited(pid)
        _ = watch.cancel()
        await asyncio.sleep(0)
        assert (watch.cancelled(), pid in world.processes.table()) == (True, True)

    async def test_a_signal_to_a_group_reaches_its_every_process(self, world: World) -> None:
        leader, member = await world.group()
        watches = (world.processes.exited(leader), world.processes.exited(member))
        assert world.processes.signal_group(leader, signal.SIGKILL)
        _ = await asyncio.gather(*watches)

    async def test_a_signal_to_a_group_no_process_is_in_says_it_reached_none(self, world: World) -> None:
        leader = await world.running()
        await world.ended(leader)
        assert not world.processes.signal_group(leader, signal.SIGKILL)

    async def test_a_signal_to_a_group_whose_one_process_has_exited_and_is_not_yet_reaped_says_it_reached_none(
        self, world: World
    ) -> None:
        # The stop of the brain's pane sends its group a kill once its grace is out, and reads this as the pane gone.
        assert not world.processes.signal_group(await world.exited_unreaped(), signal.SIGKILL)
