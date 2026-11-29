"""The brain's pane (hands.brain.process.InTmux) on fakes: how it learns its end and makes it, through the processes it is
handed, on a clock the test moves. The real pane, on tmux and the machine's processes, is test_brain.py's."""

import asyncio
import errno
import signal
from pathlib import Path

import pytest

from conftest import settled, taken
from fakechildren import FakeChildren, exited
from fakeprocesses import KILL, FakeProcesses, Running, processes
from fakepseudoterminals import FakePseudoterminals, Shows
from hands.brain.configdir import Unstartable
from hands.brain.process import PANE_ENDED, PANE_LOOK_SECONDS, InTmux, _child_of  # pyright: ignore[reportPrivateUsage]
from hands.sessions.child import NeverStarted
from hands.sessions.pseudoterminal import STOP_SECONDS
from hands.virtualclock import VirtualClock

# The pane's shell, the fritter it runs in its group, and the Claude Code fritter runs on a terminal of its own.
SHELL, FRITTER, CLAUDE = 5000, 5001, 5002

pytestmark = pytest.mark.usefixtures("errors")


def _written(workspace: Path) -> float:
    """The pane's shell's pid written into `workspace`, as the shell writes it first; when it was, in wall-clock seconds."""
    (workspace / "pane").write_text(f"{SHELL}\n")
    return (workspace / "pane").stat().st_mtime


async def _pane(clock: VirtualClock, workspace: Path, table: FakeProcesses, code: int | None) -> InTmux:
    """The brain's pane on `table`, its workspace `workspace`, shown by a client that has exited `code`, or that runs until
    it is stopped with None."""
    client = await FakePseudoterminals({"/bin/sh": Shows(lambda _asked: "", code)}).start(["/bin/sh"], workspace, {})
    assert not isinstance(client, NeverStarted)
    return InTmux(FakeChildren(clock, {"tmux": exited(0)}), table, client, "tmux", workspace / "default", "hands-brain-pane", workspace)


async def test_a_pane_whose_shell_still_runs_ends_with_the_status_the_shell_writes(tmp_path: Path) -> None:
    clock = VirtualClock()
    table = processes(Running(SHELL, start=_written(tmp_path) - 1))
    pane = await _pane(clock, tmp_path, table, 0)
    # hands' client has let go, and the shell has yet to write fritter's status: the end waits for it.
    await clock.sleeping(PANE_LOOK_SECONDS)
    assert not pane.exit.done()
    (tmp_path / "status").write_text("3\n")
    clock.advance_to(PANE_LOOK_SECONDS)
    assert await pane.exit == 3


@pytest.mark.parametrize("table", [processes(Running(SHELL, start=float("inf"))), processes()], ids=["its pid taken by a later process", "its pid no process's"])
async def test_a_pane_whose_shell_has_ended_without_a_status_has_ended_as_its_session_was(tmp_path: Path, table: FakeProcesses) -> None:
    # A process started after the shell wrote its pid is another, which took the number of a shell that ended.
    _written(tmp_path)
    pane = await _pane(VirtualClock(), tmp_path, table, 0)
    await settled()
    assert pane.exit.done() and pane.exit.result() == PANE_ENDED


async def test_a_pane_not_ended_within_its_stop_has_the_group_its_shell_leads_killed_and_ends_then(tmp_path: Path) -> None:
    clock = VirtualClock()
    table = processes(Running(SHELL, start=_written(tmp_path) - 1), Running(FRITTER, parent=SHELL, group=SHELL), Running(CLAUDE, parent=FRITTER))
    pane = await _pane(clock, tmp_path, table, None)
    stopping = asyncio.ensure_future(pane.stop())
    # Its client stopped and its session ended, the pane is waited on for its stop, while the shell runs on.
    await clock.scheduled(STOP_SECONDS)
    assert table.signalled_groups == []
    clock.advance_to(STOP_SECONDS)
    await clock.sleeping(STOP_SECONDS + PANE_LOOK_SECONDS)
    clock.advance_to(STOP_SECONDS + PANE_LOOK_SECONDS)
    assert (await stopping, table.signalled_groups, pane.exit.result()) == ("killed", [(SHELL, signal.SIGKILL)], PANE_ENDED)


async def test_a_pane_whose_kill_is_refused_says_so_and_is_waited_on_until_its_shell_ends_of_its_own(tmp_path: Path, errors: list[str]) -> None:
    clock = VirtualClock()
    table = processes(Running(SHELL, start=_written(tmp_path) - 1, refused={KILL: errno.EPERM}))
    pane = await _pane(clock, tmp_path, table, None)
    stopping = asyncio.ensure_future(pane.stop())
    await clock.scheduled(STOP_SECONDS)
    clock.advance_to(STOP_SECONDS)
    await clock.sleeping(STOP_SECONDS + PANE_LOOK_SECONDS)
    assert (stopping.done(), taken(errors)) == (False, [f"the brain's pane ({SHELL}) had not ended 5s after its session was, and could not be killed: [Errno 1] Operation not permitted"])
    # The shell ends of its own, and the pane with it: no kill of hands' ended it.
    table.end(SHELL)
    clock.advance_to(STOP_SECONDS + PANE_LOOK_SECONDS)
    assert (await stopping, table.signalled_groups, pane.exit.result()) == ("ended", [], PANE_ENDED)


def test_the_brain_is_the_one_process_the_table_says_fritter_started_and_several_are_refused_naming_each() -> None:
    assert _child_of(processes(Running(FRITTER, parent=SHELL)).table(), FRITTER) is None
    assert _child_of(processes(Running(FRITTER, parent=SHELL), Running(CLAUDE, parent=FRITTER)).table(), FRITTER) == CLAUDE
    with pytest.raises(Unstartable, match=f"{FRITTER} started 2 processes, {CLAUDE}, 5003, where the brain is one"):
        _child_of(processes(Running(FRITTER, parent=SHELL), Running(5003, parent=FRITTER), Running(CLAUDE, parent=FRITTER)).table(), FRITTER)
