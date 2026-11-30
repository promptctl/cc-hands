"""The brain's pane (hands.brain.process.InTmux) on fakes: how it learns its end and makes it, through the processes it is
handed, on a clock the test moves. The real pane, on tmux and the machine's processes, is test_brain.py's."""

import asyncio
import errno
import os
import signal
from pathlib import Path

import pytest
from conftest import settled, taken
from fakechildren import FakeChildren, exited
from fakeprocesses import KILL, LAUNCHD, PROC_PID, FakeProcesses, Group, RefusingTable, Running, processes
from fakepseudoterminals import Exits, FakePseudoterminals, Hangs

from hands.brain.configdir import Unstartable
from hands.brain.process import (
    PANE_LOOK_SECONDS,
    BrainEnding,
    FritterEnded,
    InTmux,
    KilledByHands,
    NeverRan,
    NoStatus,
    Unkilled,
    Wrote,
    _brain_of,
    _child_of,
)
from hands.sessions.child import Exited, NeverStarted
from hands.sessions.processes import START_SLACK_SECONDS, parse_pid
from hands.sessions.pseudoterminal import STOP_SECONDS
from hands.virtualclock import VirtualClock

# The pane's shell, the fritter it runs in its group, and the Claude Code fritter runs on a terminal of its own.
SHELL, FRITTER, CLAUDE = 5000, 5001, 5002

# What the pane's wait says of a look at its shell the kernel refused.
WAITED = f"whether the brain's pane shell ({SHELL}) still runs could not be read, so its status is waited for: [Errno 1] sysctl could not say when pid {SHELL} started: Operation not permitted"

pytestmark = pytest.mark.usefixtures("errors")


def _written(workspace: Path, ago: float = 0.0) -> float:
    """The pane's shell's pid written into `workspace`, as the shell writes it first, `ago` seconds ago: when, in
    wall-clock seconds."""
    (workspace / "pane").write_text(f"{SHELL}\n")
    at = (workspace / "pane").stat().st_mtime - ago
    os.utime(workspace / "pane", (at, at))
    return at


async def _pane(clock: VirtualClock, workspace: Path, table: FakeProcesses, code: int | None) -> InTmux:
    """The brain's pane on `table`, its workspace `workspace`, shown by a client that has exited `code`, or that runs until
    it is stopped with None."""
    client = await FakePseudoterminals({"/bin/sh": Hangs() if code is None else Exits(lambda _asked: code)}).start(
        ["/bin/sh"], workspace, {}
    )
    assert not isinstance(client, NeverStarted)
    return InTmux(
        FakeChildren(clock, {"tmux": exited(0)}),
        table,
        client,
        "tmux",
        workspace / "default",
        "hands-brain-pane",
        workspace,
    )


@pytest.mark.parametrize(
    "since",
    [-1.0, START_SLACK_SECONDS / 2],
    ids=["started before it wrote its pid", "started within the slack of its write"],
)
async def test_a_pane_whose_shell_still_runs_ends_with_the_status_the_shell_writes(
    tmp_path: Path, since: float
) -> None:
    clock = VirtualClock()
    table = processes(Running(SHELL, start=_written(tmp_path) + since))
    pane = await _pane(clock, tmp_path, table, 0)
    # hands' client has let go, and the shell has yet to write fritter's status: the end waits for it.
    await clock.sleeping(PANE_LOOK_SECONDS)
    assert not pane.exit.done()
    (tmp_path / "status").write_text("3\n")
    clock.advance_to(PANE_LOOK_SECONDS)
    # No fritter wrote how a Claude Code ended: the status is its own.
    assert await pane.exit == FritterEnded(Exited(3))


@pytest.mark.parametrize(
    ("shell", "ending"),
    [("taken", NoStatus()), ("gone", NoStatus()), ("unwritten", NeverRan())],
    ids=[
        "its pid taken by a process started after the shell wrote it",
        "its pid no process's",
        "its pid never written",
    ],
)
async def test_a_pane_whose_shell_has_ended_without_a_status_ended_with_no_status_or_never_ran(
    tmp_path: Path, shell: str, ending: BrainEnding
) -> None:
    table = processes()
    if shell != "unwritten":
        # Written a minute ago: a process started half a minute ago started after the shell wrote it, though before the
        # pane first reads it, and is another, which took the number of a shell that ended.
        written_at = _written(tmp_path, ago=60)
        if shell == "taken":
            table.add(Running(SHELL, start=written_at + 30))
    pane = await _pane(VirtualClock(), tmp_path, table, 0)
    await settled()
    assert pane.exit.done()
    assert pane.exit.result() == ending


async def test_a_pane_whose_shell_the_kernel_will_not_look_at_says_so_once_and_waits_for_its_status(
    tmp_path: Path, errors: list[str]
) -> None:
    clock = VirtualClock()
    table = processes(Running(SHELL, start=_written(tmp_path) - 1, refused={PROC_PID: errno.EPERM}))
    pane = await _pane(clock, tmp_path, table, 0)
    # Two looks the kernel refused: neither is an answer, and the refusal is said once.
    await clock.sleeping(PANE_LOOK_SECONDS)
    clock.advance_to(PANE_LOOK_SECONDS)
    await clock.sleeping(2 * PANE_LOOK_SECONDS)
    assert (pane.exit.done(), taken(errors)) == (False, [WAITED])
    (tmp_path / "status").write_text("3\n")
    clock.advance_to(2 * PANE_LOOK_SECONDS)
    assert await pane.exit == FritterEnded(Exited(3))


async def test_a_pane_not_ended_within_its_stop_has_the_group_its_shell_leads_killed_and_ends_then(
    tmp_path: Path,
) -> None:
    clock = VirtualClock()
    table = processes(
        Running(SHELL, start=_written(tmp_path) - 1),
        Running(FRITTER, parent=SHELL, leader=SHELL),
        Running(CLAUDE, parent=FRITTER),
    )
    pane = await _pane(clock, tmp_path, table, None)
    stopping = asyncio.ensure_future(pane.stop())
    # Its client stopped and its session ended, the pane is waited on for its stop, while the shell runs on.
    await clock.scheduled(STOP_SECONDS)
    assert table.signalled == []
    clock.advance_to(STOP_SECONDS)
    await clock.sleeping(STOP_SECONDS + PANE_LOOK_SECONDS)
    clock.advance_to(STOP_SECONDS + PANE_LOOK_SECONDS)
    # The shell and fritter, in its group, are killed; the brain, on a terminal of its own, is fritter's to end.
    assert (await stopping, table.signalled, sorted(table.running), pane.exit.result()) == (
        None,
        [(Group(SHELL), signal.SIGKILL)],
        [LAUNCHD, CLAUDE],
        KilledByHands(),
    )


async def test_a_pane_whose_shell_ended_and_whose_pid_another_process_took_as_its_stop_ran_out_kills_no_group(
    tmp_path: Path,
) -> None:
    clock = VirtualClock()
    written_at = _written(tmp_path)
    table = processes(Running(SHELL, start=written_at - 1))
    pane = await _pane(clock, tmp_path, table, None)
    stopping = asyncio.ensure_future(pane.stop())
    await clock.scheduled(STOP_SECONDS)
    # The pane's last look before its stop runs out finds its shell, which ends after it; a later process takes its pid,
    # and leads a group of its own.
    last = STOP_SECONDS - PANE_LOOK_SECONDS / 2
    clock.advance_to(last)
    await clock.sleeping(last + PANE_LOOK_SECONDS)
    table.add(Running(SHELL, start=written_at + 60))
    clock.advance_to(STOP_SECONDS)
    await settled()
    clock.advance_to(last + PANE_LOOK_SECONDS)
    # Its shell ended of its own, writing no status, and nothing was killed.
    assert (await stopping, table.signalled, pane.exit.result()) == (None, [], NoStatus())


@pytest.mark.parametrize(
    ("refused", "reason", "said"),
    [
        (
            {KILL: errno.EPERM},
            f"its shell's group ({SHELL}) could not be killed: [Errno 1] Operation not permitted",
            [],
        ),
        (
            {PROC_PID: errno.EPERM},
            f"whether its shell ({SHELL}) still runs could not be read, so its group was not killed: [Errno 1] sysctl could not say when pid {SHELL} started: Operation not permitted",
            [WAITED],
        ),
    ],
    ids=["its kill refused", "a look at its shell refused"],
)
async def test_a_pane_that_could_not_be_killed_is_let_go_of_unended_its_stop_saying_why(
    tmp_path: Path, errors: list[str], refused: dict[str, int], reason: str, said: list[str]
) -> None:
    clock = VirtualClock()
    table = processes(Running(SHELL, start=_written(tmp_path) - 1, refused=refused))
    pane = await _pane(clock, tmp_path, table, None)
    stopping = asyncio.ensure_future(pane.stop())
    await clock.scheduled(STOP_SECONDS)
    clock.advance_to(STOP_SECONDS)
    # Its shell runs on, and its exit is that hands let go of it.
    assert (await stopping, table.signalled, pane.exit.result(), taken(errors)) == (None, [], Unkilled(reason), said)


async def test_a_pane_whose_shell_is_gone_while_fritter_runs_in_its_group_has_the_group_killed(tmp_path: Path) -> None:
    # No process took the shell's pid, which names its group for as long as any of the group runs.
    _written(tmp_path)
    table = processes(Running(FRITTER, parent=LAUNCHD, leader=SHELL))
    pane = await _pane(VirtualClock(), tmp_path, table, None)
    try:
        assert (pane._kill(), table.signalled, sorted(table.running)) == (
            "killed",
            [(Group(SHELL), signal.SIGKILL)],
            [LAUNCHD],
        )
    finally:
        # Its client runs on, which the pane's end waits on.
        pane.exit.cancel()


async def test_the_brain_is_the_process_fritter_started_while_fritter_is_the_process_that_wrote_its_pid() -> None:
    fritter = Wrote(parse_pid(FRITTER), 1000.0)
    assert (
        await _brain_of(
            processes(Running(FRITTER, parent=SHELL, start=999.0), Running(CLAUDE, parent=FRITTER)), fritter
        )
        == CLAUDE
    )
    # A later process that took fritter's pid started none of the brain's.
    assert (
        await _brain_of(
            processes(Running(FRITTER, parent=SHELL, start=1060.0), Running(CLAUDE, parent=FRITTER)), fritter
        )
        is None
    )
    # What the kernel refused to say fails the start, at once.
    with pytest.raises(
        Unstartable,
        match=r"the brain fritter started could not be found: the processes could not be read: \[Errno 1\] kern.proc.all could not be read: Operation not permitted",
    ):
        await _brain_of(RefusingTable({}), fritter)
    with pytest.raises(
        Unstartable,
        match=rf"whether fritter \({FRITTER}\) still runs could not be read: \[Errno 1\] sysctl could not say when pid {FRITTER} started: Operation not permitted",
    ):
        await _brain_of(
            processes(
                Running(FRITTER, parent=SHELL, start=999.0, refused={PROC_PID: errno.EPERM}),
                Running(CLAUDE, parent=FRITTER),
            ),
            fritter,
        )


def test_the_brain_is_the_one_process_the_table_says_fritter_started_and_several_are_refused_naming_each() -> None:
    assert _child_of(processes(Running(FRITTER, parent=SHELL)).table(), FRITTER) is None
    assert (
        _child_of(processes(Running(FRITTER, parent=SHELL), Running(CLAUDE, parent=FRITTER)).table(), FRITTER) == CLAUDE
    )
    with pytest.raises(Unstartable, match=f"{FRITTER} started 2 processes, {CLAUDE}, 5003, where the brain is one"):
        _child_of(
            processes(
                Running(FRITTER, parent=SHELL), Running(5003, parent=FRITTER), Running(CLAUDE, parent=FRITTER)
            ).table(),
            FRITTER,
        )
