"""How the brain's start finds the brain fritter started (hands.brain.process._wrote, _brain_of, _child_of), from the pid
the pane's process wrote and a process table the test makes. The pane's own end, on fakes, is test_brain_start.py's;
the real pane's, on tmux and the machine's processes, is test_brain.py's."""

import errno
import re
from pathlib import Path

import pytest
from fakeprocesses import PROC_PID, RefusingTable, Running, processes

from hands.brain import pane
from hands.brain.configdir import Unstartable
from hands.brain.process import Wrote, _brain_of, _child_of, _wrote
from hands.sessions.processes import parse_pid

# The pane's process, the fritter it runs, and the Claude Code fritter runs on a terminal of its own.
PANE, FRITTER, CLAUDE = 5000, 5001, 5002

pytestmark = pytest.mark.usefixtures("errors")


async def test_the_brain_is_the_process_fritter_started_while_fritter_is_the_process_that_wrote_its_pid() -> None:
    fritter = Wrote(parse_pid(FRITTER), 1000.0)
    assert (
        await _brain_of(processes(Running(FRITTER, parent=PANE, start=999.0), Running(CLAUDE, parent=FRITTER)), fritter)
        == CLAUDE
    )
    # A later process that took fritter's pid started none of the brain's.
    assert (
        await _brain_of(
            processes(Running(FRITTER, parent=PANE, start=1060.0), Running(CLAUDE, parent=FRITTER)), fritter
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
                Running(FRITTER, parent=PANE, start=999.0, refused={PROC_PID: errno.EPERM}),
                Running(CLAUDE, parent=FRITTER),
            ),
            fritter,
        )


def test_the_brain_is_the_one_process_the_table_says_fritter_started_and_several_are_refused_naming_each() -> None:
    assert _child_of(processes(Running(FRITTER, parent=PANE)).table(), FRITTER) is None
    assert (
        _child_of(processes(Running(FRITTER, parent=PANE), Running(CLAUDE, parent=FRITTER)).table(), FRITTER) == CLAUDE
    )
    with pytest.raises(Unstartable, match=f"{FRITTER} started 2 processes, {CLAUDE}, 5003, where the brain is one"):
        _child_of(
            processes(
                Running(FRITTER, parent=PANE), Running(5003, parent=FRITTER), Running(CLAUDE, parent=FRITTER)
            ).table(),
            FRITTER,
        )


def test_fritters_pid_is_read_once_the_pane_has_written_it_and_one_that_names_no_process_fails_the_start(
    tmp_path: Path,
) -> None:
    written = tmp_path / pane.FRITTER
    unwritten = _wrote(written)
    _ = written.write_text(pane.pid_line(FRITTER))
    assert (unwritten, _wrote(written)) == (None, Wrote(parse_pid(FRITTER), written.stat().st_mtime))
    for unparsable in ("", "fritter\n", "0\n", "-1\n"):
        _ = written.write_text(unparsable)
        with pytest.raises(Unstartable, match=f"^{re.escape(f'{written} holds no pid: {unparsable!r}')}$"):
            _ = _wrote(written)
