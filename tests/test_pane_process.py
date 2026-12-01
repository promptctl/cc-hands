"""What the brain's pane's process (hands.brain.pane) and hands write to each other in the brain's workspace, and read
back: the command hands writes it (process.ready_workspace), the claim, who hung the pane up, and how fritter ended. The
process itself, on tmux and the machine's processes, is test_brain.py's."""

import json
import os
import signal
import stat
from pathlib import Path

import pytest

from hands.brain import pane, process
from hands.sessions.waitstatus import Exited, Signalled, ended

SECRET = "sk-ant-oat01-secret"


@pytest.mark.parametrize(
    "status",
    [
        pane.Unstarted(),
        pane.Ran(Exited(0), None),
        pane.Ran(Exited(129), pane.By.STOPPED),
        pane.Ran(Signalled(signal.SIGKILL), pane.By.HUNGUP),
    ],
)
def test_a_status_the_pane_writes_is_read_back_as_written(status: pane.Status) -> None:
    assert pane.status_read(pane.status_line(status)) == status


def test_a_status_says_how_fritter_ended_and_who_hung_the_pane_up_on_one_line_or_that_it_never_started() -> None:
    assert (
        pane.status_line(pane.Ran(Exited(3), None)),
        pane.status_line(pane.Ran(Signalled(signal.SIGKILL), pane.By.STOPPED)),
        pane.status_line(pane.Unstarted()),
    ) == ("exited 3\n", "signalled 9 stopped\n", "unstarted\n")


def test_fritter_is_said_to_have_exited_with_its_code_or_been_ended_by_its_signal_from_its_wait_status() -> None:
    # A wait status as the kernel gives one, as the pane reads it of fritter: an exit's code in its second byte, a
    # signal's number in its first.
    assert [ended(os.waitstatus_to_exitcode(status)) for status in (3 << 8, 0, signal.SIGKILL)] == [
        Exited(3),
        Exited(0),
        Signalled(signal.SIGKILL),
    ]


@pytest.mark.parametrize("written", ["unstarted stopped\n", "signalled 0\n", "signalled 99 hungup\n", "exited 256\n"])
def test_a_status_no_pane_writes_is_none(written: str) -> None:
    assert pane.status_read(written) is None


@pytest.mark.parametrize(
    ("written", "ended"),
    [
        ("exited 0\n", Exited(0)),
        ("signalled 15\n", Signalled(signal.SIGTERM)),
        ("exited 0", None),
        ("exited 0 stopped\n", None),
        ("killed 9\n", None),
        ("exited\n", None),
        ("exited 1000\n", None),
        # A signal this platform has none of.
        ("signalled 99\n", None),
        ("signalled 0\n", None),
    ],
)
def test_an_ending_is_read_as_fritter_writes_one_and_any_other_is_none(
    written: str, ended: Exited | Signalled | None
) -> None:
    assert pane.ended_read(written) == ended


def test_the_pane_is_hung_up_by_hands_once_hands_has_said_so_and_by_anything_else_before(tmp_path: Path) -> None:
    before = pane.hung_up_by(tmp_path)
    (tmp_path / pane.STOPPING).touch()
    assert (before, pane.hung_up_by(tmp_path)) == (pane.By.HUNGUP, pane.By.STOPPED)


@pytest.mark.parametrize(
    ("written", "pid"),
    [(pane.pid_line(4242), 4242), ("4242", None), ("-1\n", None), ("12345678901\n", None), ("\n", None)],
)
def test_a_pid_is_read_as_the_pane_writes_one_and_any_other_is_none(written: str, pid: int | None) -> None:
    assert pane.pid_read(written) == pid


def test_the_claim_on_the_workspace_is_taken_once_by_whichever_takes_it_first_and_names_it(tmp_path: Path) -> None:
    assert (
        pane.claim(tmp_path, pane.Taker.HANDS),
        pane.claim(tmp_path, pane.Taker.PANE),
        os.readlink(tmp_path / pane.Told.CLAIMED),
    ) == (True, False, pane.Taker.HANDS)


def test_the_command_hands_writes_is_the_one_the_pane_reads_readable_by_hands_alone(tmp_path: Path) -> None:
    command = pane.PaneCommand(["/usr/local/bin/fritter", "--ended", "x y"], {"CLAUDE_CODE_OAUTH_TOKEN": SECRET})
    process.ready_workspace(tmp_path, command)
    assert (pane.PaneCommand.read(tmp_path), stat.S_IMODE((tmp_path / pane.COMMAND).stat().st_mode)) == (
        command,
        0o600,
    )


@pytest.mark.parametrize(
    "written",
    [
        {"argv": "fritter", "environment": {}},
        {"argv": [], "environment": {}},
        {"argv": ["fritter", 3], "environment": {}},
        {"argv": ["fritter"], "environment": {"CLAUDE_CODE_OAUTH_TOKEN": SECRET, "DEPTH": 3}},
        {"argv": ["fritter"]},
        ["fritter"],
    ],
)
def test_a_command_hands_never_writes_fails_the_pane_without_saying_what_was_written(
    tmp_path: Path, written: object
) -> None:
    _ = (tmp_path / pane.COMMAND).write_text(json.dumps(written))
    with pytest.raises(ValueError, match="holds no command hands writes") as refused:
        _ = pane.PaneCommand.read(tmp_path)
    assert SECRET not in str(refused.value)
