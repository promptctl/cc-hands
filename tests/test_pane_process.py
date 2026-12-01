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
from hands.brain.configdir import Unstartable

SECRET = "sk-ant-oat01-secret"


@pytest.mark.parametrize(
    "status",
    [
        pane.Status(pane.Ended(pane.How.EXITED, 0), None),
        pane.Status(pane.Ended(pane.How.EXITED, 129), pane.By.STOPPED),
        pane.Status(pane.Ended(pane.How.SIGNALLED, signal.SIGKILL), pane.By.HUNGUP),
    ],
)
def test_a_status_the_pane_writes_is_read_back_as_written(status: pane.Status) -> None:
    assert pane.Status.parsed(status.line()) == status


def test_a_status_says_how_fritter_ended_and_who_hung_the_pane_up_on_one_line() -> None:
    assert (
        pane.Status(pane.Ended(pane.How.EXITED, 3), None).line(),
        pane.Status(pane.Ended(pane.How.SIGNALLED, 9), pane.By.STOPPED).line(),
    ) == ("exited 3\n", "signalled 9 stopped\n")


def test_a_process_is_said_to_have_exited_with_its_code_or_been_ended_by_its_signal_from_its_wait_status() -> None:
    # A wait status as the kernel gives one: an exit's code in its second byte, a signal's number in its first.
    assert (pane.Ended.of(3 << 8), pane.Ended.of(0), pane.Ended.of(signal.SIGKILL)) == (
        pane.Ended(pane.How.EXITED, 3),
        pane.Ended(pane.How.EXITED, 0),
        pane.Ended(pane.How.SIGNALLED, 9),
    )


@pytest.mark.parametrize(
    ("written", "ended"),
    [
        ("exited 0\n", pane.Ended(pane.How.EXITED, 0)),
        ("signalled 15\n", pane.Ended(pane.How.SIGNALLED, 15)),
        ("exited 0", None),
        ("exited 0 stopped\n", None),
        ("killed 9\n", None),
        ("exited\n", None),
        ("exited 1000\n", None),
    ],
)
def test_an_ending_is_read_as_fritter_writes_one_and_any_other_is_none(written: str, ended: pane.Ended | None) -> None:
    assert pane.Ended.parsed(written) == ended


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
        os.readlink(tmp_path / pane.CLAIMED),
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


@pytest.mark.parametrize(
    ("command", "said"),
    [
        (pane.PaneCommand(["fritter", "a\0b"], {}), "fritter's command holds a NUL"),
        (
            pane.PaneCommand(["fritter"], {"TOKEN": f"{SECRET}\0"}),
            r"the brain's environment holds a NUL in \['TOKEN'\]",
        ),
    ],
)
def test_a_command_no_program_can_be_handed_is_refused_where_hands_holds_it_naming_no_value(
    tmp_path: Path, command: pane.PaneCommand, said: str
) -> None:
    with pytest.raises(Unstartable, match=said) as refused:
        process.ready_workspace(tmp_path, command)
    assert (SECRET in str(refused.value), (tmp_path / pane.COMMAND).exists()) == (False, False)
