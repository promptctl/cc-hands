"""What Claude Code's state records of its first screens, read from its .claude.json (hands.sessions.claudestate)."""

import json
from pathlib import Path

import pytest

from hands.sessions.claudestate import Absent, FirstScreen, State, first_screen, read, state_file
from hands.sessions.files import Unread


def test_claude_codes_state_is_kept_under_its_config_directory_where_one_is_given_else_in_home(tmp_path: Path) -> None:
    folder = tmp_path / "billing"
    assert state_file({"HOME": str(tmp_path / "home")}, folder) == tmp_path / "home" / ".claude.json"
    assert (
        state_file({"HOME": str(tmp_path / "home"), "CLAUDE_CONFIG_DIR": str(tmp_path / "config")}, folder)
        == tmp_path / "config" / ".claude.json"
    )
    # A relative one is from where Claude Code runs, as its own join of it is.
    assert (
        state_file({"HOME": str(tmp_path / "home"), "CLAUDE_CONFIG_DIR": "config"}, folder)
        == folder / "config" / ".claude.json"
    )


def test_claude_codes_state_for_an_environment_naming_neither_its_config_directory_nor_home_is_unread_never_hands_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "hands"))
    assert state_file({"PATH": "/usr/bin"}, tmp_path) == Unread(
        "its environment names neither CLAUDE_CONFIG_DIR nor HOME"
    )


def _written(tmp_path: Path, state: object) -> Path:
    _ = (path := tmp_path / ".claude.json").write_text(json.dumps(state))
    return path


@pytest.mark.parametrize(
    ("projects", "trusted"),
    [
        ({"/code/billing": {"hasTrustDialogAccepted": True}}, True),
        # A folder above it, trusted, trusts it.
        ({"/code": {"hasTrustDialogAccepted": True}}, True),
        ({"/code/billing": {"hasTrustDialogAccepted": False}}, False),
        ({"/code/billing": {}}, False),
        # A folder below it, or beside it, trusts it not.
        (
            {"/code/billing/api": {"hasTrustDialogAccepted": True}, "/code/other": {"hasTrustDialogAccepted": True}},
            False,
        ),
    ],
)
def test_a_folder_is_trusted_where_claude_code_recorded_it_or_a_folder_above_it_as_trusted(
    tmp_path: Path, projects: dict[str, object], trusted: bool
) -> None:
    match read(_written(tmp_path, {"projects": projects}), Path("/code/billing")):
        case State(trusted=told):
            assert told is trusted
        case other:
            raise AssertionError(other)


def test_a_state_that_is_not_there_is_absent_and_one_that_does_not_parse_unread(tmp_path: Path) -> None:
    assert read(tmp_path / ".claude.json", Path("/code")) == Absent()
    _ = (tmp_path / ".claude.json").write_text("{not json")
    assert isinstance(read(tmp_path / ".claude.json", Path("/code")), Unread)


@pytest.mark.parametrize(
    ("state", "screen"),
    [
        (Absent(), FirstScreen.ONBOARDING),
        # Claude Code shows its onboarding before it asks about a folder.
        (State(False, False, frozenset()), FirstScreen.ONBOARDING),
        (State(True, False, frozenset()), FirstScreen.TRUST),
        (State(True, True, frozenset()), None),
        (Unread("bad"), Unread("bad")),
        (State(Unread("no flag"), False, frozenset()), Unread("no flag")),
        # The first screen not through is told, whatever cannot be read after it.
        (State(False, Unread("no projects"), frozenset()), FirstScreen.ONBOARDING),
        (State(True, Unread("no projects"), frozenset()), Unread("no projects")),
    ],
)
def test_the_first_screen_a_state_holds_a_session_at_is_the_first_in_claude_codes_order_it_has_not_been_through(
    state: State | Absent | Unread, screen: FirstScreen | Unread | None
) -> None:
    assert first_screen(state) == screen
