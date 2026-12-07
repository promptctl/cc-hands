"""The shim's answer to Claude Code, in process with no daemon to post to: what it tells a session of its own reaches
the session whatever hands answers, and why a hook failed is said with it."""

import io
import json
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import pytest
from fakeprocesses import processes

from hands.sessions import heartbeat
from hands.sessions.enrollment import HUB_PORT, HubAddress, Joined, Token, write_joined
from hands.sessions.home import Home
from hands.sessions.hostreport import HostName
from hands.sessions.shim import FAILED, OVERVIEW, main
from hands.virtualclock import VirtualClock

AT = datetime(2026, 11, 29, 9, 0, tzinfo=UTC)
COMMON = {"session_id": "0f1e2d3c-aaaa-bbbb-cccc-000000000001", "transcript_path": "/nowhere/t.jsonl", "cwd": "/code/a"}
START = {**COMMON, "hook_event_name": "SessionStart", "source": "startup"}
PROMPT = {**COMMON, "hook_event_name": "UserPromptSubmit", "prompt": "hi", "prompt_id": "p1"}
STARTED = {"hookSpecificOutput": {"hookEventName": "SessionStart", "additionalContext": OVERVIEW}}


def answered(out: str) -> tuple[object, str]:
    """The shim's one answer, read whole: what it tells Claude Code of the hook, and the message it shows the user."""
    answer: dict[str, object] = json.loads(out)
    message = answer["systemMessage"]
    assert isinstance(message, str)
    return answer["hookSpecificOutput"], message


def hooked(
    home: Home, payload: dict[str, str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> tuple[int, str, str]:
    """The shim's exit, stdout and stderr for one hook, on `home`, whose socket nothing serves."""
    monkeypatch.setenv("HANDS_HOME", str(home.root))
    # Never a tap of the session running the suite, whose commands' file a start would write to.
    monkeypatch.delenv("FRITTER_TAP", raising=False)
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(json.dumps(payload).encode())))
    code = main(["hands-shim"], VirtualClock(AT), processes())
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def down(home: Home) -> None:
    """A heartbeat `hands run` left as it died: its pid runs no more."""
    heartbeat.write(
        home.status,
        heartbeat.Status(4242, AT, AT, heartbeat.HEARTBEAT, "running", 0, None, heartbeat.Run(None, False, ())),
    )


def joined(home: Home) -> None:
    """A host joined to a hub, whose `hands host` never ran."""
    write_joined(home, Joined(HubAddress("hub.local", HUB_PORT), HostName("studio"), Token("token"), "certificate"))


def test_a_session_started_while_hands_is_off_is_told_how_to_end_its_turns_and_nothing_else(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, err = hooked(Home(tmp_path), START, monkeypatch, capsys)
    assert (code, json.loads(out), err) == (0, STARTED, "")


@pytest.mark.parametrize(
    ("broken", "why"),
    [(down, "hands is down"), (joined, "`hands host` has never run here")],
    ids=["hands down", "a joined host's agent never ran"],
)
def test_a_session_started_while_hands_is_broken_is_told_how_to_end_its_turns_and_why_hands_did_not_hear_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    broken: Callable[[Home], None],
    why: str,
) -> None:
    home = Home(tmp_path)
    broken(home)
    code, out, err = hooked(home, START, monkeypatch, capsys)
    # [LAW:no-silent-failure] one answer, read whole: Claude Code reads a hook's JSON or its failed exit, never both.
    assert (code, err) == (0, "")
    told, message = answered(out)
    assert told == STARTED["hookSpecificOutput"]
    assert message.startswith(f"hands: cannot reach the hands daemon at {home.socket}")
    assert why in message


def test_a_session_whose_record_cannot_be_written_is_told_how_to_end_its_turns_and_why_hands_cannot_know_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    home = Home(tmp_path)
    # Where the sessions' records go is a file, so no record can be made in it.
    _ = home.memberships.write_text("")
    code, out, err = hooked(home, START, monkeypatch, capsys)
    assert (code, err) == (0, "")
    told, message = answered(out)
    assert told == STARTED["hookSpecificOutput"]
    assert message.startswith("hands: the hook failed before it told hands: ")


def test_a_hook_with_nothing_of_its_own_to_tell_says_why_hands_did_not_hear_it_as_the_hooks_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    home = Home(tmp_path)
    down(home)
    code, out, err = hooked(home, PROMPT, monkeypatch, capsys)
    assert (code, out) == (FAILED, "")
    assert err.startswith(f"hands: cannot reach the hands daemon at {home.socket}")
    assert "hands is down" in err
