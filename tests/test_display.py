"""The text Claude Code displays, spooled by its MessageDisplay hook as every other hook is, and applied as it is heard."""

from pathlib import Path

import pytest
from fixtures.sessionregistry import new_sessions
from spooled import listening

from hands.core.events import Displayed
from hands.core.session import PromptId, SessionId
from hands.sessions.audit import Entry
from hands.sessions.home import Home
from hands.sessions.hooks import parse_display
from hands.sessions.payload import Payload, Rejected
from hands.sessions.wide import WideEvent
from hands.virtualclock import VirtualClock

SID = SessionId("9a07bdf1-5512-402c-a1ea-4b3d10f6a73d")

LINE = "3. The OS first checks local sources such as the hosts file and its own DNS cache.\n"
# As Claude Code gave it, with the paths shortened.
DISPLAYED: dict[str, object] = {
    "session_id": SID,
    "transcript_path": "/x/9a07bdf1.jsonl",
    "cwd": "/x",
    "hook_event_name": "MessageDisplay",
    "prompt_id": "ec58f7d1-9dad-4171-877d-8026f2961d81",
    "turn_id": "cac59a10-6c1f-46c1-8047-05358855e6d4",
    "message_id": "a4e632ff-0000-0000-0000-000000000000",
    "index": 3,
    "final": False,
    "delta": LINE,
}


def test_a_displayed_batch_is_its_lines_in_the_turn_its_prompt_names() -> None:
    assert parse_display(Payload(DISPLAYED), at=7.0) == Displayed(
        SID, (PromptId("ec58f7d1-9dad-4171-877d-8026f2961d81"),), LINE, 7.0
    )


def test_a_display_is_parsed_from_no_other_hook() -> None:
    with pytest.raises(Rejected, match="is not MessageDisplay"):
        _ = parse_display(Payload({**DISPLAYED, "hook_event_name": "PermissionRequest"}), at=7.0)


async def test_a_spooled_display_is_applied_and_joins_no_session(tmp_path: Path) -> None:
    recorded: list[Entry] = []
    sessions = new_sessions(clock=VirtualClock(), record=recorded.append)
    async with listening(Home(tmp_path), sessions, record=recorded.append) as heard:
        _ = await heard.hook(DISPLAYED)
        assert sessions.live() == []
        _ = await heard.hook({**DISPLAYED, "hook_event_name": "SessionStart", "source": "startup"})
        # Text is gathered for the turn it was displayed in.
        _ = await heard.hook({**DISPLAYED, "hook_event_name": "UserPromptSubmit", "prompt": "how does DNS work?"})
        _ = await heard.hook(DISPLAYED)
    applied = [
        entry.facts["applied"]
        for entry in recorded
        if isinstance(entry, WideEvent) and isinstance(entry.facts.get("applied"), Displayed)
    ]
    assert applied == [Displayed(SID, (PromptId("ec58f7d1-9dad-4171-877d-8026f2961d81"),), LINE, 0.0)]
    # [LAW:nothing-unseen] one event for each hook heard.
    hooks = [entry for entry in recorded if isinstance(entry, WideEvent) and entry.event == "hook"]
    assert [(hook.outcome, hook.facts["hook"]) for hook in hooks] == [
        ("ok", "MessageDisplay"),
        ("ok", "SessionStart"),
        ("ok", "UserPromptSubmit"),
        ("ok", "MessageDisplay"),
    ]
