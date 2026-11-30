"""What hands says unprompted is one control: each turn a session finishes is told through one summary, as it finishes
as finished turns are set to be told or the session is watched, and when the user asks for it otherwise, as a muted
one's always are, and every one's under do not disturb. What a session asks is said for every one, whatever is set."""

import asyncio
import json
import os
import subprocess
import zlib
from dataclasses import fields
from pathlib import Path
from typing import cast

import pytest
from conftest import PLUGIN_PATH, logged, new_sessions, patiently, skill_command
from pipecat.frames.frames import Frame
from served import served_tools
from test_narrator import heard, rendered

from hands.clock import SYSTEM
from hands.core.attention import Attention, Delivery, Level, Overlay, Spoken, Switch, Withheld
from hands.core.delta import Delta
from hands.core.events import Joined, Prompted, StatusReported, Stopped
from hands.core.pending import News, Pending
from hands.core.session import Membership, PromptId, RequestId, SessionId
from hands.core.status import Idle, Report, Stamp
from hands.sessions.attention import Settings, attention, set_attention
from hands.sessions.audit import Entry, Logged, Refocused
from hands.sessions.focus import focused, set_focus
from hands.sessions.home import Home
from hands.sessions.overlays import Overlays
from hands.sessions.payload import Rejected
from hands.sessions.tail import Tails
from hands.sessions.wide import WideEvent
from hands.voice import speech
from hands.voice.braindoor import brain_door
from hands.voice.modelswitch import Switches
from hands.voice.narrator import HeldSummaries, TurnSummaries, delivery, narrate, summarise_turn
from hands.voice.player import Player
from hands.voice.refocus import Refocus
from hands.voice.speech import Narrated, Unprompted
from hands.voice.tool import result_of
from hands.voice.tools import attention_tool, set_overlay_tool, tell_turn_tool
from hands.voice.utterance import Utterances

ONE = SessionId("one")
REPLY = "Pushed the fix. Want me to open a pull request?"


def membership(tmp_path: Path, name: str) -> Membership:
    return Membership(
        SessionId(name), pid=zlib.crc32(name.encode()), cwd=Path("/code") / name, transcript=tmp_path / f"{name}.jsonl"
    )


def finished_turn(member: Membership) -> None:
    """A transcript holding one finished turn, which ended on a question."""
    asked = {"type": "user", "uuid": "p1-u", "promptId": "p1", "message": {"role": "user", "content": "fix it"}}
    said = {"type": "assistant", "uuid": "u2", "message": {"content": [{"type": "text", "text": REPLY}]}}
    member.transcript.write_text(
        f"{json.dumps(asked, separators=(',', ':'))}\n{json.dumps(said, separators=(',', ':'))}\n"
    )


def noted(entries: list[Entry]) -> list[tuple[object, object]]:
    """Each turn held until asked for, as its utterance's event says: whose, and what kept it from being said."""
    return [
        (entry.facts["session"], entry.facts["delivered"])
        for entry in entries
        if isinstance(entry, WideEvent) and entry.event == "utterance" and entry.facts["fate"] == "noted"
    ]


def handed(told: Frame | Pending | None) -> str:
    """What the floor hands the brain of what the narrator told, as it lets it go: a turn of its own."""
    pending = told.pending if isinstance(told, Unprompted) else told
    assert pending is not None
    assert not isinstance(pending, Frame)
    [frame] = rendered(pending, names=lambda id: id)
    assert isinstance(frame, Narrated)
    return frame.text


@pytest.mark.parametrize(
    ("finished", "do_not_disturb", "overlay", "delivered"),
    [
        ("full", "off", "normal", Spoken("full", "finished")),
        ("brief", "off", "normal", Spoken("brief", "finished")),
        ("full", "off", "watched", Spoken("full", "watched")),
        ("brief", "off", "watched", Spoken("brief", "watched")),
        ("off", "off", "watched", Spoken("full", "watched")),
        ("off", "off", "normal", Withheld("off")),
        ("full", "off", "muted", Withheld("muted")),
        ("off", "off", "muted", Withheld("muted")),
        ("full", "on", "normal", Withheld("do_not_disturb")),
        ("off", "on", "watched", Withheld("do_not_disturb")),
        ("full", "on", "muted", Withheld("muted")),
    ],
)
def test_a_turn_is_told_as_finished_turns_are_set_or_the_session_watched_and_otherwise_muted_or_under_do_not_disturb_when_asked(
    finished: Level, do_not_disturb: Switch, overlay: Overlay, delivered: Delivery
) -> None:
    assert delivery(Attention(finished=finished, do_not_disturb=do_not_disturb), overlay) == delivered


async def test_every_way_a_turn_is_told_tells_the_one_summary(tmp_path: Path) -> None:
    """The summary is the thing to iterate on, so there is one: told unasked or asked for, the model is handed the same."""
    member = membership(tmp_path, "one")
    finished_turn(member)
    sessions = new_sessions(clock=SYSTEM)
    await sessions.apply(Joined(member, "startup"))
    told: dict[Delivery, str] = {}
    for delivered in (
        Spoken("full", "finished"),
        Spoken("full", "watched"),
        Withheld("off"),
        Withheld("muted"),
        Withheld("do_not_disturb"),
    ):
        held_summaries = HeldSummaries()
        frame = await summarise_turn(
            Tails(sessions), member.id, PromptId("p1"), None, heard(), Delta(), delivered, held_summaries
        )
        asked = await tell_turn_tool(sessions, held_summaries).body(session=member.id)
        assert asked == {
            "turn": "\n\n".join(
                speech.told(member.id, "one", (summary,), "full")
                for summary in cast(TurnSummaries, held_summaries.of(member.id)).summaries
            ),
            "now": "not reported yet",
        }
        told[delivered] = handed(frame) if frame is not None else str(asked["turn"])
        assert (frame is None) == isinstance(delivered, Withheld)
    assert len(set(told.values())) == 1
    [summary] = set(told.values())
    assert summary.endswith(f"so they can answer without looking at the screen: It said: {REPLY.split('. ')[1]}")


async def test_a_turn_is_asked_for_only_of_a_running_session_and_one_with_nothing_to_tell_says_so(
    tmp_path: Path,
) -> None:
    member = membership(tmp_path, "one")
    sessions = new_sessions(clock=SYSTEM)
    held_summaries = HeldSummaries()
    asked = tell_turn_tool(sessions, held_summaries)
    assert await asked.body(session=member.id) == {
        "error": "no running session has the id 'one'; take one from list_sessions"
    }
    await sessions.apply(Joined(member, "startup"))
    held_summaries.put(member.id, PromptId("p1"), None)
    assert await asked.body(session=member.id) == {
        "turn": "[hands] The Claude Code session one finished a turn with nothing in it hands could tell. Tell the user so.",
        "now": "not reported yet",
    }
    held_summaries.put(member.id, PromptId("p1"), News(None, "Told.", "", "", (), frozenset()))
    held_summaries.unread(member.id, PromptId("p1"))
    assert (
        (await asked.body(session=member.id))["turn"]
        == f"{speech.told(member.id, 'one', (News(None, 'Told.', '', '', (), frozenset()),), 'full')}\n\n[hands] hands could not read the rest of the turn the Claude Code session one finished. Tell the user so."
    )


async def test_the_narrator_tells_a_watched_session_s_turn_and_holds_an_unwatched_one_s_until_asked(
    tmp_path: Path,
) -> None:
    watched, other = membership(tmp_path, "watched"), membership(tmp_path, "other")
    home = Home(tmp_path / "home")
    entries: list[Entry] = []
    sessions = new_sessions(clock=SYSTEM, record=entries.append)
    for each in (watched, other):
        finished_turn(each)
        await sessions.apply(Joined(each, "startup"))
        await sessions.apply(StatusReported(each.id, Report(Idle(), Stamp(1)), at=1.0))
    assert await set_overlay_tool(sessions, Overlays(home)).body(session=watched.id, overlay="watched") == {
        "readback": "I'll tell you each turn watched finishes."
    }
    queued: asyncio.Queue[Frame] = asyncio.Queue()
    held_summaries = HeldSummaries()
    utterances = Utterances(SYSTEM, entries.append)
    keeping = asyncio.create_task(utterances.keep())
    narrating = asyncio.create_task(
        narrate(sessions, utterances, Tails(sessions), queued.put, Attention, Overlays(home), held_summaries)
    )
    try:
        for each in (other, watched):
            await sessions.apply(Prompted(each.id, at=2.0, mode=None, prompt=PromptId("p1"), text=""))
            await sessions.apply(
                Stopped(
                    each.id,
                    REPLY,
                    mode=None,
                    prompt=PromptId("p1"),
                    again=False,
                    heard=Stamp(1500),
                    request=RequestId(f"stop-{each.id}"),
                )
            )
        frame = await asyncio.wait_for(queued.get(), 5.0)
        told = handed(frame)
    finally:
        narrating.cancel()
        keeping.cancel()
    assert queued.empty()
    assert [
        speech.told(watched.id, "watched", (summary,), "full")
        for summary in cast(TurnSummaries, held_summaries.of(watched.id)).summaries
    ] == [told]
    assert "session watched (id watched) finished a turn" in told
    assert [summary.reply for summary in cast(TurnSummaries, held_summaries.of(other.id)).summaries] == [REPLY]
    assert noted(entries) == [(other.id, Withheld("off"))]
    assert [utterance.facts["delivered"] for utterance in cast(Unprompted, frame).utterances] == [
        Spoken("full", "watched")
    ]


async def test_a_session_whose_overlay_cannot_be_read_is_told_as_a_normal_one_and_the_reason_is_logged(
    tmp_path: Path,
) -> None:
    member = membership(tmp_path, "unreadable")
    finished_turn(member)
    home = Home(tmp_path / "home")
    home.overlays.mkdir(parents=True)
    home.overlay(member.id).write_text("loud\n")
    with logged() as entries:
        sessions = new_sessions(clock=SYSTEM, record=entries.append)
        await sessions.apply(Joined(member, "startup"))
        utterances = Utterances(SYSTEM, entries.append)
        keeping = asyncio.create_task(utterances.keep())
        narrating = asyncio.create_task(
            narrate(
                sessions,
                utterances,
                Tails(sessions),
                asyncio.Queue[Frame]().put,
                Attention,
                Overlays(home),
                HeldSummaries(),
            )
        )
        try:
            await sessions.apply(Prompted(member.id, at=2.0, mode=None, prompt=PromptId("p1"), text=""))
            await sessions.apply(
                Stopped(
                    member.id,
                    REPLY,
                    mode=None,
                    prompt=PromptId("p1"),
                    again=False,
                    heard=Stamp(1500),
                    request=RequestId("stop"),
                )
            )
            async with asyncio.timeout(5):
                await patiently(lambda: bool(noted(entries)), lambda: len(entries))
        finally:
            narrating.cancel()
            keeping.cancel()
    assert noted(entries) == [(member.id, Withheld("off"))]
    assert any(
        isinstance(entry, Logged)
        and "cannot read the overlay of session unreadable" in entry.message
        and "loud" in entry.message
        for entry in entries
    )


async def test_a_turn_asked_for_moves_the_focus_to_its_session_as_a_turn_told_as_it_finishes_does(
    tmp_path: Path,
) -> None:
    member = membership(tmp_path, "one")
    home = Home(tmp_path)
    set_focus(home, SessionId("other"))
    sessions = new_sessions(clock=SYSTEM)
    await sessions.apply(Joined(member, "startup"))
    held_summaries = HeldSummaries()
    held_summaries.put(member.id, PromptId("p1"), News(None, "Told.", "", "", (), frozenset()))
    recorded: list[Entry] = []
    told = served_tools(
        brain_door(
            sessions,
            home,
            Player(lambda _: None),
            Refocus(sessions, home, recorded.append),
            lambda: None,
            Switches(Player(lambda _: None)),
        ),
        [tell_turn_tool(sessions, held_summaries)],
    )["tell_turn"].tool
    await told.body(session=member.id)
    assert focused(home) == member.id
    # [LAW:nothing-unseen] recorded as a move made as a turn is told is, so its line and level are the one kind.
    assert recorded == [Refocused(member.id, "moved", None)]


async def test_a_turn_asked_for_with_no_voice_turn_around_it_leaves_the_focus_where_it_was(tmp_path: Path) -> None:
    """The act alone, as the remote door calls it: the focus is the voice conversation's, and only a voice turn moves it."""
    member = membership(tmp_path, "one")
    home = Home(tmp_path)
    set_focus(home, SessionId("other"))
    sessions = new_sessions(clock=SYSTEM)
    await sessions.apply(Joined(member, "startup"))
    held_summaries = HeldSummaries()
    held_summaries.put(member.id, PromptId("p1"), News(None, "Told.", "", "", (), frozenset()))
    asked = await tell_turn_tool(sessions, held_summaries).body(session=member.id)
    assert "Told." in str(asked["turn"])
    assert focused(home) == SessionId("other")


async def test_a_refused_telling_in_a_voice_turn_moves_no_focus(tmp_path: Path) -> None:
    home = Home(tmp_path)
    set_focus(home, SessionId("other"))
    sessions = new_sessions(clock=SYSTEM)
    recorded: list[Entry] = []
    told = served_tools(
        brain_door(
            sessions,
            home,
            Player(lambda _: None),
            Refocus(sessions, home, recorded.append),
            lambda: None,
            Switches(Player(lambda _: None)),
        ),
        [tell_turn_tool(sessions, HeldSummaries())],
    )["tell_turn"].tool
    assert "error" in result_of(await told.body(session="gone"))
    assert (focused(home), recorded) == (SessionId("other"), [])


async def test_a_turn_asked_for_before_any_has_finished_is_said_to_be_missing(tmp_path: Path) -> None:
    member = membership(tmp_path, "one")
    sessions = new_sessions(clock=SYSTEM)
    await sessions.apply(Joined(member, "startup"))
    result = await tell_turn_tool(sessions, HeldSummaries()).body(session=member.id)
    assert "error" in result
    assert "has finished since hands started" in str(result["error"])


async def test_what_is_said_unprompted_is_set_by_voice_in_one_call_and_holds_across_a_restart(tmp_path: Path) -> None:
    setting = attention_tool(home := Home(tmp_path)).body
    result = await setting(changes=[{"kind": "finished", "level": "brief"}, {"kind": "ended", "level": "off"}])
    assert result == {
        "readback": "I tell each finished turn in a few words. I don't tell what the focused session is doing. I don't say when a session ends. I tell none of Claude Code's other events. What needs your answer is always said."
    }
    assert attention(Home(tmp_path)) == Attention(finished="brief", ended="off")
    # Do not disturb holds the rest and leaves its levels as they were, so turning it off is back to them.
    await setting(changes=[{"kind": "do_not_disturb", "level": "on"}])
    assert attention(home) == Attention(finished="brief", ended="off", do_not_disturb="on")
    await setting(changes=[{"kind": "do_not_disturb", "level": "off"}])
    assert attention(home) == Attention(finished="brief", ended="off")


async def test_asking_what_is_set_changes_nothing_and_says_it(tmp_path: Path) -> None:
    result = await attention_tool(Home(tmp_path)).body(changes=[])
    assert result == {
        "readback": "Finished turns wait until you ask, except a watched session's. I don't tell what the focused session is doing. I say when a session ends. I tell none of Claude Code's other events. What needs your answer is always said."
    }
    # Read and never written, so it cannot land over a change made meanwhile.
    assert not Home(tmp_path).attention.exists()


async def test_a_change_mends_a_file_that_cannot_be_read_and_asking_what_is_set_says_it_cannot(tmp_path: Path) -> None:
    """Unreadable, the file is in effect as the defaults; a change is made to them, so do not disturb can be set by voice."""
    home = Home(tmp_path)
    home.attention.parent.mkdir(parents=True, exist_ok=True)
    home.attention.write_text('{"volume": "up", "progress": "brief"}\n')
    setting = attention_tool(home).body
    assert "error" in await setting(changes=[])
    await setting(changes=[{"kind": "do_not_disturb", "level": "on"}])
    assert attention(home) == Attention(do_not_disturb="on")


async def test_a_change_missing_its_level_is_refused_to_the_model_with_nothing_set(tmp_path: Path) -> None:
    result = await attention_tool(home := Home(tmp_path)).body(changes=[{"kind": "do_not_disturb"}])
    assert result == {"error": "changes[0] has no level"}
    assert not home.attention.exists()


async def test_a_kind_turned_on_is_all_of_it_and_a_level_a_kind_does_not_have_is_refused_with_nothing_set(
    tmp_path: Path,
) -> None:
    setting = attention_tool(home := Home(tmp_path)).body
    await setting(changes=[{"kind": "progress", "level": "on"}])
    assert attention(home).progress == "full"
    result = await setting(changes=[{"kind": "finished", "level": "off"}, {"kind": "ended", "level": "brief"}])
    assert result == {"error": "'brief' is no level of ended; it is one of on, off"}
    assert attention(home) == Attention(progress="full")


def test_the_model_is_offered_only_the_kinds_and_levels_there_are(tmp_path: Path) -> None:
    items = cast(
        dict[str, dict[str, object]],
        cast(dict[str, object], attention_tool(Home(tmp_path)).properties["changes"]["items"])["properties"],
    )
    # Every setting there is, and no other: the kinds offered are Attention's own.
    assert (items["kind"]["enum"], items["level"]["enum"]) == (
        [field.name for field in fields(Attention)],
        ["off", "brief", "full", "on"],
    )


async def test_the_file_holds_only_what_the_user_set_so_a_kind_never_set_follows_its_default(tmp_path: Path) -> None:
    """Defaults written alongside a change would hold every kind at the default of the hands that wrote it."""
    setting = attention_tool(home := Home(tmp_path)).body
    await setting(changes=[{"kind": "finished", "level": "brief"}])
    await setting(changes=[{"kind": "do_not_disturb", "level": "on"}])
    assert json.loads(home.attention.read_text()) == {"finished": "brief", "do_not_disturb": "on"}


def test_do_not_disturb_set_before_it_had_its_name_still_holds_and_is_written_under_it(tmp_path: Path) -> None:
    """A hands from before do not disturb had its name wrote it as `quiet`."""
    home = Home(tmp_path)
    home.attention.write_text('{"finished": "brief", "quiet": "on"}\n')
    assert attention(home) == Attention(finished="brief", do_not_disturb="on")
    assert json.loads(home.attention.read_text()) == {"finished": "brief", "do_not_disturb": "on"}


def test_a_file_holding_anything_but_settings_is_refused_and_a_kind_never_written_is_at_its_default(
    tmp_path: Path,
) -> None:
    home = Home(tmp_path)
    home.attention.write_text('{"finished": "brief"}')
    assert attention(home) == Attention(finished="brief")
    for written in ("loud", '["on"]', '{"finished": "loud"}', '{"volume": "full"}'):
        home.attention.write_text(written)
        with pytest.raises(Rejected):
            attention(home)


@pytest.mark.parametrize(
    ("overlay", "readback"),
    [
        ("watched", "I'll tell you each turn dropped finishes."),
        ("normal", "I'll hold dropped's turns until you ask for one."),
        ("muted", "dropped is muted: I'll hold its turns until you ask. It still speaks when it needs your answer."),
    ],
)
async def test_setting_a_session_s_overlay_says_what_is_told_of_it_and_holds(
    tmp_path: Path, overlay: Overlay, readback: str
) -> None:
    member = membership(tmp_path, "dropped")
    sessions = new_sessions(clock=SYSTEM)
    await sessions.apply(Joined(member, "startup"))
    result = await set_overlay_tool(sessions, Overlays(Home(tmp_path / "home"))).body(
        session=member.id, overlay=overlay
    )
    assert result == {"readback": readback}
    assert Overlays(Home(tmp_path / "home")).of(member.id) == overlay


@pytest.mark.parametrize(
    ("set_to", "readback"),
    [
        ({"finished": "full"}, "I'll tell you each turn dropped finishes, as I tell every session's."),
        (
            {"finished": "full", "do_not_disturb": "on"},
            "Do not disturb is on, so I'm holding dropped's turns. Once it is off, I'll tell you each turn dropped finishes, as I tell every session's.",
        ),
        (
            {"do_not_disturb": "on"},
            "Do not disturb is on, so I'm holding dropped's turns. Once it is off, I'll hold dropped's turns until you ask for one.",
        ),
    ],
)
async def test_a_normal_session_s_readback_says_how_its_turns_are_told_as_set(
    tmp_path: Path, set_to: Settings, readback: str
) -> None:
    """The readback is the delivery: unwatching a session with finished turns told does not stop its turns, and says so."""
    member = membership(tmp_path, "dropped")
    home = Home(tmp_path / "home")
    set_attention(home, set_to)
    sessions = new_sessions(clock=SYSTEM)
    await sessions.apply(Joined(member, "startup"))
    result = await set_overlay_tool(sessions, Overlays(home)).body(session=member.id, overlay="normal")
    assert result == {"readback": readback}


async def test_an_overlay_set_with_the_switch_unreadable_is_set_and_read_back_as_the_narrator_will_deliver_it(
    tmp_path: Path,
) -> None:
    member = membership(tmp_path, "dropped")
    home = Home(tmp_path / "home")
    home.attention.parent.mkdir(parents=True, exist_ok=True)
    home.attention.write_text("loud\n")
    sessions = new_sessions(clock=SYSTEM)
    await sessions.apply(Joined(member, "startup"))
    result = await set_overlay_tool(sessions, Overlays(home)).body(session=member.id, overlay="normal")
    assert result == {"readback": "I'll hold dropped's turns until you ask for one."}
    assert Overlays(home).of(member.id) == "normal"


def test_set_overlay_offers_the_model_only_the_overlays_there_are(tmp_path: Path) -> None:
    sessions = new_sessions(clock=SYSTEM)
    assert set_overlay_tool(sessions, Overlays(Home(tmp_path))).properties["overlay"]["enum"] == [
        "normal",
        "watched",
        "muted",
    ]


async def test_an_overlay_the_model_names_that_is_none_is_refused_and_nothing_is_set(tmp_path: Path) -> None:
    member = membership(tmp_path, "one")
    sessions = new_sessions(clock=SYSTEM)
    await sessions.apply(Joined(member, "startup"))
    result = await set_overlay_tool(sessions, Overlays(Home(tmp_path / "home"))).body(
        session=member.id, overlay="do_not_disturb"
    )
    assert result == {"error": "'do_not_disturb' is no overlay; it is one of normal, watched, muted"}
    assert not (tmp_path / "home" / "overlays").exists()


async def test_a_muted_session_s_turn_is_held_with_finished_turns_told_and_told_when_asked(tmp_path: Path) -> None:
    """Muting holds a session's Stops: nothing is said as it finishes, and its turn is told when the user asks for it."""
    muted, other = membership(tmp_path, "muted"), membership(tmp_path, "other")
    home = Home(tmp_path / "home")
    entries: list[Entry] = []
    sessions = new_sessions(clock=SYSTEM, record=entries.append)
    for each in (muted, other):
        finished_turn(each)
        await sessions.apply(Joined(each, "startup"))
        await sessions.apply(StatusReported(each.id, Report(Idle(), Stamp(1)), at=1.0))
    await set_overlay_tool(sessions, Overlays(home)).body(session=muted.id, overlay="muted")
    queued: asyncio.Queue[Frame] = asyncio.Queue()
    held_summaries = HeldSummaries()
    utterances = Utterances(SYSTEM, entries.append)
    keeping = asyncio.create_task(utterances.keep())
    narrating = asyncio.create_task(
        narrate(
            sessions,
            utterances,
            Tails(sessions),
            queued.put,
            lambda: Attention(finished="full"),
            Overlays(home),
            held_summaries,
        )
    )
    try:
        for each in (muted, other):
            await sessions.apply(Prompted(each.id, at=2.0, mode=None, prompt=PromptId("p1"), text=""))
            await sessions.apply(
                Stopped(
                    each.id,
                    REPLY,
                    mode=None,
                    prompt=PromptId("p1"),
                    again=False,
                    heard=Stamp(1500),
                    request=RequestId(f"stop-{each.id}"),
                )
            )
        frame = await asyncio.wait_for(queued.get(), 5.0)
        told = handed(frame)
    finally:
        narrating.cancel()
        keeping.cancel()
    assert queued.empty()
    assert "session other (id other) finished a turn" in told
    assert noted(entries) == [(muted.id, Withheld("muted"))]
    assert [utterance.facts["delivered"] for utterance in cast(Unprompted, frame).utterances] == [
        Spoken("full", "finished")
    ]
    asked = await tell_turn_tool(sessions, held_summaries).body(session=muted.id)
    assert "session muted (id muted) finished a turn" in str(asked["turn"])
    assert REPLY.split(". ")[0] in str(asked["turn"])


def test_an_overlay_holds_across_a_restart_and_a_session_never_set_is_normal(tmp_path: Path) -> None:
    Overlays(Home(tmp_path)).set(ONE, "muted")
    restarted = Overlays(Home(tmp_path))
    assert (restarted.of(ONE), restarted.of(SessionId("other"))) == ("muted", "normal")
    restarted.set(ONE, "normal")
    assert Overlays(Home(tmp_path)).of(ONE) == "normal"


def test_an_overlay_file_holding_anything_else_is_refused(tmp_path: Path) -> None:
    home = Home(tmp_path)
    home.overlays.mkdir()
    home.overlay(ONE).write_text("loud\n")
    with pytest.raises(Rejected):
        Overlays(home).of(ONE)


async def test_a_session_that_is_not_running_cannot_have_its_overlay_set(tmp_path: Path) -> None:
    sessions = new_sessions(clock=SYSTEM)
    result = await set_overlay_tool(sessions, Overlays(Home(tmp_path))).body(session="../escape", overlay="watched")
    assert "error" in result
    assert not (tmp_path / "overlays").exists()


def skill(home: Home, cwd: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
    """`/hands:attention` as the skill runs it: the plugin's own command line, in the session's directory."""
    environment = os.environ | {"HANDS_HOME": str(home.root), "PATH": PLUGIN_PATH}
    return subprocess.run(
        skill_command("attention", *arguments), shell=True, env=environment, cwd=cwd, capture_output=True, text=True
    )


@pytest.mark.outside
def test_the_skill_sets_what_is_said_unprompted_and_says_what_is_set(tmp_path: Path) -> None:
    home = Home(tmp_path / "home")
    asked = skill(home, tmp_path)
    assert (asked.returncode, asked.stderr) == (0, "")
    assert asked.stdout.startswith("Finished turns wait until you ask")
    turned_on = skill(home, tmp_path, "Do_Not_Disturb", "On", "progress", "brief")
    assert (turned_on.returncode, turned_on.stderr) == (0, "")
    assert "Do not disturb is on" in turned_on.stdout
    assert attention(home) == Attention(progress="brief", do_not_disturb="on")


@pytest.mark.outside
@pytest.mark.parametrize(
    ("arguments", "refused"),
    [
        (("do_not_disturb",), "hands attention: expected a kind and its level, in pairs, got 'do_not_disturb'\n"),
        (
            ("volume", "up"),
            "hands attention: 'volume' is no kind of thing hands says unprompted; it is one of finished, progress, ended, do_not_disturb, permission_denied, subagent_start, subagent_stop, task_completed, config_change, pre_compact, clear\n",
        ),
    ],
)
def test_the_skill_refuses_what_is_no_setting_and_leaves_what_is_set_alone(
    tmp_path: Path, arguments: tuple[str, ...], refused: str
) -> None:
    home = Home(tmp_path / "home")
    set_attention(home, {"finished": "full"})
    result = skill(home, tmp_path, *arguments)
    assert (result.returncode != 0, result.stdout, result.stderr) == (True, "", refused)
    assert attention(home) == Attention(finished="full")
