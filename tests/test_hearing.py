"""What hands hears of the hooks a session spooled (hands.sessions.hearing), on the real spool, in the test's process: the
session's file kept as each hook says, its events applied, what the spool held as hands started folded in as past, and a
name left for the session's next prompt."""

import asyncio
import fcntl
import json
import os
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, cast, override

import pytest
from conftest import settled
from fakeprocesses import Running, processes
from fixtures.sessionregistry import new_sessions
from spooled import CLAUDE, Waiting, heard_by, listening, running, spool

from hands.core.effects import Summarise, ToldByStop
from hands.core.events import Joined, Located, Prompted, StatusReported, Stopped, Taken
from hands.core.session import Membership, Opened, PromptId, RequestId, Session, SessionId, Told, Unreported
from hands.core.status import Busy, Report, Stamp
from hands.sessions import hearing as hearing_module
from hands.sessions import spoolreader as spool_reader
from hands.sessions.appended import Position
from hands.sessions.audit import Entry
from hands.sessions.delta import NoChanges
from hands.sessions.hearing import SpoolHeard, hear
from hands.sessions.home import Home
from hands.sessions.hooks import Hook
from hands.sessions.liveness import sweep
from hands.sessions.membership import read_membership, write_membership
from hands.sessions.names import Due, NameGiven, Names, NameUnread, NameWithheld
from hands.sessions.reader import HookReader, Reader
from hands.sessions.registry import Sessions, StopHeld
from hands.sessions.spool import ASKING, HEARING, read_position, title, write_position
from hands.sessions.spoolreader import Read
from hands.sessions.tail import Tails
from hands.sessions.transcript import Held
from hands.sessions.wide import Fact, WideEvent
from hands.virtualclock import VirtualClock

SID = SessionId("0f1e2d3c-aaaa-bbbb-cccc-000000000001")
COMMON = {"session_id": SID, "transcript_path": "/nowhere/t.jsonl", "cwd": "/code/a"}
START = {**COMMON, "hook_event_name": "SessionStart", "source": "startup"}
PROMPT = {**COMMON, "hook_event_name": "UserPromptSubmit", "prompt": "hi", "prompt_id": "p1"}
STOP = {
    **COMMON,
    "hook_event_name": "Stop",
    "stop_hook_active": False,
    "last_assistant_message": "done",
    "prompt_id": "p1",
}
END = {**COMMON, "hook_event_name": "SessionEnd", "reason": "other"}
ASK = {**COMMON, "hook_event_name": "PermissionRequest", "tool_name": "Bash", "tool_input": {"command": "ls"}}
MEMBER = Membership(SID, pid=CLAUDE, cwd=Path("/code/a"), transcript=Path("/nowhere/t.jsonl"))
NAMED = {"hookSpecificOutput": {"hookEventName": "UserPromptSubmit", "sessionTitle": "naming fix"}}


def hooks(recorded: list[Entry]) -> list[tuple[str, str | None, dict[str, Fact]]]:
    """Each hook event recorded: how it ended, why it failed, and the facts naming the hook and the branch it took."""
    return [
        (
            entry.outcome,
            entry.error,
            {name: entry.facts[name] for name in ("hook", "stop", "name") if name in entry.facts},
        )
        for entry in recorded
        if isinstance(entry, WideEvent) and entry.event == "hook"
    ]


@pytest.fixture
def sessions() -> Sessions:
    return new_sessions(clock=VirtualClock())


async def test_a_start_records_membership_and_joins_the_registry(tmp_path: Path, sessions: Sessions) -> None:
    home = Home(tmp_path)
    async with listening(home, sessions) as heard:
        await heard.hook(START)
        await heard.hook(PROMPT)
    assert [listing.session for listing in sessions.live()] == [
        Session(MEMBER, Unreported(prompted=0.0), mode=None, turn=Opened(PromptId("p1")))
    ]
    assert read_membership(home, SID) == MEMBER


async def test_a_session_running_before_the_plugin_joins_on_its_first_hook_and_its_turn_is_told(
    tmp_path: Path, sessions: Sessions
) -> None:
    """/reload-plugins in a running session fires no start hook: its first prompt is where hands hears of it."""
    home = Home(tmp_path)
    async with listening(home, sessions) as heard:
        await heard.hook(PROMPT)
        assert [listing.session for listing in sessions.live()] == [
            Session(MEMBER, Unreported(prompted=0.0), mode=None, turn=Opened(PromptId("p1")))
        ]
        assert read_membership(home, SID) == MEMBER
        await heard.hook(STOP)
        assert await sessions.story() == Summarise(
            SID, PromptId("p1"), ToldByStop("done"), ids=frozenset({PromptId("p1")})
        )


async def test_a_stop_is_decided_on_the_status_and_transcript_claude_code_wrote_before_it_however_soon_it_came(
    tmp_path: Path, sessions: Sessions
) -> None:
    # [LAW:no-ambient-temporal-coupling] no read on the period came between the prompt and the Stop: the Stop names the
    # id Claude went on under, which only the transcript says, and it is read as the Stop is heard.
    home = Home(tmp_path / "home")
    config = tmp_path / "claude"
    transcript = config / "projects" / "-code-a" / f"{SID}.jsonl"
    transcript.parent.mkdir(parents=True)
    located = {"transcript_path": str(transcript)}
    async with listening(home, sessions) as heard:
        await heard.hook({**START, **located})
        await heard.hook({**PROMPT, **located})
        status = config / "sessions" / f"{CLAUDE}.json"
        status.parent.mkdir()
        _ = status.write_text(json.dumps({"pid": CLAUDE, "sessionId": SID, "status": "busy", "statusUpdatedAt": 1000}))
        said = [("p1", "hi", "On it."), ("p2", "and then?", "done")]
        # Compact, as Claude Code writes its records.
        _ = transcript.write_text(
            "".join(
                json.dumps(record, separators=(",", ":")) + "\n"
                for prompt, asked, answer in said
                for record in (
                    {"type": "user", "promptId": prompt, "message": {"role": "user", "content": asked}},
                    {
                        "type": "assistant",
                        "message": {"role": "assistant", "content": [{"type": "text", "text": answer}]},
                    },
                )
            )
        )
        await heard.hook({**STOP, **located, "prompt_id": "p2"})
        assert await sessions.story() == Summarise(
            SID, PromptId("p2"), ToldByStop("done"), ids=frozenset({PromptId("p1"), PromptId("p2")})
        )


async def test_a_later_hook_leaves_the_membership_its_start_wrote(tmp_path: Path, sessions: Sessions) -> None:
    home = Home(tmp_path)
    async with listening(home, sessions) as heard:
        await heard.hook(START, fritter="/tmp/fritter-abc.sock")
        await heard.hook({**PROMPT, "cwd": "/code/a/sub"})
    assert read_membership(home, SID).fritter == Path("/tmp/fritter-abc.sock")
    assert read_membership(home, SID).cwd == Path("/code/a")


def _entered_worktree(tmp_path: Path) -> tuple[dict[str, object], dict[str, object]]:
    """A session's start, its transcript written, and the EnterWorktree call's PostToolUse once Claude Code has renamed
    the transcript into the worktree's project, naming it there."""
    started, moved = tmp_path / "-code-a" / "t.jsonl", tmp_path / "-code-a--claude-worktrees-lane" / "t.jsonl"
    started.parent.mkdir()
    _ = started.write_text("{}\n")
    moved.parent.mkdir()
    return {**START, "transcript_path": str(started)}, {
        **COMMON,
        "hook_event_name": "PostToolUse",
        "tool_name": "EnterWorktree",
        "tool_input": {"name": "lane"},
        "transcript_path": str(moved),
        "cwd": "/code/a/.claude/worktrees/lane",
    }


async def test_a_hook_naming_the_transcript_claude_code_moved_moves_the_session_there_and_says_so(
    tmp_path: Path,
) -> None:
    """Claude Code renames the transcript into the worktree's project as a session enters one, and every hook
    after names it there, the EnterWorktree call's own PostToolUse first. The file and the registry follow it; the cwd
    stays the start's, since a hook's cwd is the shell's, which a `cd` moves too."""
    home = Home(tmp_path / "home")
    recorded: list[Entry] = []
    registry = new_sessions(clock=VirtualClock(), record=recorded.append)
    start, entered = _entered_worktree(tmp_path)
    moved = str(entered["transcript_path"])
    async with listening(home, registry) as heard:
        await heard.hook(start, fritter="/tmp/fritter-abc.sock")
        _ = await asyncio.to_thread(Path(str(start["transcript_path"])).rename, moved)
        await heard.hook(entered, fritter="/tmp/fritter-abc.sock")
    membership = Membership(
        SID, pid=CLAUDE, cwd=Path("/code/a"), transcript=Path(moved), fritter=Path("/tmp/fritter-abc.sock")
    )
    assert read_membership(home, SID) == membership
    assert [listing.session.membership for listing in registry.live()] == [membership]
    # [LAW:nothing-unseen] the move is applied as its own event, naming where the session's transcript is now.
    assert [
        entry.facts["applied"]
        for entry in recorded
        if isinstance(entry, WideEvent) and isinstance(entry.facts.get("applied"), Located)
    ] == [Located(membership)]


async def test_a_background_hook_landing_after_the_move_leaves_the_session_where_its_transcript_is(
    tmp_path: Path, sessions: Sessions
) -> None:
    """PostToolUse runs in the background, so the hook of a call made before EnterWorktree can land after the hook that
    named the moved transcript, naming the path the rename left. The file, and the session, stay where the transcript is."""
    home = Home(tmp_path / "home")
    start, entered = _entered_worktree(tmp_path)
    async with listening(home, sessions) as heard:
        await heard.hook(start)
        _ = await asyncio.to_thread(Path(str(start["transcript_path"])).rename, str(entered["transcript_path"]))
        await heard.hook(entered)
        await heard.hook({**start, "hook_event_name": "PostToolUse", "tool_name": "Bash", "tool_input": {}})
    assert read_membership(home, SID).transcript == Path(str(entered["transcript_path"]))
    assert [listing.session.membership.transcript for listing in sessions.live()] == [
        Path(str(entered["transcript_path"]))
    ]


async def test_a_late_hook_of_a_session_its_process_has_moved_on_from_writes_nothing(
    tmp_path: Path, sessions: Sessions
) -> None:
    """After a /clear the start's file names the process, and it must stay the newest file naming it, or the sweep would
    take the old session for the one the process holds and end the new one."""
    home = Home(tmp_path)
    cleared = SessionId("0f1e2d3c-aaaa-bbbb-cccc-00000000000c")
    async with listening(home, sessions) as heard:
        await heard.hook({**START, "session_id": cleared})
        await heard.hook({**END, "session_id": cleared})
        await heard.hook(START)
        await heard.hook({**PROMPT, "session_id": cleared})
    assert not home.membership(cleared).exists()
    assert [listing.session.membership.id for listing in sessions.live()] == [SID]


async def test_a_session_resumed_in_another_terminal_is_kept_as_its_first_process_ends(
    tmp_path: Path, sessions: Sessions
) -> None:
    home = Home(tmp_path)
    resumed = CLAUDE + 1
    async with listening(home, sessions, processes=processes(Running(CLAUDE), Running(resumed))) as heard:
        await heard.hook(START)
        await heard.hook(START, pid=resumed)
        await heard.hook(STOP)
        assert read_membership(home, SID).pid == resumed
        await heard.hook(END)
    assert read_membership(home, SID).pid == resumed
    replacement = sessions.live_session(SID)
    assert replacement is not None and replacement.membership.pid == resumed


async def test_a_hook_that_lands_after_its_session_ended_does_not_bring_it_back(
    tmp_path: Path, sessions: Sessions
) -> None:
    """A background hook racing its session's end can write the file again; the registry holds the session as gone, so
    attaching it is nothing, and the sweep that finds its process over says nothing either."""
    home = Home(tmp_path)
    async with listening(home, sessions) as heard:
        await heard.hook(START)
        await heard.hook(END)
        await heard.hook(PROMPT)
    # The claude the hooks named, still running: its session ended by its hook alone.
    await sweep(running(), home, sessions, frozenset())
    assert sessions.live() == []
    assert sessions.live_session(SID) is None


async def test_a_file_a_dead_process_left_under_this_session_is_replaced_on_its_first_hook(
    tmp_path: Path, sessions: Sessions
) -> None:
    """A session killed while hands was off, resumed with the plugin off, and joined by /reload-plugins."""
    home = Home(tmp_path)
    # A pid no process in the table holds.
    write_membership(home, Membership(SID, pid=CLAUDE + 1, cwd=Path("/code/a"), transcript=Path("/t.jsonl")), 1.0)
    async with listening(home, sessions) as heard:
        await heard.hook(PROMPT)
    assert read_membership(home, SID).pid == CLAUDE
    assert [listing.session.membership.pid for listing in sessions.live()] == [CLAUDE]


async def test_a_file_an_ended_session_left_under_this_process_pid_does_not_stop_it_joining(
    tmp_path: Path, sessions: Sessions
) -> None:
    """A session that ended while hands was off left its file, and its pid came round to this one."""
    home = Home(tmp_path)
    ended = SessionId("0f1e2d3c-aaaa-bbbb-cccc-00000000000e")
    write_membership(home, Membership(ended, pid=CLAUDE, cwd=Path("/code/old"), transcript=Path("/old.jsonl")), 1.0)
    async with listening(home, sessions, processes=processes(Running(CLAUDE, start=1000.0))) as heard:
        await heard.hook(PROMPT)
    assert read_membership(home, SID).pid == CLAUDE


async def test_an_end_removes_membership_and_leaves_the_listing(tmp_path: Path, sessions: Sessions) -> None:
    home = Home(tmp_path)
    async with listening(home, sessions) as heard:
        await heard.hook(START)
        await heard.hook(END)
    assert not home.membership(SID).exists()
    assert sessions.live() == []


async def test_a_session_under_fritter_records_where_to_type_into_it_and_one_outside_records_nothing(
    tmp_path: Path, sessions: Sessions
) -> None:
    other = SessionId("0f1e2d3c-aaaa-bbbb-cccc-0000000000f0")
    async with listening(Home(tmp_path), sessions) as heard:
        await heard.hook(START, fritter="/tmp/fritter-abc.sock")
        await heard.hook({**START, "session_id": other}, pid=CLAUDE)
    assert {listing.session.membership.id: listing.session.membership.fritter for listing in sessions.live()} == {
        SID: Path("/tmp/fritter-abc.sock"),
        other: None,
    }


async def test_each_hook_heard_is_one_event_saying_how_it_was_taken(tmp_path: Path) -> None:
    recorded: list[Entry] = []
    clock = VirtualClock()
    hold = 0.2
    registry = new_sessions(clock=clock, stop_hold=hold)
    async with listening(Home(tmp_path), registry, record=recorded.append) as heard:
        await heard.hook(START)
        await heard.hook({**COMMON, "hook_event_name": "Notification"})
        await heard.hook(PROMPT)
        # Nothing is waiting to be read: the Stop is decided as it is heard.
        await heard.hook(STOP)
        await heard.hook({**PROMPT, "prompt_id": "p2"})
        # A Stop for a turn whose prompt hands never heard waits for the transcript to say whose it is, read once a
        # status is; no record comes, so the hold passes once the test spends it.
        await registry.apply(StatusReported(SID, Report(Busy(), Stamp(1000)), at=registry.now()))
        held = asyncio.create_task(heard.hook({**STOP, "prompt_id": "p3"}))
        await clock.scheduled(clock.at + hold)
        clock.advance(hold)
        await held
    rejected = "rejected hook: hook event 'Notification' is not one hands handles; a session that loaded hands' hooks before hands stopped hooking it takes the current ones with /reload-plugins"
    assert hooks(recorded) == [
        ("ok", None, {"hook": "SessionStart"}),
        ("failed", rejected, {"hook": "Notification"}),
        ("ok", None, {"hook": "UserPromptSubmit"}),
        ("ok", None, {"hook": "Stop", "stop": "decided"}),
        ("ok", None, {"hook": "UserPromptSubmit"}),
        ("ok", None, {"hook": "Stop", "stop": "let go"}),
    ]
    [let_go] = [entry for entry in recorded if isinstance(entry, WideEvent) and entry.facts.get("stop") == "let go"]
    # The event lasts as long as the Stop was held: the whole hold.
    assert let_go.duration_ms == hold * 1000
    assert let_go.facts["session"] == SID


class _ListeningPermission(Protocol):
    def ask(self, payload: Mapping[str, object]) -> Awaitable[Waiting]: ...

    def kill(self, waiting: Waiting) -> Awaitable[None]: ...


@pytest.mark.parametrize("hold_before_admission", [True, False], ids=["before admission", "ordered comparison"])
async def test_a_spooled_stop_can_time_out_before_reading_without_the_next_prompt_overtaking_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hold_before_admission: bool,
) -> None:
    clock = VirtualClock()
    loop = asyncio.get_running_loop()
    started: asyncio.Future[None] = loop.create_future()
    unblock: asyncio.Future[None] = loop.create_future()
    next_hook: asyncio.Future[None] = loop.create_future()
    checkpoint: asyncio.Future[None] = loop.create_future()
    final_offset = None
    hold = False
    record: list[Entry] = []

    def saved(spool: Path, session: str, position: Position) -> None:
        write_position(spool, session, position)
        if session == SID and position.offset == final_offset:
            _ = loop.call_soon_threadsafe(checkpoint.set_result, None)

    monkeypatch.setattr(spool_reader, "write_position", saved)

    class HeldReader(Reader):
        @override
        async def hooked(
            self, hook: Hook, *, after_stop: Callable[[], Awaitable[None]] | None = None,
        ) -> StopHeld | None:
            if hook.name == ("MessageDisplay" if hold_before_admission else "UserPromptSubmit") and hold:
                next_hook.set_result(None)
            reader = cast(HookReader, super())
            return await reader.hooked(hook, after_stop=after_stop)

        @override
        async def read(self) -> None:
            if hold and hold_before_admission and not started.done():
                started.set_result(None)
                await unblock
            await super().read()

    class HeldChanges(NoChanges):
        @override
        async def compare(self, session: SessionId, again: bool) -> None:
            if not hold_before_admission:
                started.set_result(None)
                await unblock

    sessions = new_sessions(clock=clock, stop_hold=0.2, record=record.append, changes=HeldChanges())
    async with listening(Home(tmp_path), sessions, reader=HeldReader, record=record.append) as heard:
        await heard.hook(START)
        await heard.hook({**PROMPT, "permission_mode": "default"})
        spool_file = heard.home.spool / f"{SID}.jsonl"
        before_stop = spool_file.stat().st_size
        hold = True
        stop = asyncio.create_task(heard.hook({**STOP, "permission_mode": "default"}))
        try:
            await started
            await clock.scheduled(0.2)
            clock.advance(0.2)
            await stop
            assert not unblock.done()
            assert hooks(record)[-1][2] == {"hook": "Stop", "stop": "let go"}

            permissions: _ListeningPermission = heard
            before_next = await permissions.ask({**ASK, "prompt_id": "p1", "permission_mode": "default"})
            assert read_position(heard.home.spool, SID).offset <= before_stop
            await permissions.kill(before_next)

            display = {**COMMON, "hook_event_name": "MessageDisplay", "prompt_id": "next", "delta": "now"}
            prompt = {**PROMPT, "prompt_id": "next", "prompt": "next", "permission_mode": "default"}
            for record_to_spool in ((display, prompt) if hold_before_admission else (prompt, display)):
                _ = spool(heard.home, record_to_spool)
            await next_hook
            permission = await permissions.ask({**ASK, "prompt_id": "next", "permission_mode": "default"})
            await settled()
            assert not unblock.done()
            assert [facts["hook"] for _, _, facts in hooks(record)] == [
                "SessionStart", "UserPromptSubmit", "Stop", "PermissionRequest", "unheard", "PermissionRequest",
            ]
            live = sessions.live_session(SID)
            assert live is not None and live.dialogs
            if hold_before_admission:
                assert live.turn == Opened(PromptId("p1"))
            await permissions.kill(permission)
            assert read_position(heard.home.spool, SID).offset <= before_stop
            final_offset = spool_file.stat().st_size
        finally:
            unblock.set_result(None)
        await heard.until(lambda: len(hooks(record)) == 9 and any(
            isinstance(entry, WideEvent) and entry.event == "hook.stop.naming" for entry in record
        ))
        consecutive = ["MessageDisplay", "UserPromptSubmit"] if hold_before_admission else ["UserPromptSubmit", "MessageDisplay"]
        assert [facts["hook"] for _, _, facts in hooks(record)] == [
            "SessionStart", "UserPromptSubmit", "Stop", "PermissionRequest", "unheard", "PermissionRequest", "unheard",
            *consecutive,
        ]
        await checkpoint
        assert read_position(heard.home.spool, SID).offset == final_offset
        applied = [
            entry.facts["applied"] for entry in record
            if isinstance(entry, WideEvent) and isinstance(entry.facts.get("applied"), (Stopped, Prompted))
        ]
        before, ended, after = applied
        assert isinstance(before, Prompted) and before.prompt == "p1"
        assert isinstance(ended, Stopped) and (ended.request is None) == hold_before_admission
        assert isinstance(after, Prompted) and after.prompt == "next"
        [named] = [entry for entry in record if isinstance(entry, WideEvent) and entry.event == "hook.stop.naming"]
        assert named.facts["unnamed"] == SID
        story = await sessions.story()
        assert story == Summarise(SID, PromptId("p1"), ToldByStop("done"), ids=frozenset({PromptId("p1")}))


async def test_a_later_stop_finishing_does_not_erase_an_earlier_still_pending_receipt() -> None:
    clock = VirtualClock()
    loop = asyncio.get_running_loop()
    entered: asyncio.Future[None] = loop.create_future()
    unblock: asyncio.Future[None] = loop.create_future()

    class HeldComparison(NoChanges):
        @override
        async def compare(self, session: SessionId, again: bool) -> None:
            if not entered.done():
                entered.set_result(None)
            await unblock

    sessions = new_sessions(clock=clock, stop_hold=0.2, changes=HeldComparison())
    reader = Reader(sessions, Tails(sessions), sessions.apply)
    hooks_reader: HookReader = reader
    await sessions.apply(Joined(MEMBER, "startup"))
    await sessions.apply(Prompted(SID, clock.now(), None, PromptId("p1"), "first"))

    def stop(prompt: str) -> Awaitable[StopHeld | None]:
        return hooks_reader.hooked(Hook(
            "Stop", SID, None, Stopped(SID, "done", None, PromptId(prompt), False, sessions.stamp(), RequestId(prompt)),
        ))

    first = asyncio.ensure_future(stop("p1"))
    try:
        await entered
        clock.advance(0.2)
        assert await first == "let go"
        [earlier] = reader.pending_stops(SID)

        # A queued turn starts. The next Stop names a different, not-yet-read prompt, so its only effect is an audit.
        _ = sessions.apply(StatusReported(SID, Report(Busy(), Stamp(1000)), clock.now()))
        _ = sessions.apply(Taken(SID, PromptId("p2"), Stamp(1001), clock.now()))
        later = asyncio.ensure_future(stop("unread"))
        await clock.scheduled(clock.now() + 0.2)
        clock.advance(0.2)
        assert await later == "let go"
        await settled()
        assert reader.pending_stops(SID) == (earlier,)
    finally:
        unblock.set_result(None)
    await earlier


async def test_a_line_a_killed_hook_left_torn_is_said_and_passed_and_every_record_after_it_heard(
    tmp_path: Path, sessions: Sessions
) -> None:
    home = Home(tmp_path)
    recorded: list[Entry] = []
    async with listening(home, sessions, record=recorded.append) as heard:
        await heard.hook(START)
        # A hook killed partway through its append leaves a line with no end; the next record begins on a line of its
        # own, as the script writes each.
        with (home.spool / f"{SID}.jsonl").open("a") as events:
            _ = events.write('{"pid": 4242, "hook": {"session_id"')
        _ = spool(home, PROMPT)
        await heard.until(lambda: heard.heard() >= 3)
    assert [listing.session.turn for listing in sessions.live()] == [Opened(PromptId("p1"))]
    [(outcome, error, _facts)] = [each for each in hooks(recorded) if each[0] == "failed"]
    assert outcome == "failed"
    assert error is not None
    assert error.startswith(f"a line of {home.spool / SID}.jsonl is no record, and is passed")


async def test_what_the_spool_held_as_hands_started_is_kept_and_never_told(tmp_path: Path, sessions: Sessions) -> None:
    """A session that started, prompted and finished a turn while hands was stopped is listed once hands starts, and
    its turn is not told as news."""
    home = Home(tmp_path)
    for hook in (START, PROMPT, STOP):
        _ = spool(home, hook)
    async with listening(home, sessions) as heard:
        assert read_membership(home, SID) == MEMBER
        assert heard.heard() == 0
        await sweep(running(), home, sessions, frozenset())
        # Attached as a session already running, at no turn hands heard: its turn was never applied, so never told.
        [listing] = sessions.live()
        assert (listing.session.membership, listing.session.turn) == (MEMBER, Told())
        # What comes after is heard.
        await heard.hook({**PROMPT, "prompt_id": "p2"})
    assert [listing.session.turn for listing in sessions.live()] == [Opened(PromptId("p2"))]


async def test_a_restarted_hands_reads_on_from_where_it_left_off(tmp_path: Path, sessions: Sessions) -> None:
    home = Home(tmp_path)
    async with listening(home, sessions) as heard:
        await heard.hook(START)
        await heard.hook(PROMPT)
    # Written while hands was down: past, folded in; the session ended, so its file goes.
    _ = spool(home, END)
    again = new_sessions(clock=VirtualClock())
    async with listening(home, again) as heard:
        assert heard.heard() == 0
        assert not home.membership(SID).exists()


async def test_a_permission_request_from_before_hands_started_is_left_to_its_dialog(
    tmp_path: Path, sessions: Sessions
) -> None:
    home = Home(tmp_path)
    _ = spool(home, START)
    waiting = spool(home, ASK)
    assert waiting is not None
    async with listening(home, sessions):
        # Its hook prints nothing, so the dialog that has stood alone since stands.
        assert await waiting.printed() == ""
        assert [listing.session.dialogs for listing in sessions.live()] == []


async def test_a_permission_request_hands_cannot_take_is_let_go_as_it_is_heard(
    tmp_path: Path, sessions: Sessions
) -> None:
    home = Home(tmp_path)
    recorded: list[Entry] = []
    async with listening(home, sessions, record=recorded.append) as heard:
        # A payload whose session id hands would refuse, which the script spools apart, its FIFO beside it.
        waiting = await heard.hook({**ASK, "session_id": "has_underscore"})
        assert waiting is not None
        # Its hook prints nothing, so its dialog stands, as for a request from before hands started.
        assert await waiting.printed() == ""
    [event] = [entry for entry in recorded if isinstance(entry, WideEvent) and entry.event == "hook"]
    assert (event.outcome, event.facts["let_go"]) == ("failed", True)
    assert sessions.live() == []


async def test_a_second_hands_hearing_the_same_spool_is_refused(tmp_path: Path, sessions: Sessions) -> None:
    home = Home(tmp_path)
    async with listening(home, sessions):
        with pytest.raises(SpoolHeard):
            async with listening(home, new_sessions(clock=VirtualClock())):
                pass


def gate_taking(monkeypatch: pytest.MonkeyPatch) -> asyncio.Event:
    """Set as hands begins to wait for the asking lock, under which it takes the hearing lock."""
    waiting = asyncio.Event()
    take = hearing_module._taken

    async def gated(lock: Path) -> int:
        waiting.set()
        return await take(lock)

    monkeypatch.setattr(hearing_module, "_taken", gated)
    return waiting


@dataclass
class HookAsking:
    """A PermissionRequest hook's moment of asking, as its script takes it: the asking lock, and under it the hearing
    lock, which its `lockf -t 0` takes."""

    held: list[int]

    @classmethod
    def taken(cls, home: Home) -> "HookAsking":
        home.spool.mkdir(parents=True)
        held: list[int] = []
        for name in (ASKING, HEARING):
            descriptor = os.open(home.spool / name, os.O_RDWR | os.O_CREAT, 0o600)
            fcntl.flock(descriptor, fcntl.LOCK_EX)
            held.append(descriptor)
        return cls(held)

    def done(self) -> None:
        for descriptor in reversed(self.held):
            os.close(descriptor)


async def test_a_hands_ended_while_it_waits_out_a_hook_s_asking_lets_the_asking_lock_go(
    tmp_path: Path, sessions: Sessions, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = Home(tmp_path)
    waiting = gate_taking(monkeypatch)
    asking = HookAsking.taken(home)
    following = hear(home, heard_by(home, sessions))
    await waiting.wait()
    # Ended twice over as it waits, as a second interrupt at shutdown does.
    _ = following.task.cancel()
    _ = following.task.cancel()
    _ = await asyncio.gather(following.task, return_exceptions=True)
    assert following.task.cancelled()
    asking.done()
    # The asking lock, taken after its hands had ended, is let go: another hands hears the spool.
    async with listening(home, new_sessions(clock=VirtualClock())):
        pass


async def test_a_hands_starting_while_a_hook_asks_whether_one_hears_waits_out_the_asking(
    tmp_path: Path, sessions: Sessions, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = Home(tmp_path)
    waiting = gate_taking(monkeypatch)
    asking = HookAsking.taken(home)
    heard = asyncio.Event()

    async def hearing() -> None:
        async with listening(home, sessions):
            heard.set()

    started = asyncio.create_task(hearing())
    await waiting.wait()
    assert not heard.is_set()
    asking.done()
    await started
    assert heard.is_set()


def held_elsewhere(path: Path) -> bool:
    """Whether another open of the file holds its exclusive lock: whether a hook asking now would wait."""
    descriptor = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    else:
        return False
    finally:
        os.close(descriptor)


async def test_no_hook_can_ask_a_hands_until_what_the_spool_held_is_folded_so_every_request_after_is_heard_live(
    tmp_path: Path, sessions: Sessions, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = Home(tmp_path)
    _ = spool(home, START)
    folding, folded = asyncio.Event(), asyncio.Event()
    fold = hearing_module.catch_up

    async def gated(spool: Path, past: Callable[[Read, float], None]) -> dict[Path, Position]:
        folding.set()
        await folded.wait()
        return await fold(spool, past)

    monkeypatch.setattr(hearing_module, "catch_up", gated)
    async with asyncio.TaskGroup() as group:
        _ = group.create_task(_listened(home, sessions))
        await folding.wait()
        # A hook asking as hands folds what the spool held waits, so its request cannot be folded as past.
        assert held_elsewhere(home.spool / ASKING)
        folded.set()


async def _listened(home: Home, sessions: Sessions) -> None:
    async with listening(home, sessions) as heard:
        # Caught up: a hook asks now, and finds this hands.
        assert not held_elsewhere(home.spool / ASKING)
        waiting = await heard.hook(ASK)
        assert waiting is not None
        [listing] = sessions.live()
        assert listing.session.dialogs


async def test_a_hook_a_hands_that_died_left_waiting_is_let_go_as_the_next_one_begins(
    tmp_path: Path, sessions: Sessions
) -> None:
    home = Home(tmp_path)
    _ = spool(home, START)
    waiting = spool(home, ASK)
    assert waiting is not None
    # The hands that died had read past its request, as one holding it for a voice answer has.
    found = (home.spool / f"{SID}.jsonl").stat()
    write_position(home.spool, SID, Position(found.st_size, (found.st_dev, found.st_ino)))
    recorded: list[Entry] = []
    async with listening(home, sessions, record=recorded.append):
        # Let go, its dialog standing.
        assert await waiting.printed() == ""
    [caught] = [entry for entry in recorded if isinstance(entry, WideEvent) and entry.event == "spool.caught_up"]
    assert dict(caught.counts) == {"records": 0, "torn": 0, "let_go": 1}


async def test_a_session_s_file_pruned_while_hands_hears_it_is_said(tmp_path: Path, sessions: Sessions) -> None:
    home = Home(tmp_path)
    recorded: list[Entry] = []
    pruned = asyncio.Event()

    def record(entry: Entry) -> None:
        recorded.append(entry)
        if isinstance(entry, WideEvent) and entry.event == "spool.pruned":
            pruned.set()

    async with listening(home, sessions, record=record) as heard:
        await heard.hook(START)
        (home.spool / f"{SID}.jsonl").unlink()
        await pruned.wait()
    [event] = [entry for entry in recorded if isinstance(entry, WideEvent) and entry.event == "spool.pruned"]
    assert event.facts["file"] == str(home.spool / f"{SID}.jsonl")


async def test_catching_up_is_one_event_counting_what_the_spool_held_what_of_it_was_torn_and_each_hook_let_go(
    tmp_path: Path, sessions: Sessions
) -> None:
    home = Home(tmp_path)
    _ = spool(home, START)
    # A hook killed partway through its append, while hands was down.
    with (home.spool / f"{SID}.jsonl").open("a") as events:
        _ = events.write('{"pid": 4242, "hook": {"session_id"')
    # A permission request still waiting on a hands that was down.
    waiting = spool(home, ASK)
    assert waiting is not None
    recorded: list[Entry] = []
    async with listening(home, sessions, record=recorded.append):
        pass
    [caught] = [entry for entry in recorded if isinstance(entry, WideEvent) and entry.event == "spool.caught_up"]
    # The torn line fails the event, which says it.
    assert (caught.outcome, dict(caught.counts), caught.facts["files"]) == (
        "failed",
        {"records": 3, "torn": 1, "let_go": 1},
        1,
    )


async def test_a_permission_request_whose_hook_has_gone_while_hands_was_down_is_passed(
    tmp_path: Path, sessions: Sessions
) -> None:
    home = Home(tmp_path)
    _ = spool(home, START)
    waiting = spool(home, ASK)
    assert waiting is not None
    waiting.kill()
    async with listening(home, sessions) as heard:
        assert heard.heard() == 0
    assert list(home.spool.glob("*.reply")) == []


async def test_a_finished_turn_has_its_session_named_and_the_name_is_left_for_the_next_prompt_to_give_once(
    tmp_path: Path,
) -> None:
    home = Home(tmp_path)
    names = Names(home.spool)
    recorded: list[Entry] = []
    registry = new_sessions(clock=VirtualClock(), names=names)
    async with listening(home, registry, names=names, record=recorded.append) as heard:
        await heard.hook(START)
        await heard.hook(PROMPT)
        await heard.hook(STOP)
        # The closing reply is what the name is judged from, with the transcript that holds the name it has now.
        finished = await names.next_finished()
        assert (finished.membership.id, finished.membership.transcript, finished.closing) == (
            SID,
            Path("/nowhere/t.jsonl"),
            "done",
        )
        names.rename(SID, "naming fix", Held(None, 0))
        through, against, offered = title(home.spool, SID).read_text().splitlines()
        assert (through, against, json.loads(offered)) == ("0", "null", NAMED)
        # The prompt's hook takes it, as the script moves it away and prints it, and its record says so.
        title(home.spool, SID).unlink()
        await heard.hook({**PROMPT, "prompt_id": "p2"}, title={"given": NAMED, "through": 0})
        assert names.pending(SID) is None
        await heard.hook({**PROMPT, "prompt_id": "p3"})
    prompts = [facts for _, _, facts in hooks(recorded) if facts["hook"] == "UserPromptSubmit"]
    assert prompts == [
        {"hook": "UserPromptSubmit"},
        {"hook": "UserPromptSubmit", "name": NameGiven("naming fix")},
        {"hook": "UserPromptSubmit"},
    ]


async def prompt_taking(heard_title: dict[str, object], transcript: Path, tmp_path: Path) -> tuple[Names, WideEvent]:
    """The prompt's event, its hook having taken a name hands left and done `heard_title` with it."""
    home = Home(tmp_path / "home")
    names = Names(home.spool)
    recorded: list[Entry] = []
    registry = new_sessions(clock=VirtualClock(), names=names)
    async with listening(home, registry, names=names, record=recorded.append) as heard:
        await heard.hook({**START, "transcript_path": str(transcript)})
        names.rename(SID, "naming fix", Held(None, 0))
        await heard.hook({**PROMPT, "transcript_path": str(transcript)}, title=heard_title)
    [prompt] = [
        entry
        for entry in recorded
        if isinstance(entry, WideEvent) and entry.event == "hook" and entry.facts["hook"] == "UserPromptSubmit"
    ]
    return names, prompt


async def test_a_name_the_prompt_held_back_over_a_rename_since_waits_no_more_and_says_the_name_set(
    tmp_path: Path,
) -> None:
    transcript = tmp_path / "t.jsonl"
    # The user gave the session a name with /rename after hands decided its own against the session having none.
    _ = transcript.write_text('{"type":"custom-title","customTitle":"my thing","sessionId":"s"}\n')
    names, prompt = await prompt_taking({"renamed": NAMED, "through": 0}, transcript, tmp_path)
    assert (prompt.outcome, prompt.facts["name"]) == ("ok", NameWithheld("naming fix", None, "my thing"))
    assert names.pending(SID) is None


@pytest.mark.parametrize("through", [0, None], ids=["counted", "uncounted"])
async def test_a_name_the_prompt_held_back_over_a_transcript_it_could_not_read_says_so(
    tmp_path: Path, through: int | None
) -> None:
    transcript = tmp_path / "t.jsonl"
    _ = transcript.write_text("")
    names, prompt = await prompt_taking({"unreadable": NAMED, "through": through}, transcript, tmp_path)
    assert (prompt.outcome, prompt.facts["name"]) == ("failed", NameUnread("naming fix", None))
    assert prompt.error is not None
    assert prompt.error.startswith(f"the prompt hook of session {SID} held 'naming fix' back, its transcript not")
    assert names.pending(SID) is None


async def test_a_name_decided_after_the_prompt_took_the_last_one_waits_on(tmp_path: Path) -> None:
    home = Home(tmp_path)
    names = Names(home.spool)
    registry = new_sessions(clock=VirtualClock(), names=names)
    async with listening(home, registry, names=names) as heard:
        await heard.hook(START)
        names.rename(SID, "naming fix", Held(None, 0))
        # The prompt's hook took "naming fix"; before its record is heard, hands decides it again, the transcript longer.
        names.rename(SID, "naming fix", Held(None, 40))
        await heard.hook(PROMPT, title={"given": NAMED, "through": 0})
        assert names.pending(SID) == Due("naming fix", None, 40)
        assert title(home.spool, SID).exists()


async def test_a_name_left_by_an_earlier_hands_is_taken_back_as_this_one_starts(tmp_path: Path) -> None:
    home = Home(tmp_path)
    Names(home.spool).rename(SID, "naming fix", Held(None, 0))
    async with listening(home, new_sessions(clock=VirtualClock())):
        assert not title(home.spool, SID).exists()


async def test_a_turn_that_closed_on_no_reply_is_not_named(tmp_path: Path) -> None:
    recorded: list[Entry] = []
    # A turn handed to the namer is one each Stop's event says no namer judged here.
    async with listening(Home(tmp_path), new_sessions(clock=VirtualClock()), record=recorded.append) as heard:
        await heard.hook(START)
        await heard.hook(PROMPT)
        await heard.hook(STOP)
        await heard.hook({**PROMPT, "prompt_id": "p2"})
        await heard.hook(
            {key: value for key, value in STOP.items() if key != "last_assistant_message"} | {"prompt_id": "p2"}
        )
    stops = [entry for entry in recorded if isinstance(entry, WideEvent) and entry.facts.get("hook") == "Stop"]
    assert ["unnamed" in stop.facts for stop in stops] == [True, False]


async def test_a_hook_a_hosts_agent_heard_and_cannot_pass_on_to_its_hub_says_so_on_its_event(tmp_path: Path) -> None:
    recorded: list[Entry] = []
    registry = new_sessions(clock=VirtualClock())
    async with listening(
        Home(tmp_path), registry, record=recorded.append, undelivered=lambda: "the hub is unreached"
    ) as heard:
        await heard.hook(START)
    [event] = [entry for entry in recorded if isinstance(entry, WideEvent) and entry.event == "hook"]
    assert event.facts["undelivered"] == "the hub is unreached"
    # Applied all the same: the next snapshot carries it.
    assert [listing.session.membership.id for listing in registry.live()] == [SID]
