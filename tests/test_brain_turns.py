"""The brain built of fakes, in the process and on a VirtualClock the test moves: how hands types a turn, matches what Claude
Code takes and tells to the turns it asked, and answers the hooks it posts, with no Claude Code running."""

import asyncio
import contextlib
import json
import os
import re
import shutil
import signal
import threading
from collections.abc import Awaitable, Callable, Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import cast, override

import pytest
from brains import dialogs, permissions, unasked
from claudescreen import ClaudeScreen
from conftest import events, laid_out, patiently, settled, taken
from fakechildren import FakeChildren
from fakelistener import FakeListener
from fixtures.fakemachine import UNMANAGED
from fixtures.pins import LAID_OUT
from terminalcontract import CHORD
from turns import (
    RECORDINGS,
    Line,
    Posted,
    Recording,
    StatusSet,
    Written,
    played,
    project_name,
    shifted,
    status_file,
    transcribed,
)

from hands.brain import pane, process
from hands.brain.configdir import Unstartable
from hands.brain.process import (
    BROKEN,
    EXIT_SECONDS,
    INTERRUPT_SECONDS,
    LET_GO,
    LOOK_SECONDS,
    NOBODY,
    SETTLE_SECONDS,
    STOPPED,
    SUBMIT,
    TAKE_SECONDS,
    UNREAD,
    UNVOICED,
    Asked,
    Bound,
    Brain,
    BrainAnswered,
    BrainEnding,
    BrainGone,
    BrainStopped,
    FritterEnded,
    FritterUnstarted,
    HungUp,
    KilledByHands,
    NeverRan,
    NoStatus,
    StoppedByHands,
    Unfinished,
    Unkilled,
    Unreadable,
    Untaken,
    _Turn,
    brain_ended,
    brain_ending,
)
from hands.brain.session import BrainSession
from hands.core.effects import (
    Allow,
    Deny,
    HookReply,
    Submitted,
    Summarise,
    ToldByRecord,
    ToldByStop,
    TurnEnding,
)
from hands.core.events import (
    Abandoned,
    Dequeued,
    Ending,
    Interrupted,
    Located,
    Prompted,
    StatusReported,
    Stopped,
    UnknownSource,
    Unqueued,
)
from hands.core.runningon import NoReport, RunningOn
from hands.core.session import (
    DenyAndInterrupt,
    Keystroke,
    Membership,
    Permission,
    PromptId,
    RequestId,
    Runnable,
    Session,
    SessionId,
)
from hands.core.status import Busy, Idle, Report, Stamp
from hands.core.stopfailure import LoginExpired, StopFailed
from hands.core.trace import Span
from hands.core.wire import MainTurn, Sent
from hands.daemon import readiness
from hands.sessions import heartbeat, statusfile
from hands.sessions.audit import Entry, LoginReported, Record
from hands.sessions.delta import Changes, NoChanges
from hands.sessions.files import Unread
from hands.sessions.home import Home
from hands.sessions.hookconfig import BRAIN_HOOKS
from hands.sessions.hooks import Hook, PermissionHook, hook_output
from hands.sessions.payload import Rejected
from hands.sessions.reader import Reader
from hands.sessions.registry import StopHeld
from hands.sessions.terminals import Untyped
from hands.sessions.tmux import tmux_key
from hands.sessions.waitstatus import Exited, Signalled
from hands.sessions.wide import WideEvent, begun, here, unit
from hands.virtualclock import VirtualClock

# [LAW:no-silent-failure] an error hands logs that a test does not take fails it (`errors`).
pytestmark = pytest.mark.usefixtures("errors")


async def until(check: Callable[[], bool]) -> None:
    """Until `check` holds: what a brain built of fakes does next it does in the loop's turns, so a wait that stalls is the failure."""
    await patiently(check, lambda: None)


# A line of the conversation the brain's screen draws above its prompt, as Claude Code's does.
DRAWN = "a line only the brain's screen holds"


def _carrying(drawn: str, recorded: Sequence[Entry], *said: str) -> list[str]:
    """What the brain said or recorded that carries `drawn`, text only its screen showed: hands acts on the screen and
    says none of it, since it cannot tell what that text is."""
    return [each for each in [*said, *map(repr, recorded)] if drawn in each]


async def test_words_typed_again_after_the_input_was_emptied_are_emptied_too_and_counted_with_the_first() -> None:
    recorded: list[Entry] = []
    clock = VirtualClock()
    brain, keys = _built(clock, recorded.append)
    keys.claude_code.type("a person's words")
    # A person types again as the first pass ends, so the next look finds words once more.
    again: list[str] = []

    def typed_again() -> None:
        if not again:
            again.append("more words")
            keys.claude_code.type("more words")

    keys.before["ctrl_h"] = typed_again
    asking = asyncio.ensure_future(brain.ask("and now?", unasked))
    for _ in range(3):
        await passed(clock, SETTLE_SECONDS)
    await until(lambda: len(keys.pressed) == 9)
    clock.advance_to(TAKE_SECONDS)
    with pytest.raises(Untaken):
        await asking
    assert [key.strip() for key in keys.pressed] == [*["ctrl_e", "ctrl_u", "ctrl_k", "ctrl_h"] * 2, "and now?"]
    await until(lambda: len(events(recorded, "brain.turn")) == 1)
    [turn] = events(recorded, "brain.turn")
    assert turn.facts["emptied"] == 2


async def test_a_turn_whose_screen_never_shows_the_prompt_is_untaken_saying_its_last_look_found_none_with_nothing_typed() -> (
    None
):
    recorded: list[Entry] = []
    clock = VirtualClock()
    brain, keys = _built(clock, recorded.append)
    keys.claude_code.at_dialog()
    asking = asyncio.ensure_future(brain.ask("and now?", unasked))
    # Each look that sees the dialog waits a look's pause, so four pauses waited out are four looks.
    for _ in range(4):
        await passed(clock, LOOK_SECONDS)
    clock.advance_to(TAKE_SECONDS)
    with pytest.raises(Untaken) as untaken:
        await asking
    assert (
        str(untaken.value)
        == f"the brain was typed no turn in {TAKE_SECONDS:g}s: the last look at its screen found no prompt input; if it is on one of Claude Code's first screens, `hands login` answers them"
    )
    assert keys.pressed == []
    await until(lambda: len(events(recorded, "brain.turn")) == 1)
    [turn] = events(recorded, "brain.turn")
    assert (turn.facts["untaken"], turn.facts["pasted"]) == ("no_input", False)
    assert _carrying(DRAWN, recorded, str(untaken.value)) == []


async def test_words_left_in_the_input_while_claude_code_runs_its_own_turn_are_deleted_before_a_turn_is_pasted_and_that_turn_runs_on() -> (
    None
):
    recorded: list[Entry] = []
    clock = VirtualClock()
    brain, keys = _built(clock, recorded.append)
    # Claude Code runs a turn it opened itself, and words are left in its input, drawn plain.
    _took(brain, "n1", NOTICE)
    keys.claude_code.type("a person's words")
    asking = asyncio.ensure_future(brain.ask("and now?", unasked))
    # Seen drafted, emptied, then seen empty and settled: the turn is pasted, and the take runs out on it.
    await passed(clock, SETTLE_SECONDS)
    await passed(clock, SETTLE_SECONDS)
    await until(lambda: len(keys.pressed) == 5)
    clock.advance_to(TAKE_SECONDS)
    with pytest.raises(Untaken) as untaken:
        await asking
    assert [key.strip() for key in keys.pressed] == ["ctrl_e", "ctrl_u", "ctrl_k", "ctrl_h", "and now?"]
    assert len(brain._claude_turns.opened_itself) == 1
    await until(lambda: len(events(recorded, "brain.turn")) == 1)
    [turn] = events(recorded, "brain.turn")
    # The one row of words emptied is counted, and the words are the screen's: no event or error carries them.
    assert (turn.facts["emptied"], turn.facts["untaken"], turn.facts["pasted"]) == (1, "empty", True)
    assert (
        str(untaken.value)
        == f"the brain did not take the turn typed into it in {TAKE_SECONDS:g}s; a look then found its prompt empty"
    )
    assert _carrying("a person's words", recorded, str(untaken.value)) == []


async def test_a_turn_whose_input_keeps_its_words_is_untaken_saying_its_prompt_held_words_and_never_pasted() -> None:
    recorded: list[Entry] = []
    clock = VirtualClock()
    brain, keys = _built(clock, recorded.append)
    keys.claude_code.type("a person's words")
    # An input the brain's keys do not reach: they are pressed, and the words stay.
    keys.reaches = False
    asking = asyncio.ensure_future(brain.ask("and now?", unasked))
    # Each look sees the words, settles, and empties them; the screen still shows them, so the next look sees them again.
    for _ in range(3):
        await passed(clock, SETTLE_SECONDS)
    clock.advance_to(TAKE_SECONDS)
    with pytest.raises(Untaken) as untaken:
        await asking
    assert (
        str(untaken.value)
        == f"the brain was typed no turn in {TAKE_SECONDS:g}s: the last look at its screen found its prompt holding words"
    )
    assert not any("and now?" in key for key in keys.pressed)
    assert "escape" not in keys.pressed
    assert "ctrl_c" not in keys.pressed
    await until(lambda: len(events(recorded, "brain.turn")) == 1)
    [turn] = events(recorded, "brain.turn")
    assert (turn.facts["untaken"], turn.facts["pasted"]) == ("words", False)
    assert _carrying("a person's words", recorded, str(untaken.value)) == []


async def test_a_look_that_settles_as_the_take_runs_out_is_the_reason_and_nothing_is_typed() -> None:
    recorded: list[Entry] = []
    clock = VirtualClock()
    brain, keys = _built(clock, recorded.append)
    asking = asyncio.ensure_future(brain.ask("and now?", unasked))
    # The first capture finds the prompt, and the take runs out as the second confirms it.
    await clock.sleeping(SETTLE_SECONDS)
    clock.advance_to(TAKE_SECONDS)
    with pytest.raises(Untaken) as untaken:
        await asking
    assert (
        str(untaken.value)
        == f"the brain was typed no turn in {TAKE_SECONDS:g}s: the last look at its screen found its prompt empty"
    )
    assert keys.pressed == []
    await until(lambda: len(events(recorded, "brain.turn")) == 1)
    [turn] = events(recorded, "brain.turn")
    assert (turn.facts["untaken"], turn.facts["pasted"]) == ("empty", False)


async def test_a_prompt_in_bash_mode_is_never_typed_into_and_the_turn_is_untaken_saying_so_never_sending_the_user_to_log_in() -> (
    None
):
    recorded: list[Entry] = []
    clock = VirtualClock()
    brain, keys = _built(clock, recorded.append)
    # A person typed `!` at the brain's prompt: a turn pasted would run as a shell command.
    keys.drawn = "\n".join(["─" * 40, "!\u00a0", "─" * 40])
    asking = asyncio.ensure_future(brain.ask("and now?", unasked))
    await passed(clock, LOOK_SECONDS)
    clock.advance_to(TAKE_SECONDS)
    with pytest.raises(Untaken) as untaken:
        await asking
    assert (
        str(untaken.value)
        == f"the brain was typed no turn in {TAKE_SECONDS:g}s: the last look at its screen found its prompt in bash mode"
    )
    assert keys.pressed == []
    await until(lambda: len(events(recorded, "brain.turn")) == 1)
    [turn] = events(recorded, "brain.turn")
    assert (turn.facts["untaken"], turn.facts["pasted"]) == ("bash_mode", False)


async def test_a_look_whose_second_capture_finds_a_dialog_drawn_since_found_no_prompt_input_not_one_being_drawn() -> (
    None
):
    recorded: list[Entry] = []
    clock = VirtualClock()
    brain, keys = _built(clock, recorded.append)
    asking = asyncio.ensure_future(brain.ask("and now?", unasked))
    # The first capture finds the prompt empty; a dialog is drawn before the second, as the take runs out.
    await clock.sleeping(SETTLE_SECONDS)
    keys.claude_code.at_dialog()
    clock.advance_to(TAKE_SECONDS)
    with pytest.raises(Untaken) as untaken:
        await asking
    assert (
        str(untaken.value)
        == f"the brain was typed no turn in {TAKE_SECONDS:g}s: the last look at its screen found no prompt input; if it is on one of Claude Code's first screens, `hands login` answers them"
    )
    assert keys.pressed == []
    await until(lambda: len(events(recorded, "brain.turn")) == 1)
    [turn] = events(recorded, "brain.turn")
    assert (turn.facts["untaken"], turn.facts["pasted"]) == ("no_input", False)


async def test_a_turn_a_dialog_takes_after_its_paste_is_untaken_saying_it_found_no_prompt_input_and_never_sends_the_user_to_log_in() -> (
    None
):
    recorded: list[Entry] = []
    clock = VirtualClock()
    brain, keys = _built(clock, recorded.append)
    asking = asyncio.ensure_future(brain.ask("and now?", unasked))
    await passed(clock, SETTLE_SECONDS)
    await until(lambda: len(keys.pressed) == 1)
    # A dialog drawn as the paste went in, as a tool's permission question is.
    keys.claude_code.at_dialog()
    clock.advance_to(TAKE_SECONDS)
    with pytest.raises(Untaken) as untaken:
        await asking
    assert (
        str(untaken.value)
        == f"the brain did not take the turn typed into it in {TAKE_SECONDS:g}s; a look then found no prompt input"
    )
    await until(lambda: len(events(recorded, "brain.turn")) == 1)
    [turn] = events(recorded, "brain.turn")
    assert (turn.facts["untaken"], turn.facts["pasted"]) == ("no_input", True)
    assert _carrying(DRAWN, recorded, str(untaken.value)) == []


async def test_a_turn_not_taken_on_a_screen_that_then_cannot_be_read_says_why_it_could_not_be_read() -> None:
    recorded: list[Entry] = []
    clock = VirtualClock()
    brain, keys = _built(clock, recorded.append)
    asking = asyncio.ensure_future(brain.ask("and now?", unasked))
    await passed(clock, SETTLE_SECONDS)
    await until(lambda: len(keys.pressed) == 1)
    keys.unreadable = BrainGone("the brain's pane is gone")
    clock.advance_to(TAKE_SECONDS)
    with pytest.raises(Untaken) as untaken:
        await asking
    assert (
        str(untaken.value)
        == f"the brain did not take the turn typed into it in {TAKE_SECONDS:g}s; a look then found nothing, as the brain's pane is gone"
    )
    await until(lambda: len(events(recorded, "brain.turn")) == 1)
    [turn] = events(recorded, "brain.turn")
    assert (turn.facts["untaken"], turn.facts["pasted"]) == ("unread", True)


def _launch(clock: VirtualClock) -> Span:
    """A launch of the brain's, which what the brain does that no turn asked for is a part of."""
    with unit("brain.launch", lambda _entry: None, begun(clock)):
        return here()


# A brain's Claude Code read as a running brain's is (`read_every`), on a period finer than any step a test moves the clock
# by, so each step passes a read.
READ = 0.01
_read_every_hundredth = process.read_every(READ)


async def _unread(_reader: Reader) -> None:
    """A brain's Claude Code read only as its test reads it: its own reading reads nothing until the brain is stopped."""
    await asyncio.Event().wait()


# The brain's reader with one step of it faulted, each the reader `start` gives a brain but for that step: a test builds its
# brain with one (`_built`'s `reader`), so the brain under test is the one hands runs.


class _UnreadReader(Reader):
    """Its every read of Claude Code through now fails, as a transcript gone from under it does."""

    @override
    async def read(self) -> None:
        raise OSError("the transcript went")


class _UnholdingReader(Reader):
    """Its model never holds a permission request it is asked to."""

    @override
    def asked(
        self, hook: PermissionHook, *, delivered: "asyncio.Future[bool] | None" = None
    ) -> "asyncio.Future[HookReply]":
        raise RuntimeError("the model is gone")


class _UnhearingReader(Reader):
    """Its model hears no hook it is given."""

    @override
    async def hooked(self, hook: Hook, *, after_stop: Callable[[], Awaitable[None]] | None = None) -> StopHeld | None:
        raise RuntimeError("the model broke")


def _heard_late(clock: VirtualClock) -> type[Reader]:
    """A reader under which every hook is heard a second past the bound hands has to answer it in, counted from the hook's
    arrival: how long the hook took, as `_ordered` reads it, whatever point of its hearing the clock moved at."""

    class Late(Reader):
        @override
        async def hooked(self, hook: Hook, *, after_stop: Callable[[], Awaitable[None]] | None = None) -> StopHeld | None:
            arrived = clock.at
            held = await super().hooked(hook, after_stop=after_stop)
            clock.advance_to(max(clock.at, arrived + TAKE_SECONDS + 1))
            return held

    return Late


def _watched(held: list[Session | None]) -> type[Reader]:
    """A reader that keeps, in `held`, the brain's session as its model holds it as each of its reads through now begins."""

    class Watched(Reader):
        @override
        async def read(self) -> None:
            held.append(self._sessions.live_session(SessionId(SESSION)))
            await super().read()

    return Watched


class _ComparedOnGate(NoChanges):
    """Reads no repository, and compares a turn told only once `gate` is set: every Summarise is decided after its
    Compare, on its session's one chain (reducer `_summarised`), so the telling, and all the model decided after it, wait
    with it."""

    def __init__(self, gate: asyncio.Event) -> None:
        self._gate = gate

    @override
    async def compare(self, session: SessionId, again: bool) -> None:
        await self._gate.wait()


# The brain's Claude Code, as `_built` builds it: its session, its pid, the directory it works in, and its config directory.
SESSION, PID, CWD, CONFIG = "b1", 4242, "/brain/cwd", Path("/brain")
# The process of the pane the brain runs in.
PANE_PID = 4240


def _transcript(config_dir: Path, session: str = SESSION) -> Path:
    """The transcript of `session`, the brain's unless it says otherwise, where its Claude Code keeps it under `config_dir`."""
    return config_dir / "projects" / project_name(CWD) / f"{session}.jsonl"


TRANSCRIPT = str(_transcript(CONFIG))


def _envelope(config_dir: Path = CONFIG) -> dict[str, str]:
    """What Claude Code fills each hook of the brain's session with."""
    return {
        "session_id": SESSION,
        "transcript_path": str(_transcript(config_dir)),
        "cwd": CWD,
        "permission_mode": "default",
    }


# What the brain's model reads of the repository its turns ran in, unless a test gates it: nothing.
_NO_CHANGES = NoChanges()


def _built(
    clock: VirtualClock,
    record: Record = lambda _entry: None,
    *,
    listener: FakeListener | None = None,
    sockets: Path = Path("/brain/sockets"),
    config_dir: Path = CONFIG,
    launched: Span | None = None,
    changes: Changes = _NO_CHANGES,
    reader: type[Reader] = Reader,
    reading: Callable[[Reader], Awaitable[None]] = _unread,
) -> tuple[Brain, "_Keys"]:
    """A brain built as `start` builds it, of fakes: its terminal and typist the test's, fritter 4241 wrapping Claude
    Code PID in session SESSION, working in CWD; its model reading `changes` of its turns' repository, and read by
    `reader`, `start`'s own unless a test faults it; read as `reading` reads it, on `clock`, which only the test moves."""
    keys = _Keys()
    # What the brain lets go of as it stops beside its terminal: a listener and a socket dir the test can see go.
    taken = contextlib.AsyncExitStack()
    taken.push_async_callback((FakeListener() if listener is None else listener).close)
    taken.callback(shutil.rmtree, sockets)
    brain = Brain(
        keys,
        4241,
        BrainSession(SessionId(SESSION)),
        keys,
        taken,
        config_dir,
        Path(CWD),
        record,
        _launch(clock) if launched is None else launched,
        clock,
        changes,
        reader,
        reading,
    )
    return brain, keys


# An MCP server's elicitation declined, as Claude Code is answered.
DECLINE = {"hookSpecificOutput": {"hookEventName": "Elicitation", "action": "decline"}}


async def test_a_dialog_between_turns_or_with_a_body_that_does_not_parse_is_answered_no_and_said() -> None:
    recorded: list[Entry] = []
    clock = VirtualClock()
    with unit("brain.launch", recorded.append, begun(clock)):
        launched = here()
    brain = _owning(clock, recorded.append, launched)
    assert await brain.posted("Elicitation", b"not json") == DECLINE
    assert await brain.posted("PermissionRequest", b"not json") == hook_output(Deny(UNREAD))
    # An MCP server asking while it connects, and a permission with no turn in flight to ask the user in: no prompt id.
    elicited = {
        "hook_event_name": "Elicitation",
        "session_id": SESSION,
        "mcp_server_name": "probe",
        "message": "Which?",
    }
    assert await brain.posted("Elicitation", json.dumps(elicited).encode()) == DECLINE
    permission = {
        "hook_event_name": "PermissionRequest",
        **_envelope(),
        "tool_name": "Write",
        "tool_input": {"file_path": "/tmp/x"},
    }
    assert await brain.posted("PermissionRequest", json.dumps(permission).encode()) == hook_output(Deny(NOBODY))
    # A dialog of questions is never put to the user by voice, in a turn or not: the brain is told to ask in words.
    questions: dict[str, object] = {**permission, "tool_name": "AskUserQuestion", "tool_input": {"questions": []}}
    assert await brain.posted("PermissionRequest", json.dumps(questions).encode()) == hook_output(Deny(UNVOICED))
    # Each is one event, a part of the brain's launch, the unreadable ones failed saying so.
    unread, elicited_event = events(recorded, "brain.elicitation")
    assert unread.outcome == "failed"
    assert unread.error is not None
    assert unread.error.startswith("hands could not read the Elicitation hook")
    assert (elicited_event.outcome, elicited_event.facts) == ("ok", {"prompt": None, "server": "probe"})
    unreadable, *read = events(recorded, "brain.permission")
    assert unreadable.outcome == "failed"
    assert unreadable.error is not None
    assert unreadable.error.startswith("hands could not read the permission request")
    assert permissions(read) == [(None, "Write", Deny(NOBODY)), (None, "AskUserQuestion", Deny(UNVOICED))]
    assert {
        event.parent_id for event in events(recorded, "brain.permission") + events(recorded, "brain.elicitation")
    } == {launched.span_id}


async def test_a_hook_with_a_field_that_does_not_parse_is_passed_over_and_hooks_are_still_heard(
    errors: list[str],
) -> None:
    recorded: list[Entry] = []
    brain = _owning(VirtualClock(), recorded.append)
    # A prompt id that is not text names no turn: the hook is one event and passed over, never raised out of the loop that hears hooks.
    failed = {"hook_event_name": "StopFailure", **_envelope(), "prompt_id": {"id": "p1"}, "error": "unknown"}
    assert await brain.posted("StopFailure", json.dumps(failed).encode()) == {}
    [unread] = events(recorded, "brain.unread")
    assert unread.facts == {"hook": "StopFailure"}
    assert unread.outcome == "failed"
    assert "the brain's StopFailure hook does not parse" in str(unread.error)
    assert taken(errors) == [
        "the brain lost the order of its turns: the brain's StopFailure hook does not parse: field 'prompt_id' should be a string, got dict"
    ]


async def test_a_brain_turn_without_hands_tools_is_an_error(errors: list[str]) -> None:
    recorded: list[Entry] = []
    brain = _owning(VirtualClock(), recorded.append)
    body = {"messages": [{"role": "user", "content": "hi"}], "tools": [{"name": "Read"}]}
    with_hands = {**body, "tools": [{"name": "Read"}, {"name": "mcp__hands__read_session"}]}
    brain.hear(Sent("x1", SessionId(SESSION), MainTurn(None), None, with_hands))
    brain.hear(Sent("x2", SessionId(SESSION), MainTurn(None), None, with_hands))
    assert errors == []
    brain.hear(Sent("x4", SessionId(SESSION), MainTurn(None), None, body))
    # Deferred, as Claude Code offers MCP tools under tool search: the server may be connected, and is not blamed.
    deferred = {
        **body,
        "tools": [{"name": "Read"}, {"name": "ToolSearch"}, {"name": "DeferredToolPlaceholder", "defer_loading": True}],
    }
    brain.hear(Sent("x5", SessionId(SESSION), MainTurn(None), None, deferred))
    assert taken(errors) == [
        "the brain's turn went to the model without hands' tools: it did not connect to hands' MCP server (('Read',))",
        "the brain's turn went to the model without hands' tools and with ToolSearch: tool search is on though hands' --settings"
        " turn it off (('Read', 'ToolSearch', 'DeferredToolPlaceholder'))",
    ]
    # What a turn's requests offered is on its brain turn's event.
    assert recorded == []


def _hooked(event: str, id: str, **fields: object) -> bytes:
    """A hook of the brain's session under prompt `id`, as Claude Code fills it."""
    return json.dumps({"hook_event_name": event, **_envelope(), "prompt_id": id, **fields}).encode()


async def read_through[T](clock: VirtualClock, hook: Awaitable[T]) -> T:
    """`hook`, a Stop with words waiting, answered once it is held for the transcript (its hold's deadline scheduled) and
    the reading on its READ period has read again since."""
    held = asyncio.ensure_future(hook)
    await clock.scheduled(clock.at + TAKE_SECONDS)
    await passed(clock, READ)
    return await held


def _hook(line: Line) -> str | None:
    """The hook `line` posts, if it is one."""
    return line.body["hook_event_name"] if isinstance(line, Posted) else None


def _queued(line: Line) -> bool:
    """Whether `line` is the record of words put in Claude Code's queue."""
    return (
        isinstance(line, Written) and line.record["type"] == "queue-operation" and line.record["operation"] == "enqueue"
    )


def _prompts(lines: Recording) -> list[int]:
    """The index of each UserPromptSubmit `lines` post, in order."""
    return [index for index, line in enumerate(lines) if _hook(line) == "UserPromptSubmit"]


def _words(lines: Recording, index: int) -> str:
    """The words the UserPromptSubmit at `index` of `lines` took."""
    return cast(Posted, lines[index]).body["prompt"]


def _typed_at_its_stop(lines: Recording) -> Recording:
    """`lines`, words queued behind their first prompt, as Claude Code says them when the words are typed in the instant
    after that prompt's Stop is heard, while its other Stop hooks still run: their UserPromptSubmit, still under the first
    prompt's id, and their enqueue come just after that Stop, and the rest as recorded. So the brain's transcript said it
    on 2026-10-19 (promptctl-warnings-2d80.gr7); promptctl-testing-c3u.lhy records it."""
    moved = {_prompts(lines)[1], next(index for index, line in enumerate(lines) if _queued(line))}
    kept = [line for index, line in enumerate(lines) if index not in moved]
    stop = next(index for index, line in enumerate(kept) if _hook(line) == "Stop")
    after = tuple(shifted(lines[index], kept[stop].at - lines[index].at) for index in sorted(moved))
    return (*kept[: stop + 1], *after, *kept[stop + 1 :])


async def _read_on(clock: VirtualClock, when: float) -> None:
    """`clock` moved to `when` and the brain's period read done there, once `when` is as late as that read: earlier, the
    clock stays, as a line said within one period of the last is read with it."""
    if when >= clock.at + READ:
        clock.advance_to(when)
        await clock.sleeping(when + READ)


async def _play(brain: Brain, lines: Sequence[Line], config_dir: Path) -> None:
    """`lines` of a turn Claude Code was recorded running (tests/turns.py) said to a brain `_built` on `config_dir` and
    read every hundredth, each at its time on the brain's clock, whose zero is the recording's: each hook posted to the
    brain and waited on, as Claude Code waits on the brain's hooks, each record appended to the session's transcript, and
    each status set in the session's file, so each reaches the brain by the path its running Claude Code's do."""
    clock = cast(VirtualClock, brain._clock)
    transcript = _transcript(config_dir)
    status = statusfile.status_file(Membership(SessionId(SESSION), PID, Path(CWD), transcript))
    transcript.parent.mkdir(parents=True, exist_ok=True)
    status.parent.mkdir(parents=True, exist_ok=True)
    wall = clock.wall().timestamp() - clock.at
    for line in lines:
        await _read_on(clock, line.at)
        match shifted(line, wall):
            case Posted(body=body):
                event = body["hook_event_name"]
                posting = asyncio.ensure_future(
                    brain.posted(event, json.dumps({**_envelope(config_dir), **body}).encode())
                )
                await settled()
                # A Stop with words waiting is held until the transcript is read since (`Brain._ordered`), within a take.
                held = clock.at + TAKE_SECONDS
                while not posting.done() and clock.at < held:
                    await _read_on(clock, clock.at + READ)
                    await settled()
                assert posting.done(), f"the brain still held the {event} hook at {line.at} a take after it was posted"
                await posting
            case Written(record=record):
                with transcript.open("a") as file:
                    file.write(transcribed(record))
            case StatusSet() as stated:
                status.write_text(status_file(stated, pid=PID, session=SESSION))


QUEUED_BEHIND = played(RECORDINGS["joined_as_next_prompt"], subscribed=list(BRAIN_HOOKS), session=SESSION)


@pytest.mark.parametrize(
    ("lines", "typed", "answer", "matched"),
    [
        (
            taken_into := played(RECORDINGS["joined_at_boundary"], subscribed=list(BRAIN_HOOKS), session=SESSION),
            ((_prompts(taken_into)[0], _prompts(taken_into)[1]),),
            "p1",
            "id",
        ),
        (QUEUED_BEHIND, ((_prompts(QUEUED_BEHIND)[0], _prompts(QUEUED_BEHIND)[1]),), "p2", "behind"),
        (
            at_stop := _typed_at_its_stop(QUEUED_BEHIND),
            ((_prompts(at_stop)[0], _prompts(at_stop)[0]), (_prompts(at_stop)[1], _prompts(at_stop)[1])),
            "p2",
            "behind",
        ),
    ],
    ids=["taken into the turn running", "run after it", "typed as the last one's Stop hooks end"],
)
async def test_words_filed_under_a_running_turn_are_answered_once_by_the_turn_that_runs_them(
    lines: Recording, typed: tuple[tuple[int, int], ...], answer: str, matched: str, tmp_path: Path
) -> None:
    # [LAW:one-source-of-truth] which turn answers them is the model's to say, from what Claude Code says on each channel:
    # the turn they were typed into, when a remove took them out of the queue before its Stop, or the turn they ran as
    # after it. Each of `typed` is where hands types a turn, and the prompt hook whose words it types: as a person submits
    # the turn's first prompt at the pane, hands pastes words Claude Code files under it, and once that prompt's Stop is
    # heard, hands types its next turn at once.
    clock = VirtualClock()
    recorded: list[Entry] = []
    brain, keys = _built(clock, recorded.append, reading=_read_every_hundredth, config_dir=tmp_path)
    turns: list[_Turn] = []
    played_to = 0
    for index, words in typed:
        await _play(brain, lines[played_to:index], tmp_path)
        # The turn before is answered as its Stop is heard, so the next is typed at once, never behind it.
        assert [earlier.answered.done() for earlier in turns] == [True] * len(turns)
        turns.append(await _typed_turn(brain, _words(lines, words)))
        played_to = index
    await _play(brain, lines[played_to:], tmp_path)
    await until(lambda: len(events(recorded, "brain.turn")) == len(typed))
    *_, event = events(recorded, "brain.turn")
    assert {fact: event.facts[fact] for fact in ("taken", "queued", "ids", "matched")} == {
        "taken": "p1",
        "queued": True,
        "ids": (answer,),
        "matched": matched,
    }
    # Each turn is answered once, its words typed once and nothing stopped: none of Claude Code's turns was no turn's.
    assert ([turn.answered.result() for turn in turns], keys.pressed) == (
        [BrainAnswered("p1", None)] * (len(typed) - 1) + [BrainAnswered(answer, None)],
        [f" {_words(lines, words)}" for _, words in typed],
    )


async def test_a_permission_of_a_turn_dequeued_under_a_new_id_is_asked_in_it_though_only_the_transcript_says_it_opened(
    tmp_path: Path,
) -> None:
    # [LAW:no-ambient-temporal-coupling] the permission is owned once Claude Code is read through now, not when a period
    # next reads the record that opened the turn it asks in.
    transcript = _transcript(tmp_path)
    transcript.parent.mkdir(parents=True)
    recorded: list[Entry] = []
    clock = VirtualClock()
    # Read on its period, as a running brain's model is, so the Stop with words waiting is decided and not let go.
    brain, _ = _built(clock, recorded.append, reading=_read_every_hundredth)
    asked: list[Asked] = []

    def allowed(held: Asked) -> None:
        asked.append(held)
        held.settle(Allow())

    path = str(transcript)
    # A person's words, submitted at the pane as hands pastes its turn, run as p1, and the turn's are filed under it.
    await _typed_turn(brain, "and add 3?", allowed)
    await brain.posted(
        "UserPromptSubmit", _hooked("UserPromptSubmit", "p1", prompt="count to ten", transcript_path=path)
    )
    await brain._apply(StatusReported(SessionId(SESSION), Report(Busy(), Stamp(2000)), 2.0))
    await brain.posted("UserPromptSubmit", _hooked("UserPromptSubmit", "p1", prompt="and add 3?", transcript_path=path))
    await read_through(
        clock,
        brain.posted(
            "Stop", _hooked("Stop", "p1", last_assistant_message="Ten.", stop_hook_active=False, transcript_path=path)
        ),
    )
    await brain._apply(Unqueued(SessionId(SESSION), Dequeued()))
    # Claude Code runs the words as p2, which no hook has named, and the model asks for a tool before any read since.
    transcript.write_text(
        '{"type":"user","promptId":"p2","timestamp":"1970-01-01T00:00:03.100Z","message":{"role":"user","content":"and add 3?"}}\n'
    )
    permission = {
        **json.loads(_hooked("PermissionRequest", "p2", transcript_path=path)),
        "tool_name": "Write",
        "tool_input": {"file_path": "/tmp/x"},
    }
    reply = await brain.posted("PermissionRequest", json.dumps(permission).encode())
    assert (len(asked), reply) == (1, hook_output(Allow()))


async def test_a_brain_whose_reading_failed_still_lets_go_of_what_it_held_as_it_stops(tmp_path: Path) -> None:
    # What stopped the reading is `exited`'s to raise, to whoever waits on the brain: the stop ends it and lets go anyway.
    recorded: list[Entry] = []

    async def reading(_reader: Reader) -> None:
        raise OSError("the transcript went")

    listener = FakeListener()
    (tmp_path / "sockets").mkdir()
    brain, _ = _built(VirtualClock(), recorded.append, listener=listener, sockets=tmp_path / "sockets", reading=reading)
    await asyncio.wait({brain._reading})
    await brain.stop()
    assert (listener.let_go, (tmp_path / "sockets").exists()) == (True, False)
    with pytest.raises(OSError, match="the transcript went"):
        brain._reading.result()
    [shutdown] = events(recorded, "brain.shutdown")
    assert (shutdown.outcome, shutdown.facts) == ("ok", {"interrupted": False, "waited_on": 0, "waited_after_exit": 0})


async def test_a_brain_whose_pane_could_not_be_ended_is_let_go_of_its_turns_failed_and_its_end_says_why(
    tmp_path: Path,
) -> None:
    recorded: list[Entry] = []
    listener = FakeListener()
    (tmp_path / "sockets").mkdir()
    brain, keys = _built(VirtualClock(), recorded.append, listener=listener, sockets=tmp_path / "sockets")
    keys.ends = let_go = Unkilled("its shell's group (5000) could not be killed: [Errno 1] Operation not permitted")
    # A turn Claude Code opened itself, which no stop of hands' interrupts, ends with the brain's run.
    _took(brain, "n1", NOTICE)
    (notified,) = brain._claude_turns.opened_itself
    await brain.stop()
    said = brain_ended(let_go)
    # Whoever waits on the brain, or asks it, once it is stopped is told why too, in the one wording of its end.
    assert (
        await brain.exited(),
        str(notified.ended.exception()),
        listener.let_go,
        (tmp_path / "sockets").exists(),
    ) == (let_go, f"{said} before it answered", True, False)
    with pytest.raises(BrainGone, match=re.escape(f"{said} before it was asked")):
        await brain.ask("hello", unasked)
    # The pane's end is the brain's run's to say, and only its.
    [shutdown], [run] = events(recorded, "brain.shutdown"), events(recorded, "brain.run")
    assert (run.outcome, run.facts["unkilled"], shutdown.outcome, shutdown.facts) == (
        "ok",
        let_go.reason,
        "ok",
        {"interrupted": False, "waited_on": 0, "waited_after_exit": 0},
    )


async def test_a_hook_whose_hearing_fails_unexpectedly_is_said_once_and_the_hooks_after_it_are_still_heard(
    errors: list[str],
) -> None:
    recorded: list[Entry] = []

    def record(entry: Entry) -> None:
        # The first hook's event the log is handed cannot be written.
        recorded.append(entry)
        if [
            each
            for each in recorded
            if isinstance(each, WideEvent) and each.event.startswith(("brain.elicitation", "brain.permission"))
        ] == [entry]:
            raise ValueError("the log is full")

    brain, _ = _built(VirtualClock(), record)
    # The elicitation that breaks is a part of the turn in flight: it was declined before it was heard, so the turn runs on.
    turn = await _typed_turn(brain, "probe")
    # Claude Code's turn p1 in flight, as the model holds it: the turn taken.
    await brain._apply(Located(Membership(SessionId(SESSION), PID, Path(CWD), Path(TRANSCRIPT))))
    await brain._apply(Prompted(SessionId(SESSION), 0.0, "default", PromptId("p1"), "probe"))
    elicited = {
        "hook_event_name": "Elicitation",
        "session_id": SESSION,
        "prompt_id": "p1",
        "mcp_server_name": "probe",
        "message": "Which?",
    }
    assert await brain.posted("Elicitation", json.dumps(elicited).encode()) == DECLINE
    permission = {
        "hook_event_name": "PermissionRequest",
        **_envelope(),
        "tool_name": "Write",
        "tool_input": {"file_path": "/tmp/x"},
    }
    assert await brain.posted("PermissionRequest", json.dumps(permission).encode()) == hook_output(Deny(NOBODY))
    assert taken(errors) == ["the brain's own work failed: ValueError('the log is full')"]
    assert (turn.broken, turn.answered.done(), brain._turn) == (None, False, turn)
    assert [event.event for event in recorded if isinstance(event, WideEvent) and event.event != "applied"] == [
        "brain.elicitation",
        "brain.permission",
    ]


async def test_a_break_of_a_turn_already_over_ends_nothing_the_turn_in_flight_runs(errors: list[str]) -> None:
    brain, _ = _built(VirtualClock())
    await brain._apply(Located(Membership(SessionId(SESSION), PID, Path(CWD), Path(TRANSCRIPT))))
    over = await _untaken(brain, "first")
    current = await _typed_turn(brain, "next")
    await brain._apply(Prompted(SessionId(SESSION), 0.0, "default", PromptId("p2"), "next"))
    # What the turn before it left running breaks late, once the next turn's prompt has started new work.
    brain._broke(over, RuntimeError("late"))
    held = brain._modelled()
    assert held is not None
    assert (taken(errors), held.ending, current.broken, current.answered.done()) == (
        ["the brain's own work failed: RuntimeError('late')"],
        None,
        None,
        False,
    )
    # Told, the turn in flight ends as its telling says; drained, no stop was kept for the break, so no key was pressed.
    _told(brain, "p2", ["p2"])
    await brain.drained()
    assert (current.answered.result(), _keys(brain).pressed) == (BrainAnswered("p2", None), [" first", " next"])


async def test_a_permission_any_session_posts_to_the_brain_is_the_brains_refused_with_no_turn_to_ask_in_and_is_one_event_naming_that_session() -> (
    None
):
    recorded: list[Entry] = []
    brain = _owning(VirtualClock(), recorded.append)
    permission = {
        "hook_event_name": "PermissionRequest",
        "session_id": "b2",
        "transcript_path": str(_transcript(CONFIG, "b2")),
        "cwd": CWD,
        "permission_mode": "default",
        "prompt_id": "p9",
        "tool_name": "Write",
        "tool_input": {"file_path": "/tmp/x"},
    }
    assert await brain.posted("PermissionRequest", json.dumps(permission).encode()) == hook_output(Deny(NOBODY))
    assert [
        (event.facts["session"], event.facts["prompt"], event.facts["tool"], event.facts["decision"])
        for event in events(recorded, "brain.permission")
    ] == [("b2", "p9", "Write", Deny(NOBODY))]


def _permission_hook(prompt: str, path: str = "/tmp/x") -> bytes:
    """A PermissionRequest of the brain's session under prompt `prompt`, as Claude Code fills it."""
    return _hooked("PermissionRequest", prompt, tool_name="Write", tool_input={"file_path": path})


async def _in_turn(
    record: Record, asks: Callable[[Asked], None], config_dir: Path = CONFIG, reader: type[Reader] = Reader
) -> tuple[Brain, _Turn]:
    """A brain (`_built`, read by `reader`) with a turn in flight that Claude Code took as p1, which the model holds
    running."""
    brain, _ = _built(VirtualClock(), record, config_dir=config_dir, reader=reader)
    turn = await _typed_turn(brain, "write", asks)
    await brain._apply(Located(Membership(SessionId(SESSION), PID, Path(CWD), Path(TRANSCRIPT))))
    await brain._apply(Prompted(SessionId(SESSION), 0.0, "default", PromptId("p1"), "write"))
    assert turn.taken.done()
    return brain, turn


async def test_a_permission_request_is_held_in_the_model_before_anything_is_awaited_while_a_stop_posted_before_it_is_still_open() -> (
    None
):
    """[LAW:no-ambient-temporal-coupling] each hook is handled as it arrives: a dialog posted behind a Stop the model holds
    for its record is held in the model while the Stop's post is still open, before its own read of Claude Code."""
    recorded: list[Entry] = []
    asked: list[Asked] = []
    # The brain's session as the model holds it as each read of Claude Code through now begins.
    seen: list[Session | None] = []
    brain, _ = await _in_turn(recorded.append, asked.append, reader=_watched(seen))
    # A Stop under an id no record names yet, with the turn read busy: held until the transcript says whose it is.
    await brain._apply(StatusReported(SessionId(SESSION), Report(Busy(), Stamp(2000)), 2.0))
    stopping = asyncio.ensure_future(
        brain.posted("Stop", _hooked("Stop", "p9", last_assistant_message="", stop_hook_active=False))
    )
    await until(lambda: any(stop.prompt == "p9" for stop in brain._modelled().stops))
    # The Stop's own read is behind it: what is read from here is the permission's.
    before = len(seen)
    asking = asyncio.ensure_future(brain.posted("PermissionRequest", _permission_hook("p1")))
    await until(lambda: len(asked) == 1)
    [held] = seen[before:]
    assert held is not None
    assert [dialog.on for dialog in held.dialogs] == [Permission("Write", {"file_path": "/tmp/x"})]
    asked[0].settle(Allow())
    assert await asking == hook_output(Allow())
    # Still open once the dialog was answered, so open as its read began: a post that is done stays done.
    assert not stopping.done()
    stopping.cancel()
    await asyncio.wait({stopping})


async def test_a_dialog_asked_after_hands_stopped_its_turn_is_refused_with_interrupt_and_never_put_to_the_user_whatever_the_brain_still_holds() -> (
    None
):
    """The model, not the brain's turn in flight, says what hands is ending: once the stop's Escape went, a dialog Claude
    Code asks before a prompt starts new work ends its turn, though the brain let go of its turn already (a stop
    StopUnrecorded ended), where it would otherwise be nobody's and refused only as an answer."""
    recorded: list[Entry] = []
    brain, turn = await _in_turn(recorded.append, unasked)
    brain._sessions.hear(Ending(SessionId(SESSION), DenyAndInterrupt(STOPPED)))
    assert await brain.posted("PermissionRequest", _permission_hook("p1")) == hook_output(DenyAndInterrupt(STOPPED))
    brain._over(turn, process.StopUnrecorded("the brain's Claude Code did not stop what hands pressed Escape for"))
    assert await brain.posted("PermissionRequest", _permission_hook("p1", "/tmp/y")) == hook_output(
        DenyAndInterrupt(STOPPED)
    )
    assert dialogs(brain) == ()
    assert permissions(recorded) == [
        ("p1", "Write", DenyAndInterrupt(STOPPED)),
        ("p1", "Write", DenyAndInterrupt(STOPPED)),
    ]
    owned, unowned = events(recorded, "brain.permission")
    assert (owned.parent_id, unowned.parent_id) == (turn.began.span.span_id, brain._launched.span_id)


async def test_a_dialog_claude_code_went_on_past_unanswered_is_refused_and_its_asker_and_event_say_so() -> None:
    recorded: list[Entry] = []
    asked: list[Asked] = []
    brain, _ = await _in_turn(recorded.append, asked.append)
    asking = asyncio.ensure_future(brain.posted("PermissionRequest", _permission_hook("p1")))
    await until(lambda: len(asked) == 1)
    # Claude Code at its prompt, the dialog never answered: the model lets it go, and the brain refuses it.
    await brain._apply(StatusReported(SessionId(SESSION), Report(Idle(), Stamp(9000)), 9.0))
    assert await asking == hook_output(Deny(LET_GO))
    assert await asked[0].decided() == Deny(LET_GO)
    assert permissions(recorded) == [("p1", "Write", Deny(LET_GO))]


async def test_a_permission_whose_read_breaks_is_no_turns_and_is_refused_said_once_and_left_held_by_nothing(
    errors: list[str],
) -> None:
    recorded: list[Entry] = []
    brain, turn = await _in_turn(recorded.append, unasked, reader=_UnreadReader)
    assert await brain.posted("PermissionRequest", _permission_hook("p1")) == hook_output(Deny(BROKEN))
    assert taken(errors) == ["the brain's own work failed: OSError('the transcript went')"]
    assert (dialogs(brain), turn.broken) == ((), None)
    [permission] = events(recorded, "brain.permission")
    assert (permission.outcome, permission.error, permission.facts["decision"]) == (
        "failed",
        "OSError: the transcript went",
        Deny(BROKEN),
    )
    assert permission.stacktrace


async def test_a_permission_the_model_could_not_hold_is_refused_at_its_hook_and_said_once(errors: list[str]) -> None:
    recorded: list[Entry] = []
    brain, _ = await _in_turn(recorded.append, unasked, reader=_UnholdingReader)
    assert await brain.posted("PermissionRequest", _permission_hook("p1")) == hook_output(Deny(BROKEN))
    assert taken(errors) == ["the brain's own work failed: RuntimeError('the model is gone')"]
    assert permissions(recorded) == [("p1", "Write", Deny(BROKEN))]


async def test_a_dialog_asked_once_hands_broke_its_turn_is_refused_and_never_put_to_the_user(errors: list[str]) -> None:
    recorded: list[Entry] = []
    asked: list[Asked] = []

    def voiceless(held: Asked) -> None:
        asked.append(held)
        raise RuntimeError("no voice")

    brain, turn = await _in_turn(recorded.append, voiceless)
    keys = _keys(brain)
    # The turn breaks as its first dialog cannot be put to the user, and its stop's Escape goes.
    assert await brain.posted("PermissionRequest", _permission_hook("p1")) == hook_output(DenyAndInterrupt(BROKEN))
    await until(lambda: "escape" in keys.pressed)
    # Claude Code starts new work before it is read stopping p1, which clears the ending the model held: the stop is still
    # under way, and a dialog of the new work is the broken turn's to refuse.
    await brain._apply(Prompted(SessionId(SESSION), 1.0, "default", PromptId("p2"), NOTICE))
    assert await brain.posted("PermissionRequest", _permission_hook("p2")) == hook_output(Deny(BROKEN))
    assert (turn.broken is not None, turn.answered.done(), len(asked)) == (True, False, 1)
    assert permissions(recorded) == [("p1", "Write", DenyAndInterrupt(BROKEN)), ("p2", "Write", Deny(BROKEN))]
    assert taken(errors) == ["the brain's own work failed: RuntimeError('no voice')"]


async def _interrupted(brain: Brain, prompt: str) -> None:
    """Claude Code's answer to an Escape on turn `prompt`: the record of the interrupt in its transcript, then its idle."""
    await brain._apply(Interrupted(SessionId(SESSION), PromptId(prompt), 9.0))
    await brain._apply(StatusReported(SessionId(SESSION), Report(Idle(), Stamp(9000)), 9.0))


async def _held_at(
    count: int, recorded: list[Entry], asks: Callable[[Asked], None]
) -> tuple[Brain, "_Keys", list["asyncio.Task[Mapping[str, object]]"]]:
    """A brain in a turn Claude Code took as p1, at a typist of the test's, holding `count` dialogs Claude Code stacked:
    each posted as its hook, the later beneath the earlier, and each put to `asks`."""
    brain, _ = await _in_turn(recorded.append, asks)
    keys = _keys(brain)
    posts = [
        asyncio.ensure_future(brain.posted("PermissionRequest", _permission_hook("p1", f"/tmp/{each}")))
        for each in range(count)
    ]
    await until(lambda: len(dialogs(brain)) == count)
    return brain, keys, posts


async def test_two_dialogs_claude_code_stacks_are_held_in_the_order_asked_and_each_refusal_reaches_the_one_it_answers() -> (
    None
):
    recorded: list[Entry] = []
    asked: list[Asked] = []
    brain, _, posts = await _held_at(2, recorded, asked.append)
    # The model holds them as Claude Code stacked them, and hands puts each to the user in that order.
    assert [dialog.on for dialog in dialogs(brain)] == [
        Permission("Write", {"file_path": "/tmp/0"}),
        Permission("Write", {"file_path": "/tmp/1"}),
    ]
    assert [each.permission for each in asked] == [
        Permission("Write", {"file_path": "/tmp/0"}),
        Permission("Write", {"file_path": "/tmp/1"}),
    ]
    # The second is refused first: its refusal goes to it, and the first stays held.
    asked[1].settle(Deny("no"))
    assert await posts[1] == hook_output(Deny("no"))
    assert (posts[0].done(), [dialog.on for dialog in dialogs(brain)]) == (
        False,
        [Permission("Write", {"file_path": "/tmp/0"})],
    )
    asked[0].settle(Deny("not that either"))
    assert await posts[0] == hook_output(Deny("not that either"))
    assert dialogs(brain) == ()


@pytest.mark.parametrize("count", [1, 2], ids=["one dialog held", "two dialogs stacked"])
async def test_a_turn_stopped_while_its_dialogs_are_held_refuses_each_with_interrupt_ends_stopped_and_holds_none(
    count: int,
) -> None:
    recorded: list[Entry] = []
    asked: list[Asked] = []
    brain, keys, posts = await _held_at(count, recorded, asked.append)
    turn = brain._turn
    assert turn is not None
    assert brain.interrupt(brain.answering()) is True
    # Each dialog is refused in the step the Escape goes, whether or not Claude Code has read the key, or it is pressed yet.
    await settled()
    assert [post.result() for post in posts] == [hook_output(DenyAndInterrupt(STOPPED))] * count
    await until(lambda: "escape" in keys.pressed)
    # Claude Code stops what the Escape stopped, writes the record of it, and is at its prompt.
    await _interrupted(brain, "p1")
    await brain.drained()
    assert turn.answered.done()
    assert (turn.answered.result(), dialogs(brain)) == (BrainStopped(), ())
    assert [await each.decided() for each in asked] == [DenyAndInterrupt(STOPPED)] * count
    # A yes after the stop answers nothing.
    asked[0].settle(Allow())
    assert await asked[0].decided() == DenyAndInterrupt(STOPPED)
    assert permissions(recorded) == [("p1", "Write", DenyAndInterrupt(STOPPED))] * count


async def test_a_turn_whose_asker_breaks_while_its_dialog_is_held_is_refused_with_interrupt_and_ends_broken(
    errors: list[str],
) -> None:
    recorded: list[Entry] = []
    asks = 0

    def broken(_: Asked) -> None:
        nonlocal asks
        asks += 1
        raise RuntimeError("no voice")

    brain, _ = await _in_turn(recorded.append, broken)
    keys = _keys(brain)
    turn = brain._turn
    assert turn is not None
    reply = await brain.posted("PermissionRequest", _permission_hook("p1"))
    # The dialog is refused as the turn is broken, in the step it is learned, and the turn is stopped as an Escape stops it.
    assert (reply, asks, taken(errors)) == (
        hook_output(DenyAndInterrupt(BROKEN)),
        1,
        ["the brain's own work failed: RuntimeError('no voice')"],
    )
    await until(lambda: "escape" in keys.pressed)
    await _interrupted(brain, "p1")
    await brain.drained()
    assert turn.answered.done()
    assert not turn.answered.cancelled()
    assert (type(turn.answered.exception()), dialogs(brain)) == (RuntimeError, ())
    assert permissions(recorded) == [("p1", "Write", DenyAndInterrupt(BROKEN))]


async def test_a_permission_whose_event_cannot_be_written_is_refused_at_its_hook_and_said_once(
    errors: list[str],
) -> None:
    """Never left unanswered, which would leave it to Claude Code's own dialog on a screen nobody sees."""
    recorded: list[Entry] = []

    def full(entry: Entry) -> None:
        if isinstance(entry, WideEvent) and entry.event == "brain.permission":
            raise ValueError("the log is full")
        recorded.append(entry)

    brain, _ = await _in_turn(full, unasked)
    other = {
        "hook_event_name": "PermissionRequest",
        "session_id": "b2",
        "transcript_path": str(_transcript(CONFIG, "b2")),
        "cwd": CWD,
        "permission_mode": "default",
        "prompt_id": "p9",
        "tool_name": "Write",
        "tool_input": {"file_path": "/tmp/x"},
    }
    assert await brain.posted("PermissionRequest", json.dumps(other).encode()) == hook_output(Deny(BROKEN))
    assert taken(errors) == ["the brain's own work failed: ValueError('the log is full')"]


# A turn Claude Code opens for a background task's result, as its prompt hook names it (backgrounded_then_notified.jsonl, p2).
NOTICE = "<task-notification>\n<task-id>b74jw7b5h</task-id>\n<status>completed</status>\n</task-notification>"


def _owning(
    clock: VirtualClock,
    record: Record = lambda _entry: None,
    launched: Span | None = None,
    reader: type[Reader] = Reader,
) -> Brain:
    """A brain built on `clock` (`_built`, read by `reader`), heard only through what its model hands over: the words each
    prompt hook filed (`_took`), and each telling (`_told`)."""
    brain, _ = _built(clock, record, launched=launched, reader=reader)
    return brain


async def _typed_turn(brain: Brain, words: str, asks: Callable[[Asked], None] = unasked) -> _Turn:
    """A turn asked of `brain` built by `_built` and pasted by its typist, not yet taken by Claude Code. The test reads
    its end off the turn, so its asker's, which is the same end, is let go."""
    clock, keys = cast(VirtualClock, brain._clock), _keys(brain)
    asking = asyncio.ensure_future(brain.ask(words, asks))
    asking.add_done_callback(lambda done: done.cancelled() or done.exception())
    pressed = len(keys.pressed)
    await passed(clock, SETTLE_SECONDS)
    await until(lambda: f" {words}" in keys.pressed[pressed:])
    turn = brain._turn
    assert turn is not None
    assert turn.pasted
    return turn


async def _untaken(brain: Brain, words: str) -> _Turn:
    """A turn typed (`_typed_turn`) that Claude Code never took: its take run out on the brain's clock."""
    turn = await _typed_turn(brain, words)
    clock = cast(VirtualClock, brain._clock)
    clock.advance_to(turn.began.began + turn.take)
    await asyncio.wait({turn.answered})
    assert isinstance(turn.answered.exception(), Untaken)
    # Its send heard to its end, so the brain keeps no work of the turn's.
    await brain.drained()
    return turn


def _took(brain: Brain, prompt: str, words: str, queued: bool = False) -> None:
    brain._took(Submitted(SessionId(SESSION), PromptId(prompt), words, queued))


DONE_BY_STOP = ToldByStop("Done.")


def _told(
    brain: Brain,
    prompt: str | None,
    ids: Sequence[str],
    waiting: tuple[str, ...] = (),
    ending: TurnEnding = DONE_BY_STOP,
) -> None:
    brain._told(
        Summarise(
            SessionId(SESSION),
            None if prompt is None else PromptId(prompt),
            ending,
            waiting,
            ids=frozenset(map(PromptId, ids)),
        )
    )


async def test_a_turn_told_under_an_id_its_hook_did_not_name_ends_its_own_turn_by_the_ids_its_telling_carries() -> None:
    # A message queued into the turn flushed it onto p2: its telling goes by p2, and carries p1 too (`Summarise.ids`).
    brain = _owning(VirtualClock())
    turn = await _typed_turn(brain, "hello")
    _took(brain, "p1", "hello")
    assert turn.running is not None
    assert turn.running.ids == {"p1"}
    _told(brain, "p2", ("p1", "p2"))
    assert (turn.answered.result(), turn.running.matched, brain._claude_turns.open) == (
        BrainAnswered(PromptId("p2"), None),
        "id",
        (),
    )


async def test_words_claude_code_takes_before_a_turn_pasted_its_own_are_never_that_turns() -> None:
    # The same words taken from elsewhere (an untaken turn's, taken late as its clear goes) while a turn of them waits,
    # unpasted, for a dialog to give way to the prompt input.
    clock = VirtualClock()
    brain, keys = _built(clock)
    keys.claude_code.at_dialog()
    asking = asyncio.ensure_future(brain.ask("hello", unasked))
    await until(lambda: keys.looked == 1)
    turn = brain._turn
    assert turn is not None
    assert not turn.pasted
    _took(brain, "p1", "hello")
    assert (turn.taken.done(), [running.opener for running in brain._claude_turns.open]) == (False, ["other"])
    # Its asker still waits on it at the dialog: nothing it raised went unseen.
    assert not asking.done()


@pytest.mark.parametrize("queued", [False, True])
async def test_words_of_an_untaken_turn_that_claude_code_takes_next_are_stopped(queued: bool) -> None:
    brain, keys = _built(VirtualClock())
    await _untaken(brain, "hello")
    _took(brain, "p1", "hello", queued=queued)
    (late,) = brain._claude_turns.open
    await brain.drained()
    assert (type(late.ended.exception()), keys.pressed, brain._claude_turns.open) == (
        process.Unran,
        [" hello", "escape", "ctrl_c"],
        (),
    )
    # Said as it is at the step it ends them: stopped, with the Ctrl-C that clears them still to go.
    assert (
        str(late.ended.exception())
        == "Claude Code was stopped before they ran, and the Ctrl-C after it clears them from its input"
    )


async def test_words_of_an_untaken_turn_taken_after_a_task_s_result_are_still_stopped() -> None:
    # A task's result posts its hook as it is delivered, not read from the input: the untaken words are still next in it.
    brain, keys = _built(VirtualClock())
    await _untaken(brain, "hello")
    _took(brain, "p1", "<task-notification>done</task-notification>")
    _took(brain, "p1", "hello", queued=True)
    (notified,) = brain._claude_turns.open
    await brain.drained()
    assert (notified.ended.done(), keys.pressed, brain._claude_turns.open) == (True, [" hello", "escape", "ctrl_c"], ())


async def test_words_of_an_untaken_turn_taken_after_a_stop_cleared_the_input_are_a_person_s_and_run_on() -> None:
    # A stop's Escape and Ctrl-C clear Claude Code's queue and input, so the untaken words cannot come late after one.
    brain, keys = _built(VirtualClock())
    await _untaken(brain, "yes")
    await brain._clear(None)
    _took(brain, "p1", "yes")
    assert (len(brain._claude_turns.open), keys.pressed, await brain.drained()) == (1, [" yes", "escape", "ctrl_c"], 0)


async def test_words_of_an_untaken_turn_a_turn_asked_since_was_filed_into_run_on_to_answer_it() -> None:
    # The next turn's words, read after the late ones, run in the same turn of Claude Code's: stopping it would end a turn
    # its asker asked.
    recorded: list[Entry] = []
    brain, keys = _built(VirtualClock(), recorded.append)
    await _untaken(brain, "hello")
    asked = await _typed_turn(brain, "what's the weather")
    _took(brain, "p1", "hello")
    _took(brain, "p1", "what's the weather", queued=True)
    (late,) = brain._claude_turns.open
    # The stop of the late words is decided while the turn they ran in is still open, and is not made.
    await until(lambda: len(events(recorded, "brain.late")) == 1)
    [decided] = events(recorded, "brain.late")
    assert (decided.facts["stopped"], brain._claude_turns.open, asked.running, asked.answered.done()) == (
        False,
        (late,),
        late,
        False,
    )
    # Told, it answers the turn asked; drained, no key was pressed for a stop.
    _told(brain, "p1", ["p1"])
    await brain.drained()
    assert (asked.answered.result(), keys.pressed) == (BrainAnswered("p1", None), [" hello", " what's the weather"])


async def test_words_of_an_untaken_turn_taken_after_other_words_are_a_person_s_and_run_on() -> None:
    # Claude Code reads its input in order: once it took other words, the untaken ones cannot come late, and the same words
    # typed at the pane later are a person's.
    brain, keys = _built(VirtualClock())
    await _untaken(brain, "yes")
    _took(brain, "p1", "something else")
    _told(brain, "p1", ["p1"])
    _took(brain, "p2", "yes")
    assert (len(brain._claude_turns.open), keys.pressed, await brain.drained()) == (1, [" yes"], 0)


async def test_a_telling_that_names_no_prompt_ends_the_turn_its_ids_are() -> None:
    brain = _owning(VirtualClock())
    turn = await _typed_turn(brain, "hello")
    _took(brain, "p1", "hello")
    _told(brain, None, ("p1",))
    assert (turn.answered.result(), brain._claude_turns.open) == (BrainAnswered(None, None), ())


async def test_a_notification_opened_before_the_last_turns_stop_is_applied_is_a_turn_of_its_own_each_ending_on_its_own_telling() -> (
    None
):
    brain = _owning(VirtualClock())
    turn = await _typed_turn(brain, "hello")
    _took(brain, "p1", "hello")
    # Claude Code ran p1 to its end and opened p2 for a background task's result before hands applied p1's Stop.
    _took(brain, "p2", NOTICE)
    typed, notified = brain._claude_turns.open
    assert (brain.current(), typed.opener, notified.opener, notified.awaited) == (notified, "typed", "notified", False)
    _told(brain, "p1", ("p1",))
    assert (turn.answered.result(), notified.ended.done(), brain._claude_turns.opened_itself) == (
        BrainAnswered(PromptId("p1"), None),
        False,
        (notified,),
    )
    _told(brain, "p2", ("p2",))
    assert (notified.ended.result(), notified.matched, brain.current(), brain._claude_turns.open) == (
        BrainAnswered(PromptId("p2"), None),
        "id",
        None,
        (),
    )


async def test_hands_words_filed_into_a_notification_turn_are_answered_by_that_turn() -> None:
    brain = _owning(VirtualClock())
    _took(brain, "p1", NOTICE)
    (notified,) = brain._claude_turns.open
    turn = await _typed_turn(brain, "and the tests?")
    # Typed while the notification's turn runs: Claude Code files the words under its id, and delivers them into it.
    _took(brain, "p1", "and the tests?", queued=True)
    assert (turn.running, notified.awaited) == (notified, True)
    _told(brain, "p1", ("p1",))
    assert (turn.answered.result(), notified.ended.result()) == (
        BrainAnswered(PromptId("p1"), None),
        BrainAnswered(PromptId("p1"), None),
    )


async def test_a_notification_queued_into_a_turn_nobody_waits_on_ends_nothing_and_the_turn_after_ends_on_its_own_telling() -> (
    None
):
    # The v8 review's case: a second notification's hook comes under the running turn's id, which binds nothing new.
    brain = _owning(VirtualClock())
    _took(brain, "p1", NOTICE)
    _took(brain, "p1", NOTICE.replace("b74jw7b5h", "c11"), queued=True)
    (first,) = brain._claude_turns.open
    _told(brain, "p1", ("p1",))
    _took(brain, "p2", NOTICE.replace("b74jw7b5h", "d22"))
    (second,) = brain._claude_turns.open
    _told(brain, "p2", ("p2",))
    assert (first.ended.result(), second.ended.result(), brain._claude_turns.open) == (
        BrainAnswered(PromptId("p1"), None),
        BrainAnswered(PromptId("p2"), None),
        (),
    )


async def test_a_turn_of_a_kind_added_to_the_openers_opens_and_ends_with_no_other_change(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # [LAW:one-type-per-behavior] a scheduled prompt is one more row: nothing that matches a turn to its end reads the kind.
    monkeypatch.setattr(process, "OPENERS", [*process.OPENERS, ("scheduled", re.compile(r"<scheduled-prompt>"))])
    brain = _owning(VirtualClock())
    _took(brain, "p1", "<scheduled-prompt>check the build</scheduled-prompt>")
    (scheduled,) = brain._claude_turns.opened_itself
    _told(brain, "p1", ("p1",))
    assert (scheduled.opener, scheduled.ended.result(), scheduled.matched) == (
        "scheduled",
        BrainAnswered(PromptId("p1"), None),
        "id",
    )


class _Keys:
    """The brain's terminal and typist, as fritter is both: its typist takes keys, each typing and press, in order; and
    its screen, as tmux shows it, which shows the prompt unless the test says else, under a line of the conversation
    (DRAWN): every capture it was read for is counted. Its screen is the fake Claude Code the terminal contract holds to the pinned one on the chord's two claims (tests/claudescreen.py; the rest
    it plays is the docs' and held by nothing yet), and what hands types reaches it as the pin takes it: a paste, then the
    chord."""

    def __init__(self) -> None:
        # The Claude Code it types into, and the process of the pane it runs in.
        self.pid = PID
        self.pane_pid = PANE_PID
        self.pressed: list[str] = []
        self.claude_code = ClaudeScreen(CHORD)
        self.looked = 0
        # A screen a test draws in place of Claude Code's, None while Claude Code's is shown.
        self.drawn: str | None = None
        # Why its screen cannot be read, as a pane that has gone gives: None while it can be.
        self.unreadable: BrainGone | None = None
        # Why typing into it fails, as a terminal gone from under it fails: None while it types.
        self.jammed: OSError | None = None
        # Whether the keys pressed reach Claude Code's input: False for an input they do not reach, whose words stay.
        self.reaches = True
        # What its fritter wrote to its stderr, None while none is made, or why it could not be read.
        self.err: str | Unread = ""
        # How what ends it at hands' end ended while it ran, None while it has not; and what its stop could not do.
        self.lifeline_lost: str | None = None
        self.unfinished = Unfinished()
        # What each key does in the typist's thread once it is pressed and before it is answered: a gate holds it, a
        # raise fails it.
        self.before: dict[Keystroke, Callable[[], object]] = {}
        # How its process ended, heard as the terminal's stop ends it.
        self.exit: asyncio.Future[BrainEnding] = asyncio.get_running_loop().create_future()
        # How its stop ends it.
        self.ends: BrainEnding = StoppedByHands(Exited(0))

    def type(self, text: str, submit: str) -> None:
        # Every turn is sent by the brain's own chord, never by Return.
        assert submit == SUBMIT
        if self.jammed is not None:
            raise self.jammed
        self.pressed.append(text)
        self.claude_code.paste(text)
        self.claude_code.key(CHORD)

    def press(self, key: Keystroke) -> None:
        self.pressed.append(key)
        if key in self.before:
            self.before[key]()
        if self.reaches:
            self.claude_code.key(tmux_key(key))

    async def stop(self) -> Unfinished:
        # A brain that ended before its stop keeps the ending it had, as a real terminal's does.
        if not self.exit.done():
            self.exit.set_result(self.ends)
        return self.unfinished

    async def screen(self) -> str:
        if self.unreadable is not None:
            raise self.unreadable
        self.looked += 1
        return f"{DRAWN}\n{self.claude_code.shown() if self.drawn is None else self.drawn}"


def _keys(brain: Brain) -> _Keys:
    """The typist of the test's that `_built` built `brain` with."""
    return cast(_Keys, brain._typist)


async def passed(clock: VirtualClock, seconds: float) -> None:
    """Once a pause of `seconds` begun now is waited on, `clock` moved to its end: the brain's look loop waits each out
    in turn, so a test spends exactly the pauses it names."""
    end = clock.at + seconds
    await clock.sleeping(end)
    clock.advance_to(end)


async def test_a_turn_asked_while_a_notification_turn_runs_is_typed_at_once_into_its_queue_and_never_escapes_it() -> (
    None
):
    recorded: list[Entry] = []
    clock = VirtualClock()
    brain, keys = _built(clock, recorded.append, reading=_read_every_hundredth)
    # Claude Code opens a turn of its own for a background task's result, as its prompt hook says.
    await brain.posted("UserPromptSubmit", _hooked("UserPromptSubmit", "p1", prompt=NOTICE))
    await brain._apply(StatusReported(SessionId(SESSION), Report(Busy(), Stamp(2000)), 2.0))
    (notified,) = brain._claude_turns.opened_itself
    asking = asyncio.ensure_future(brain.ask("and now?", unasked))
    # Typed with nothing held behind the notification's turn, and nothing pressed to stop it: no Escape, no Ctrl-C.
    await passed(clock, SETTLE_SECONDS)
    await until(lambda: keys.pressed == [" and now?"])
    # Claude Code queues the words under the turn it runs: they are filed into it, which now answers them.
    _took(brain, "p1", "and now?", queued=True)
    assert (brain.answering(), notified.awaited, notified.ended.done()) == (notified, True, False)
    asking.cancel()


async def test_a_brain_stop_let_go_undecided_fails_every_turn_open_and_the_turn_it_answers_saying_the_order_was_lost(
    errors: list[str],
) -> None:
    recorded: list[Entry] = []
    clock = VirtualClock()
    brain, keys = _built(clock, recorded.append)
    await brain._apply(Located(Membership(SessionId(SESSION), PID, Path(CWD), Path(TRANSCRIPT))))
    await brain._apply(StatusReported(SessionId(SESSION), Report(Busy(), Stamp(1000)), 1.0))
    asking = asyncio.ensure_future(brain.ask("hello", unasked))
    await passed(clock, SETTLE_SECONDS)
    await until(lambda: keys.pressed == [" hello"])
    await brain.posted("UserPromptSubmit", _hooked("UserPromptSubmit", "p1", prompt="hello"))
    # A notification Claude Code opened, then a Stop under an id no record names, which no read decides in its hold.
    _took(brain, "p2", NOTICE)
    stopping = asyncio.ensure_future(
        brain.posted("Stop", _hooked("Stop", "q", last_assistant_message="Hi.", stop_hook_active=False))
    )
    await clock.scheduled(clock.at + TAKE_SECONDS)
    clock.advance(TAKE_SECONDS)
    await stopping
    with pytest.raises(process.OrderLost):
        await asking
    assert brain._claude_turns.open == ()
    await until(lambda: len(events(recorded, "brain.turn")) == 1)
    [turn] = events(recorded, "brain.turn")
    assert (turn.outcome, turn.facts["order_lost"], turn.facts["ids"]) == (
        "failed",
        "the Stop of q was let go before its processing finished",
        ("p1",),
    )
    assert taken(errors) == ["the brain lost the order of its turns: the Stop of q was let go before its processing finished"]


@pytest.mark.parametrize("ending", ["comparison", "drain", "terminal exit"])
async def test_the_brain_releases_a_stop_while_ordered_effects_are_held(errors: list[str], ending: str) -> None:
    hold_final_drain = ending != "comparison"
    shutting_down = ending == "terminal exit"
    clock = VirtualClock()
    loop = asyncio.get_running_loop()
    comparing, baseline = loop.create_future(), loop.create_future()
    compare_done, baseline_done = loop.create_future(), loop.create_future()
    hold_baseline = False

    class GatedChanges(NoChanges):
        @override
        async def compare(self, session: SessionId, again: bool) -> None:
            comparing.set_result(None)
            await compare_done

        @override
        async def snapshot(self, session: SessionId, cwd: Path) -> None:
            if hold_baseline:
                baseline.set_result(None)
                await baseline_done

    recorded: list[Entry] = []
    brain, keys = _built(clock, recorded.append, changes=GatedChanges())
    turn = await _typed_turn(brain, "hello")
    await brain.posted("UserPromptSubmit", _hooked("UserPromptSubmit", "p1", prompt="hello"))
    _took(brain, "n1", NOTICE)
    (notified,) = brain._claude_turns.opened_itself
    deadline = clock.now() + TAKE_SECONDS
    stopping = asyncio.ensure_future(
        brain.posted("Stop", _hooked("Stop", "p1", last_assistant_message="Hi.", stop_hook_active=False))
    )
    try:
        await comparing
        if hold_final_drain:
            # Put a new baseline behind the Stop's Reply so only the final drain is still holding the hook.
            hold_baseline = True
            _ = brain._sessions.apply(Prompted(SessionId(SESSION), clock.now(), None, PromptId("p2"), "after stop"))
            compare_done.set_result(None)
            await baseline
            assert turn.answered.result() == BrainAnswered(PromptId("p1"), None)
        await clock.scheduled(deadline)
        if shutting_down:
            keys.exit.set_result(StoppedByHands(Exited(0)))
        else:
            clock.advance_to(deadline)
        assert await stopping == {}
        assert not (baseline_done if hold_final_drain else compare_done).done()
        assert (clock.now() < deadline) if shutting_down else clock.now() == deadline
        with pytest.raises(BrainGone if shutting_down else process.OrderLost):
            await notified.ended
        if not hold_final_drain:
            with pytest.raises(process.OrderLost):
                await turn.answered
    finally:
        if not compare_done.done():
            compare_done.set_result(None)
        if not baseline_done.done():
            baseline_done.set_result(None)
    await brain._sessions.drained(SessionId(SESSION))
    await until(lambda: any(isinstance(each.facts.get("applied"), Stopped) for each in events(recorded, "applied")))
    if shutting_down:
        assert taken(errors) == []
    else:
        [said] = taken(errors)
        assert "the Stop of p1 was let go" in said
    assert sum(isinstance(each.facts.get("applied"), Stopped) for each in events(recorded, "applied")) == 1


async def test_a_brain_prompt_hook_answered_past_its_timeout_fails_every_turn_open(errors: list[str]) -> None:
    # Answered later than Claude Code waits on it, the turn's first request may have left before hands heard its id.
    clock = VirtualClock()
    brain = _owning(clock, reader=_heard_late(clock))
    turn = await _typed_turn(brain, "hello")
    _took(brain, "p1", "hello")
    await brain.posted("UserPromptSubmit", _hooked("UserPromptSubmit", "p2", prompt=NOTICE))
    with pytest.raises(process.OrderLost):
        turn.answered.result()
    assert (turn.order_lost, brain._claude_turns.open) == (
        f"the UserPromptSubmit hook of p2 was answered in {TAKE_SECONDS + 1:.1f}s, past the {TAKE_SECONDS:g}s hands has to answer it in",
        (),
    )
    assert taken(errors) == [f"the brain lost the order of its turns: {turn.order_lost}"]


async def test_a_permission_hook_claude_code_gave_up_on_fails_no_turn() -> None:
    # Abandoned is a permission's, not a Stop's: the order of the brain's turns does not rest on it.
    brain = _owning(VirtualClock())
    turn = await _typed_turn(brain, "hello")
    _took(brain, "p1", "hello")
    await brain._apply(Located(Membership(SessionId(SESSION), PID, Path(CWD), Path(TRANSCRIPT))))
    await brain._apply(Abandoned(SessionId(SESSION), RequestId("r1"), 1.0))
    assert (turn.answered.done(), len(brain._claude_turns.open)) == (False, 1)


async def test_a_task_result_queued_behind_a_turn_runs_as_its_own_turn_behind_it_never_as_the_typed_turns() -> None:
    brain = _owning(VirtualClock())
    turn = await _typed_turn(brain, "hello")
    _took(brain, "p1", "hello")
    # Claude Code queued the notification under the running turn's id, and it still waits as that turn is told.
    _took(brain, "p1", NOTICE, queued=True)
    _told(brain, "p1", ["p1"], waiting=(NOTICE,))
    assert turn.answered.result() == BrainAnswered(PromptId("p1"), None)
    (notified,) = brain._claude_turns.opened_itself
    assert (notified.opener, notified.awaited, notified.ids) == ("notified", False, frozenset())
    # Its telling is its own: no turn of hands' is ended by it.
    _told(brain, "p9", ["p9"])
    assert (notified.ended.result(), notified.matched, brain._claude_turns.open) == (
        BrainAnswered(PromptId("p9"), None),
        "behind",
        (),
    )


async def test_a_task_result_queued_behind_a_turn_already_told_runs_as_the_turn_behind_it() -> None:
    brain = _owning(VirtualClock())
    _took(brain, "p1", NOTICE, queued=True)
    (notified,) = brain._claude_turns.opened_itself
    assert (notified.opener, notified.ids) == ("notified", frozenset())


async def test_the_answering_turn_follows_hands_words_from_the_turn_they_were_filed_into_to_the_turn_behind_it() -> (
    None
):
    brain = _owning(VirtualClock())
    _took(brain, "n1", NOTICE)
    turn = await _typed_turn(brain, "and the tests?")
    _took(brain, "n1", "and the tests?", queued=True)
    (notified,) = brain._claude_turns.open
    assert brain.answering() is notified
    _told(brain, "n1", ["n1"], waiting=(" and the tests?",))
    behind = brain.answering()
    assert behind is not None
    assert behind is not notified
    assert not turn.answered.done()
    _told(brain, "p2", ["p2"])
    assert turn.answered.result() == BrainAnswered(PromptId("p2"), None)


async def test_a_turn_claude_code_opened_itself_is_stopped_when_its_work_is_the_work_shown() -> None:
    recorded: list[Entry] = []
    brain, keys = _built(VirtualClock(), recorded.append)
    _took(brain, "n1", NOTICE)
    (notified,) = brain._claude_turns.opened_itself
    # No turn of hands' is in flight: the notification's is stopped all the same, so the user is never locked out by it.
    assert brain.interrupt(notified) is True
    await until(lambda: "escape" in keys.pressed)
    # A turn of no kind Claude Code opens itself, and none at all, is not the brain's to stop on its own.
    assert brain.interrupt(None) is False
    # Told, the turn the Escape stopped is over, and the stop's Ctrl-C goes.
    _told(brain, "n1", ["n1"])
    await brain.drained()
    assert keys.pressed == ["escape", "ctrl_c"]


# The two StopFailures Claude Code 2.1.308 ends a turn with when the brain's login expired (docs/claude-code-behavior.md).
UNREFRESHED = StopFailed(
    "invalid_request", "Login expired · Run /login to sign in again, or re-authenticate your Anthropic profile"
)
REFRESH_REFUSED = StopFailed("authentication_failed", "Login expired · Please run /login")


def _login_reports(recorded: Sequence[Entry]) -> list[LoginReported]:
    """Each line the brain recorded as what it reports of its login changed."""
    return [entry for entry in recorded if isinstance(entry, LoginReported)]


@pytest.mark.parametrize(
    "stop",
    [UNREFRESHED, REFRESH_REFUSED, StopFailed("authentication_failed", None)],
    ids=["no refresh", "refresh refused", "authentication failed without narration"],
)
async def test_a_turn_told_with_an_expired_login_ends_as_one_and_the_brain_reports_it(stop: StopFailed) -> None:
    recorded: list[Entry] = []
    brain = _owning(VirtualClock(), recorded.append)
    turn = await _typed_turn(brain, "hello")
    _took(brain, "p1", "hello")
    _told(brain, "p1", ("p1",), ending=ToldByStop("Done.", stop))
    assert (turn.answered.result(), _login_reports(recorded), brain.degraded()) == (
        BrainAnswered(PromptId("p1"), LoginExpired(stop)),
        [LoginReported(("p1",), str(LoginExpired(stop)))],
        (heartbeat.LOGIN_EXPIRED,),
    )


async def test_a_turn_told_with_another_failure_ends_with_it_as_claude_code_said_it() -> None:
    recorded: list[Entry] = []
    brain = _owning(VirtualClock(), recorded.append)
    turn = await _typed_turn(brain, "hello")
    _took(brain, "p1", "hello")
    _told(
        brain,
        "p1",
        ("p1",),
        ending=ToldByStop("Done.", lost := StopFailed("server_error", "API Error: Connection lost mid-response.")),
    )
    assert (turn.answered.result(), _login_reports(recorded), brain.degraded()) == (
        BrainAnswered(PromptId("p1"), lost),
        [],
        (),
    )


async def test_a_turn_claude_code_failed_with_an_expired_login_degrades_hands_saying_so() -> None:
    # Through the StopFailure hook Claude Code posts as it ends the turn.
    brain, keys = _built(VirtualClock())
    turn = await _typed_turn(brain, "hello")
    await brain.posted("UserPromptSubmit", _hooked("UserPromptSubmit", "p1", prompt="hello"))
    before = brain.degraded()
    await brain.posted(
        "StopFailure",
        _hooked(
            "StopFailure", "p1", error=REFRESH_REFUSED.kind, last_assistant_message="Login expired · private@example.org"
        ),
    )
    assert (before, turn.answered.result(), brain.degraded()) == (
        (),
        BrainAnswered(PromptId("p1"), LoginExpired(StopFailed("authentication_failed", None))),
        (heartbeat.LOGIN_EXPIRED,),
    )

    fresh = await _typed_turn(brain, "and now?")
    await brain.posted("UserPromptSubmit", _hooked("UserPromptSubmit", "p2", prompt="and now?"))
    await brain.posted("Stop", _hooked("Stop", "p2", last_assistant_message="Ready.", stop_hook_active=False))
    assert fresh.answered.result() == BrainAnswered(PromptId("p2"), None)
    assert keys.pressed == [" hello", " and now?"]
    assert brain.degraded() == ()


async def test_the_brain_reports_the_login_as_the_latest_turn_claude_code_ended_said_it() -> None:
    """A turn Claude Code ended, answered or failed another way, says the login is no longer reported expired; one no
    telling ended shows nothing of it, so the report before it stands."""
    recorded: list[Entry] = []
    brain = _owning(VirtualClock(), recorded.append)
    _took(brain, "n1", NOTICE)
    _told(brain, "n1", ("n1",), ending=ToldByStop("Done.", UNREFRESHED))
    _took(brain, "n2", NOTICE)
    _told(brain, "n2", ("n2",))
    _took(brain, "n3", NOTICE)
    _told(brain, "n3", ("n3",), ending=ToldByStop("Done.", REFRESH_REFUSED))
    # Ended with no telling, as the brain's exit ends every turn open.
    _took(brain, "n4", NOTICE)
    brain._claude_turns.failed(BrainGone("the brain exited"))
    stood = brain.degraded()
    _took(brain, "n5", NOTICE)
    _told(brain, "n5", ("n5",), ending=ToldByStop("Done.", StopFailed("server_error", "API Error: 529 Overloaded")))
    assert (_login_reports(recorded), stood, brain.degraded()) == (
        [
            LoginReported(("n1",), str(LoginExpired(UNREFRESHED))),
            LoginReported(("n2",), None),
            LoginReported(("n3",), str(LoginExpired(REFRESH_REFUSED))),
            LoginReported(("n5",), None),
        ],
        (heartbeat.LOGIN_EXPIRED,),
        (),
    )


async def test_hands_check_says_the_login_the_running_brain_reported_expired_until_a_later_turn_says_otherwise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Through the heartbeat, the one way `hands check` learns of the running daemon: with every child refused, so no
    Claude Code is started to learn it."""
    home = Home(tmp_path / "home")
    laid_out(home)
    clock = VirtualClock()
    heart = heartbeat.Heart(
        home.status, os.getpid(), clock.wall(), heartbeat.HEARTBEAT, kick_watchdog=lambda: None, clock=clock
    )
    brain = _owning(clock)

    def checked() -> readiness.Finding:
        heart.beat("running", None, 0, listening=False, degraded=brain.degraded())
        # Judged as `look` judges the hands it finds running, on the brain's own clock.
        children = FakeChildren(clock)
        found = readiness.configured(
            children,
            home,
            LAID_OUT,
            UNMANAGED,
            {},
            heartbeat.judge(home.status, heartbeat.read(home.status), clock.wall(), alive=True),
        )
        assert children.asked == []
        return found

    _took(brain, "n1", NOTICE)
    _told(brain, "n1", ("n1",), ending=ToldByStop("Done.", REFRESH_REFUSED))
    assert checked() == readiness.Missing(
        "brain's login expired",
        "the brain's login has expired, so every turn fails",
        "`hands login`, then `hands restart`",
    )
    # Answered since: its Claude Code is asked again, as with no hands running.
    asked: list[Runnable] = []

    def asking(_children: object, _llm: object, _home: object, _environment: object, brain: Runnable) -> object:
        asked.append(brain)
        raise Rejected("asked")

    monkeypatch.setattr(readiness, "resolve", asking)
    _took(brain, "n2", NOTICE)
    _told(brain, "n2", ("n2",))
    assert (checked(), len(asked)) == (
        readiness.Missing("brain cannot reach its model", "hands has no model to talk with", "asked"),
        1,
    )


async def test_a_turn_only_the_transcripts_record_told_leaves_the_report_as_it_was_and_each_change_is_a_line() -> None:
    """An interrupt's record, whoever pressed the key, says nothing of how Claude Code would have ended the turn."""
    recorded: list[Entry] = []
    brain = _owning(VirtualClock(), recorded.append)
    _took(brain, "n1", NOTICE)
    _told(brain, "n1", ("n1",), ending=ToldByStop("Done.", UNREFRESHED))
    _took(brain, "n2", NOTICE)
    _told(brain, "n2", ("n2",), ending=ToldByRecord())
    _took(brain, "n3", NOTICE)
    _told(brain, "n3", ("n3",))
    assert _login_reports(recorded) == [
        LoginReported(("n1",), str(LoginExpired(UNREFRESHED))),
        LoginReported(("n3",), None),
    ]


async def test_a_task_result_ctrl_c_cleared_from_claude_codes_queue_ends_its_turn_unran_and_holds_no_turn_after_it() -> (
    None
):
    recorded: list[Entry] = []
    clock = VirtualClock()
    brain, keys = _built(clock, recorded.append)
    _took(brain, "n1", NOTICE)
    # A second result waits as the first is told: it runs as the turn behind, which no hook opens.
    _told(brain, "n1", ["n1"], waiting=(NOTICE,))
    (behind,) = brain._claude_turns.opened_itself
    assert brain.interrupt(behind) is True
    await brain.drained()
    # Ctrl-C cleared it before it ran: no telling will end it, so the clear does, and nothing is left open to wait on.
    assert ("ctrl_c" in keys.pressed, type(behind.ended.exception()), brain._claude_turns.open) == (
        True,
        process.Unran,
        (),
    )
    turn = asyncio.ensure_future(brain.ask("and now?", unasked))
    await passed(clock, SETTLE_SECONDS)
    await until(lambda: " and now?" in keys.pressed)
    turn.cancel()


async def test_a_telling_of_no_turn_names_no_turn_behind() -> None:
    brain = _owning(VirtualClock())
    _took(brain, "n1", NOTICE)
    turn = await _typed_turn(brain, "hello")
    _took(brain, "n1", "hello", queued=True)
    _told(brain, "n1", ["n1"], waiting=("hello",))
    (behind,) = brain._claude_turns.open
    assert brain.answering() is behind
    # A telling that goes by no id ends nothing: the typed words still wait to be answered by the turn they run as.
    _told(brain, None, [])
    assert (behind.ended.done(), behind.ids, turn.answered.done()) == (False, frozenset(), False)


async def test_a_brain_prompt_hook_that_does_not_parse_fails_every_turn_open_as_the_order_lost(
    errors: list[str],
) -> None:
    brain = _owning(VirtualClock())
    turn = await _typed_turn(brain, "hello")
    _took(brain, "p1", "hello")
    await brain.posted("UserPromptSubmit", b"{not json")
    with pytest.raises(process.OrderLost):
        turn.answered.result()
    assert brain._claude_turns.open == ()
    assert taken(errors) == [f"the brain lost the order of its turns: {turn.answered.exception()}"]


async def test_a_brain_stop_answered_past_its_bound_fails_every_turn_open(errors: list[str]) -> None:
    # Decided in its hold, but answered later than hands has to: Claude Code may have gone on, so its order is not trusted.
    clock = VirtualClock()
    brain = _owning(clock, reader=_heard_late(clock))
    turn = await _typed_turn(brain, "hello")
    _took(brain, "p1", "hello")
    _took(brain, "n1", NOTICE)
    (notified,) = brain._claude_turns.opened_itself
    await brain.posted("Stop", _hooked("Stop", "p1", last_assistant_message="Hi.", stop_hook_active=False))
    # The turn it told is answered; the one still open is not trusted to be the one Claude Code runs next.
    assert turn.answered.result() == BrainAnswered(PromptId("p1"), None)
    with pytest.raises(process.OrderLost, match="the Stop hook of p1 was answered in"):
        notified.ended.result()
    assert taken(errors) == [f"the brain lost the order of its turns: {notified.ended.exception()}"]


async def test_a_notification_that_opens_while_a_turn_waits_for_the_input_is_never_escaped_for_it() -> None:
    recorded: list[Entry] = []
    clock = VirtualClock()
    brain, keys = _built(clock, recorded.append)
    await brain._input.acquire()
    asking = asyncio.ensure_future(brain.ask("and now?", unasked))
    await until(lambda: brain._turn is not None)
    # Past the ask, waiting on the input: Claude Code opens a turn of its own meanwhile.
    _took(brain, "n1", NOTICE)
    brain._input.release()
    # Typed into Claude Code's queue behind it, with nothing pressed to stop it.
    await passed(clock, SETTLE_SECONDS)
    await until(lambda: keys.pressed == [" and now?"])
    asking.cancel()


async def test_a_brain_stop_released_by_shutdown_loses_no_order() -> None:
    brain = _owning(VirtualClock())
    _took(brain, "n1", NOTICE)
    stop = Stopped(
        SessionId(SESSION),
        "done",
        mode=None,
        prompt=PromptId("n1"),
        again=False,
        heard=Stamp(0),
        request=RequestId("r"),
    )
    brain._ordered(SimpleNamespace(happened=stop), "released", 0.0)
    assert len(brain._claude_turns.open) == 1


async def test_stopping_a_notification_turn_stops_the_turn_typed_behind_it_before_it_was_taken() -> None:
    recorded: list[Entry] = []
    brain, keys = _built(VirtualClock(), recorded.append)
    _took(brain, "n1", NOTICE)
    (notified,) = brain._claude_turns.opened_itself
    # Typed behind the notification, and not yet taken, as the user stops the notification's work shown: the stop's keys
    # wait for the input, which is the turn's until Claude Code takes it.
    turn = await _typed_turn(brain, "and now?")
    assert brain.interrupt(notified) is True
    _took(brain, "n1", "and now?", queued=True)
    # Its words waited behind the turn stopped, and Ctrl-C cleared them: the turn ends stopped, never left waiting.
    await brain.drained()
    assert (turn.answered.result(), "escape" in keys.pressed, brain._claude_turns.open) == (BrainStopped(), True, ())


async def test_a_telling_of_a_turn_already_over_ends_no_turn_behind() -> None:
    brain = _owning(VirtualClock())
    turn = await _typed_turn(brain, "hello")
    _took(brain, "p1", "hello")
    _told(brain, "p1", ["p1"], waiting=(NOTICE,))
    (behind,) = brain._claude_turns.open
    # Told again, as another Stop hook's block re-tells it: the turn is over, and the result waiting is not named by it.
    _told(brain, "p1", ["p1"])
    assert (turn.answered.result(), behind.ended.done(), behind.ids) == (
        BrainAnswered(PromptId("p1"), None),
        False,
        frozenset(),
    )


async def test_words_queued_while_which_turn_runs_is_unknown_take_no_turn_for_the_one_running(
    errors: list[str],
) -> None:
    brain = _owning(VirtualClock())
    await _typed_turn(brain, "hello")
    _took(brain, "p1", "hello")
    brain._lost("a test")
    # Claude Code may still run p1: a task result queued now runs behind it, never as the turn its requests are of.
    _took(brain, "p1", NOTICE, queued=True)
    assert brain.current() is None
    _took(brain, "p2", "next")
    assert brain.current() is not None
    assert brain.current().ids == {"p2"}
    assert taken(errors) == ["the brain lost the order of its turns: a test"]


async def test_a_turn_is_typed_only_once_the_brains_screen_shows_its_prompt_in_place_of_a_dialog() -> None:
    recorded: list[Entry] = []
    clock = VirtualClock()
    brain, keys = _built(clock, recorded.append)
    keys.claude_code.at_dialog()
    asking = asyncio.ensure_future(brain.ask("and now?", unasked))
    # Looked at four times over, the screen still shows the dialog: a dialog would drop the paste, so nothing goes in.
    for _ in range(3):
        await passed(clock, LOOK_SECONDS)
    await clock.sleeping(clock.at + LOOK_SECONDS)
    assert (keys.looked, keys.pressed) == (4, [])
    # The dialog is answered at Claude Code's own keyboard, and the prompt takes its place.
    keys.claude_code.key("Escape")
    clock.advance(LOOK_SECONDS)
    await passed(clock, SETTLE_SECONDS)
    await until(lambda: keys.pressed == [" and now?"])
    asking.cancel()


def _session_hook(event: str, session: str, **fields: object) -> bytes:
    """A start or an end of `session` in the brain's Claude Code, as Claude Code fills it."""
    return json.dumps(
        {
            "hook_event_name": event,
            "session_id": session,
            "transcript_path": str(_transcript(CONFIG, session)),
            "cwd": CWD,
            **fields,
        }
    ).encode()


async def _moving(config_dir: Path, recorded: list[Entry], reader: type[Reader] = Reader) -> Brain:
    """A brain launched in b1 long since, holding its conversation under `config_dir`, with a turn in flight as p1, read
    by `reader`."""
    brain, _ = await _in_turn(recorded.append, unasked, config_dir, reader)
    return brain


@pytest.mark.parametrize(("reason", "entered"), [("clear", "b2"), ("resume", "b0")])
async def test_a_clear_or_a_resume_ends_the_turn_running_and_the_brain_answers_in_the_session_it_moved_to(
    tmp_path: Path, reason: str, entered: str
) -> None:
    recorded: list[Entry] = []
    brain = await _moving(tmp_path, recorded)
    (running,) = brain._claude_turns.open
    await brain.posted("SessionEnd", _session_hook("SessionEnd", SESSION, reason=reason))
    # The leaving ends what ran there, visibly, before Claude Code starts the next session.
    with pytest.raises(process.SessionLeft, match=f"ended its session b1 \\({reason}\\)"):
        running.ended.result()
    await brain.posted("SessionStart", _session_hook("SessionStart", entered, source=reason))
    assert brain._session.id() == SessionId(entered)
    assert process.held(tmp_path).read_text() == f"{entered}\n"
    [moved] = events(recorded, "brain.session")
    assert (moved.outcome, moved.facts) == ("ok", {"left": SESSION, "entered": entered, "source": reason})
    # What the session left still posts is the brain's all the same: answered as its hooks are, and nothing is lost by it.
    assert (
        await brain.posted("Stop", _hooked("Stop", "p1", last_assistant_message="Late.", stop_hook_active=False)) == {}
    )
    # The session left stays ended: the brain's process is in the one it moved to alone.
    assert brain._sessions.live_ids() == [SessionId(entered)]
    # The turn the leaving ended, then the leaving.
    assert [entry.event for entry in recorded if isinstance(entry, WideEvent) and entry.event != "applied"] == [
        "brain.turn",
        "brain.session",
    ]


async def test_a_start_of_the_session_the_brain_is_in_leaves_the_turn_running_there(tmp_path: Path) -> None:
    # A compaction starts the session again: nothing is left, so nothing ends.
    recorded: list[Entry] = []
    brain = await _moving(tmp_path, recorded)
    (running,) = brain._claude_turns.open
    await brain.posted("SessionStart", _session_hook("SessionStart", SESSION, source="compact"))
    assert brain._claude_turns.open == (running,)
    assert not running.ended.done()
    [started] = events(recorded, "brain.session")
    assert started.facts == {"left": SESSION, "entered": SESSION, "source": "compact"}


async def test_a_start_that_does_not_parse_is_one_event_and_leaves_the_brain_adrift(
    tmp_path: Path, errors: list[str]
) -> None:
    recorded: list[Entry] = []
    brain = await _moving(tmp_path, recorded)
    assert await brain.posted("SessionStart", b"{not json") == {}
    [unread] = events(recorded, "brain.unread")
    assert unread.facts == {"hook": "SessionStart"}
    assert unread.outcome == "failed"
    # Which conversation Claude Code is in is not guessed: the brain's run ends, saying the start was unread.
    with pytest.raises(process.Adrift, match="SessionStart hook does not parse"):
        brain._adrift.result()
    [adrift] = taken(errors)
    assert adrift.startswith("the brain is adrift: the brain's SessionStart hook does not parse")


async def _broken_reading(_reader: Reader) -> None:
    raise OSError(5, "Input/output error")


def _starting(
    clock: VirtualClock,
    config_dir: Path,
    reading: Callable[[Reader], Awaitable[None]] = _unread,
    record: Record = lambda _entry: None,
) -> tuple[asyncio.Future[None], Brain, "_Keys"]:
    """A brain built as its launch builds it, waiting on its own start for START_SECONDS from now on `clock`."""
    brain, keys = _built(clock, record, config_dir=config_dir, reading=reading)
    return asyncio.ensure_future(brain.started(Bound(clock.now(), process.START_SECONDS))), brain, keys


# Each ending but the deadline ends the wait with the clock where it stood, as nothing here moves it. hands failing to read
# the brain is no conversation that cannot come up, which its launch would let go.
@pytest.mark.parametrize("reading", [_unread, _broken_reading])
async def test_a_launch_is_up_the_moment_claude_code_posts_its_start_however_hands_reads_it(
    tmp_path: Path, reading: Callable[[Reader], Awaitable[None]]
) -> None:
    starting, brain, _ = _starting(VirtualClock(), tmp_path, reading)
    await brain.posted("SessionStart", _session_hook("SessionStart", SESSION, source="startup"))
    await until(starting.done)
    starting.result()


async def test_a_launch_whose_start_does_not_parse_fails_the_moment_it_is_posted(
    tmp_path: Path, errors: list[str]
) -> None:
    starting, brain, _ = _starting(VirtualClock(), tmp_path)
    await brain.posted("SessionStart", b"{not json")
    await until(starting.done)
    with pytest.raises(Unstartable, match="SessionStart hook does not parse"):
        starting.result()
    assert len(taken(errors)) == 1


async def test_a_launch_whose_claude_code_ends_before_its_start_fails_the_moment_it_ends_saying_how_when_and_what_its_launch_wrote(
    tmp_path: Path,
) -> None:
    recorded: list[Entry] = []
    clock = VirtualClock()
    starting, _, keys = _starting(clock, tmp_path, record=recorded.append)
    clock.advance_to(2.5)
    keys.err = "fritter: hands' socket is gone"
    keys.exit.set_result(HungUp(Signalled(signal.SIGHUP)))
    await until(starting.done)
    with pytest.raises(Unstartable) as unstartable:
        starting.result()
    assert (
        str(unstartable.value)
        == "the brain's tmux pane was closed under it, and the brain was ended by SIGHUP while the brain's Claude Code had posted no start of its session, 2.5s into its start; its stderr: fritter: hands' socket is gone"
    )
    assert _carrying(DRAWN, recorded, str(unstartable.value)) == []


async def test_a_launch_that_fails_says_hands_reading_of_it_failed_too(tmp_path: Path) -> None:
    starting, _, keys = _starting(VirtualClock(), tmp_path, _broken_reading)
    keys.exit.set_result(Exited(1))
    await until(starting.done)
    with pytest.raises(Unstartable) as unstartable:
        starting.result()
    assert (
        str(unstartable.value)
        == f"{brain_ended(Exited(1))} while hands' reading of the brain had failed (OSError: [Errno 5] Input/output error), and the brain's Claude Code had posted no start of its session, 0.0s into its start"
    )
    # Its frames are the launch's to keep, with the reader's where it failed.
    assert isinstance(unstartable.value.__cause__, OSError)


async def test_a_brain_whose_reading_failed_raises_it_to_whoever_waits_on_it_while_it_runs(tmp_path: Path) -> None:
    brain, _ = _built(VirtualClock(), config_dir=tmp_path, reading=_broken_reading)
    with pytest.raises(OSError, match="Input/output error"):
        await brain.exited()


async def test_a_launch_that_hears_nothing_fails_at_its_deadline_saying_what_it_waited_for(tmp_path: Path) -> None:
    recorded: list[Entry] = []
    clock = VirtualClock()
    starting, _, _ = _starting(clock, tmp_path, record=recorded.append)
    await clock.sleeping(process.START_SECONDS)
    assert not starting.done()
    clock.advance_to(process.START_SECONDS)
    with pytest.raises(Unstartable) as unstartable:
        await starting
    assert (
        str(unstartable.value)
        == f"the brain's Claude Code had posted no start of its session after {process.START_SECONDS:.0f}s"
    )
    assert _carrying(DRAWN, recorded, str(unstartable.value)) == []


# What the brain's pane's process wrote as fritter ended, what fritter wrote of how its Claude Code ended, who took the
# workspace's claim, the pane where it ran, and whether hands killed its pane. Who hung the pane up is its process's to say, as the hangup came:
# hands, as it told the process first, or anything else.
@pytest.mark.parametrize(
    ("written", "ended", "taker", "killed", "ending"),
    [
        ("exited 0\n", "exited 0\n", "pane", False, Exited(0)),
        # A Claude Code killed by a signal, and one that exited with the code fritter says that signal with, told apart.
        ("exited 137\n", "signalled 9\n", "pane", False, Signalled(signal.SIGKILL)),
        ("exited 137\n", "exited 137\n", "pane", False, Exited(137)),
        ("exited 129 hungup\n", "signalled 1\n", "pane", False, HungUp(Signalled(signal.SIGHUP))),
        ("exited 0 stopped\n", "exited 0\n", "pane", False, StoppedByHands(Exited(0))),
        # The pane's process wrote fritter's status before the kill reached it.
        ("exited 129 stopped\n", "signalled 1\n", "pane", True, StoppedByHands(Signalled(signal.SIGHUP))),
        ("exited 3\n", "exited 3\n", "pane", True, Exited(3)),
        # fritter wrote nothing of its Claude Code: its status is its own, its failure's code, or a signal that ended
        # it, told apart from the code a shell says that signal with.
        ("exited 125\n", None, "pane", False, FritterEnded(Exited(125))),
        ("signalled 9 hungup\n", None, "pane", False, HungUp(FritterEnded(Signalled(signal.SIGKILL)))),
        ("exited 137 hungup\n", None, "pane", False, HungUp(FritterEnded(Exited(137)))),
        # fritter could not be started, which its pane's process says why of in its stderr.
        ("unstarted\n", None, "pane", False, FritterUnstarted()),
        (None, None, "pane", False, NoStatus()),
        (None, None, "pane", True, KilledByHands()),
        (None, None, None, False, NeverRan()),
        # The claim says who took it: hands, or its lifeline at hands' end, before the pane, which then never ran.
        (None, None, "hands", False, NeverRan()),
        (None, None, "lifeline", False, NeverRan()),
    ],
)
def test_how_the_brain_ended_is_read_once_from_what_its_pane_and_fritter_wrote_and_whether_hands_killed_it(
    written: str | None, ended: str | None, taker: str | None, killed: bool, ending: BrainEnding
) -> None:
    assert brain_ending(written, ended, taker, killed) == ending


@pytest.mark.parametrize(
    "written",
    [
        "",
        "exited 0",
        "0\n",
        "hungup\n",
        "exited 0 hungup extra\n",
        "exited 1000\n",
        "exited 0 stopping\n",
        "killed 9\n",
        "signalled 200\n",
        "unstarted stopped\n",
    ],
)
def test_a_status_the_brains_pane_never_writes_is_read_as_unreadable(written: str) -> None:
    # No signal is numbered 200.
    assert brain_ending(written, None, "pane", False) == Unreadable(pane.Told.STATUS, written)


@pytest.mark.parametrize("ended", ["", "exited\n", "signalled 9", "killed 9\n", "signalled 200\n", "exited 3 hungup\n"])
def test_an_ending_fritter_never_writes_is_read_as_unreadable(ended: str) -> None:
    assert brain_ending("exited 0\n", ended, "pane", False) == Unreadable(pane.Told.ENDED, ended)


@pytest.mark.parametrize("taker", ["", "pane\n", "fritter", Unread("[Errno 22] Invalid argument")])
def test_a_claim_that_names_no_taker_or_cannot_be_read_is_read_as_unreadable(taker: str | Unread) -> None:
    # Read only where the pane's process wrote no status: whether it ran is the claim's to say.
    assert brain_ending(None, None, taker, False) == Unreadable(pane.Told.CLAIMED, taker)


def test_a_file_of_the_brains_ending_that_cannot_be_read_is_unreadable_saying_why() -> None:
    unread = Unread("[Errno 13] Permission denied")
    assert (brain_ending(unread, None, "pane", False), brain_ending("exited 0\n", unread, "pane", False)) == (
        Unreadable(pane.Told.STATUS, unread),
        Unreadable(pane.Told.ENDED, unread),
    )


async def test_a_brain_whose_pane_wrote_a_status_hands_cannot_read_ends_its_turn_in_flight_and_fails_its_run() -> None:
    recorded: list[Entry] = []
    clock = VirtualClock()
    brain, keys = _built(clock, recorded.append)
    asking = asyncio.ensure_future(brain.ask("hello", unasked))
    await passed(clock, SETTLE_SECONDS)
    await until(lambda: keys.pressed == [" hello"])
    keys.exit.set_result(Unreadable(pane.Told.STATUS, "garbled\n"))
    with pytest.raises(
        BrainGone, match=re.escape("the brain's pane's status is one hands cannot read: 'garbled' before it answered")
    ):
        await asking
    [ran] = events(recorded, "brain.run")
    assert (ran.outcome, ran.error, ran.facts["ending"], ran.facts["status"]) == (
        "failed",
        "the brain's pane's status is one hands cannot read: 'garbled'",
        "unreadable",
        "garbled",
    )


@pytest.mark.parametrize(
    ("ending", "said", "facts"),
    [
        (Exited(3), "the brain exited 3", {"ending": "exited", "exit_code": 3}),
        (Exited(137), "the brain exited 137", {"ending": "exited", "exit_code": 137}),
        (Signalled(signal.SIGKILL), "the brain was ended by SIGKILL", {"ending": "signalled", "signal": "SIGKILL"}),
        (
            FritterEnded(Exited(125)),
            "fritter exited 125 without saying how the brain ended",
            {"ending": "fritter_ended", "fritter_exit_code": 125},
        ),
        (
            FritterEnded(Signalled(signal.SIGKILL)),
            "fritter was ended by SIGKILL without saying how the brain ended",
            {"ending": "fritter_ended", "fritter_signal": "SIGKILL"},
        ),
        (FritterUnstarted(), "the brain's pane could not start fritter", {"ending": "fritter_unstarted"}),
        (
            StoppedByHands(Signalled(signal.SIGHUP)),
            "the brain was stopped by hands, and the brain was ended by SIGHUP",
            {"ending": "stopped", "signal": "SIGHUP"},
        ),
        (
            KilledByHands(),
            f"the brain was killed by hands, not having ended {process.STOP_SECONDS:.0f}s after hands ended its session",
            {"ending": "killed"},
        ),
        (
            HungUp(Exited(0)),
            "the brain's tmux pane was closed under it, and the brain exited 0",
            {"ending": "hung_up", "exit_code": 0},
        ),
        (
            HungUp(FritterEnded(Signalled(signal.SIGKILL))),
            "the brain's tmux pane was closed under it, and fritter was ended by SIGKILL without saying how the brain ended",
            {"ending": "hung_up", "fritter_signal": "SIGKILL"},
        ),
        (NoStatus(), "the brain's pane ended without a status from its process", {"ending": "no_status"}),
        (NeverRan(), "the brain's pane never ran", {"ending": "never_ran"}),
        (
            Unreadable(pane.Told.ENDED, Unread("[Errno 5] Input/output error")),
            "the brain's fritter's record of how its Claude Code ended could not be read: [Errno 5] Input/output error",
            {"ending": "unreadable", "ended_unread": "[Errno 5] Input/output error"},
        ),
        # A pane hands could not kill, let go of, with nothing said of the brain's own end.
        (
            Unkilled("its group (4242) could not be killed: [Errno 1] Operation not permitted"),
            f"hands let go of the brain's pane, which had not ended {process.STOP_SECONDS:.0f}s after hands ended its session: its group (4242) could not be killed: [Errno 1] Operation not permitted",
            {
                "ending": "unkilled",
                "unkilled": "its group (4242) could not be killed: [Errno 1] Operation not permitted",
            },
        ),
    ],
)
async def test_the_brains_run_says_how_it_ended_and_what_its_launch_wrote_to_stderr(
    ending: BrainEnding, said: str, facts: dict[str, object]
) -> None:
    recorded: list[Entry] = []
    brain, keys = _built(VirtualClock(), recorded.append)
    keys.err = "fritter: a warning of its own"
    keys.exit.set_result(ending)
    assert await brain.exited() == ending
    assert brain_ended(ending) == said
    [ran] = events(recorded, "brain.run")
    assert ran.facts == {"pid": 4241, **facts, "err": "fritter: a warning of its own"}


async def test_the_brains_run_says_the_lifeline_it_lost_and_its_shutdown_what_its_stop_could_not_do(
    tmp_path: Path,
) -> None:
    recorded: list[Entry] = []
    (tmp_path / "sockets").mkdir()
    brain, keys = _built(VirtualClock(), recorded.append, sockets=tmp_path / "sockets")
    # A pane that wrote nothing to its stderr, and a lifeline lost while the brain ran.
    keys.err = ""
    keys.lifeline_lost = "exited 137"
    keys.exit.set_result(Exited(0))
    assert await brain.exited() == Exited(0)
    # And each step its stop could not take.
    gone = "[Errno 2] No such file or directory"
    keys.unfinished = Unfinished(
        untold=gone,
        unclaimed=gone,
        unended="error connecting to /tmp/tmux-501/default (Permission denied)",
        unstopped="unreaped after 2s",
    )
    await brain.stop()
    [ran], [shutdown] = events(recorded, "brain.run"), events(recorded, "brain.shutdown")
    assert (ran.facts, shutdown.facts) == (
        {"pid": 4241, "ending": "exited", "exit_code": 0, "err": "", "lifeline_lost": "exited 137"},
        {
            "interrupted": False,
            "waited_on": 0,
            "waited_after_exit": 0,
            "stop_untold": gone,
            "claim_untaken": gone,
            "session_unended": "error connecting to /tmp/tmux-501/default (Permission denied)",
            "lifeline_unstopped": "unreaped after 2s",
        },
    )


async def test_the_brains_run_says_its_stderr_could_not_be_read_and_still_ends_its_turns() -> None:
    recorded: list[Entry] = []
    brain, keys = _built(VirtualClock(), recorded.append)
    keys.err = Unread("[Errno 5] Input/output error")
    keys.exit.set_result(Exited(0))
    assert await brain.exited() == Exited(0)
    [ran] = events(recorded, "brain.run")
    assert ran.facts == {"pid": 4241, "ending": "exited", "exit_code": 0, "err_unread": "[Errno 5] Input/output error"}


def _report(**fields: object) -> bytes:
    """The report hands' plugin posts as the brain's session starts (plugin/hooks/report.js)."""
    return json.dumps(fields).encode()


async def _reporting(
    clock: VirtualClock, config_dir: Path
) -> tuple[asyncio.Future[RunningOn | NoReport], Brain, "_Keys"]:
    """A brain whose start is applied, waiting on its plugin's report for START_SECONDS from now on `clock`."""
    starting, brain, keys = _starting(clock, config_dir)
    await brain.posted("SessionStart", _session_hook("SessionStart", SESSION, source="startup"))
    await starting
    return asyncio.ensure_future(brain.reported(Bound(clock.now(), process.START_SECONDS))), brain, keys


# The count is the session's own, whatever window its model has, and a count of zero is a count.
@pytest.mark.parametrize(("tokens", "used"), [(45_231, 45_231), (0, 0)])
async def test_the_context_used_is_the_count_claude_code_reported_never_the_window(
    tmp_path: Path, tokens: int, used: int
) -> None:
    clock = VirtualClock()
    reporting, brain, _ = await _reporting(clock, tmp_path)
    assert (
        await brain.posted(process.SESSION_START, _report(model="claude-opus-5-5", tokens=tokens, window=1_000_000))
        == {}
    )
    assert await reporting == RunningOn("claude-opus-5-5", used)
    assert clock.now() == 0.0


async def test_a_report_with_no_count_is_the_model_with_its_context_used_not_known(tmp_path: Path) -> None:
    # Claude Code counts no context before a reply has used any, and answers the window alone.
    reporting, brain, _ = await _reporting(VirtualClock(), tmp_path)
    await brain.posted(process.SESSION_START, _report(model="claude-opus-5-5"))
    assert await reporting == RunningOn("claude-opus-5-5", None)


async def test_a_brain_whose_plugin_reports_nothing_has_no_report_at_its_deadline(
    tmp_path: Path, errors: list[str]
) -> None:
    clock = VirtualClock()
    reporting, _, _ = await _reporting(clock, tmp_path)
    await clock.sleeping(process.START_SECONDS)
    assert not reporting.done()
    clock.advance_to(process.START_SECONDS)
    assert await reporting == "late"
    assert taken(errors) == [
        "the brain's Claude Code reported no model or context used by its launch's deadline: hands' plugin posted no session.start"
    ]


async def test_a_brain_whose_claude_code_ends_before_it_reports_is_unstartable_at_once(tmp_path: Path) -> None:
    # A brain gone is no brain up, whatever its start had applied: the launch fails saying so, not its deadline.
    clock = VirtualClock()
    reporting, _, keys = await _reporting(clock, tmp_path)
    keys.exit.set_result(Exited(1))
    with pytest.raises(Unstartable, match=r"while hands' plugin had posted no session.start"):
        await reporting
    assert clock.now() == 0.0


async def test_a_brain_adrift_before_it_reports_is_unstartable_at_once(tmp_path: Path, errors: list[str]) -> None:
    # A brain answering nobody is no brain up, as `started` says of one adrift before its start.
    clock = VirtualClock()
    reporting, brain, _ = await _reporting(clock, tmp_path)
    await brain.posted("SessionStart", b"{not json")
    with pytest.raises(Unstartable, match="SessionStart hook does not parse"):
        await reporting
    assert clock.now() == 0.0
    taken(errors)


async def test_a_report_that_does_not_parse_is_no_report_and_a_later_one_changes_nothing(
    tmp_path: Path, errors: list[str]
) -> None:
    clock = VirtualClock()
    reporting, brain, _ = await _reporting(clock, tmp_path)
    assert await brain.posted(process.SESSION_START, _report(tokens=45_231)) == {}
    # A report again, as a respawn of the plugin's worker raises one, changes nothing of what the start found.
    await brain.posted(process.SESSION_START, _report(model="claude-opus-5-5", tokens=45_231))
    assert await reporting == "unparsed"
    assert clock.now() == 0.0
    assert taken(errors) == ["the brain's report of its model and context used does not parse: missing field 'model'"]


async def test_a_start_from_a_source_hands_does_not_know_still_moves_the_brain(
    tmp_path: Path, errors: list[str]
) -> None:
    recorded: list[Entry] = []
    brain = await _moving(tmp_path, recorded)
    await brain.posted("SessionStart", _session_hook("SessionStart", "b2", source="teleport"))
    assert brain._session.id() == SessionId("b2")
    [moved] = events(recorded, "brain.session")
    assert moved.facts["source"] == UnknownSource("teleport")
    assert taken(errors) == [
        "SessionStart source 'teleport' is not one hands knows: the session joins as one started from scratch"
    ]


async def test_a_start_the_model_fails_to_apply_still_moves_the_brain(tmp_path: Path, errors: list[str]) -> None:
    # Claude Code moved whatever the model made of it.
    recorded: list[Entry] = []
    brain = await _moving(tmp_path, recorded, _UnhearingReader)
    await brain.posted("SessionStart", _session_hook("SessionStart", "b2", source="clear"))
    assert brain._session.id() == SessionId("b2")
    assert process.held(tmp_path).read_text() == "b2\n"
    # Said once, on its own event too: a start opens no turn, so no order is lost by it.
    assert taken(errors) == ["the brain's SessionStart hook could not be heard: RuntimeError('the model broke')"]
    [unheard] = events(recorded, "brain.unread")
    assert (unheard.facts["hook"], unheard.outcome) == ("SessionStart", "failed")


async def test_an_end_that_is_no_move_leaves_the_turn_running_to_fail_as_the_brain_exits(tmp_path: Path) -> None:
    # Its Claude Code ending, not leaving for another conversation: what it ran fails as the brain is gone.
    recorded: list[Entry] = []
    brain = await _moving(tmp_path, recorded)
    (running,) = brain._claude_turns.open
    await brain.posted("SessionEnd", _session_hook("SessionEnd", SESSION, reason="other"))
    assert not running.ended.done()


async def test_a_conversation_that_cannot_be_held_is_said_and_leaves_the_brain_adrift_in_it(
    tmp_path: Path, errors: list[str]
) -> None:
    recorded: list[Entry] = []
    unwritable = tmp_path / "a file"
    unwritable.write_text("")
    brain = await _moving(unwritable, recorded)
    await brain.posted("SessionEnd", _session_hook("SessionEnd", SESSION, reason="clear"))
    await brain.posted("SessionStart", _session_hook("SessionStart", "b2", source="clear"))
    [moved] = events(recorded, "brain.session")
    assert moved.outcome == "failed"
    assert "could not be held, so the next start of hands would resume the one held before it" in str(moved.error)
    assert brain._session.id() == SessionId("b2")
    with pytest.raises(process.Adrift, match="b2 could not be held"):
        brain._adrift.result()
    [adrift] = taken(errors)
    assert adrift.startswith("the brain is adrift: the brain's conversation b2 could not be held")


async def test_an_end_answered_past_its_bound_fails_every_turn_open_as_the_order_lost(errors: list[str]) -> None:
    # Claude Code may have entered the next session before the model heard this one end.
    clock = VirtualClock()
    brain = _owning(clock, reader=_heard_late(clock))
    turn = await _typed_turn(brain, "hello")
    _took(brain, "p1", "hello")
    await brain.posted("SessionEnd", _session_hook("SessionEnd", SESSION, reason="clear"))
    # The leaving ended the turn; answered late, which turn Claude Code opens next is not guessed either.
    with pytest.raises(process.SessionLeft):
        turn.answered.result()
    said = taken(errors)
    assert [error.split(":")[0] for error in said] == ["the brain lost the order of its turns"]
    assert "the end of session b1 was answered in" in said[0]


async def _stopping_held(brain: Brain, keys: _Keys, gate: threading.Event) -> _Turn:
    """A turn Claude Code took as p1, stopped by hands: its Escape gone, and its Ctrl-C pressed and held at `gate`."""
    keys.before["ctrl_c"] = gate.wait
    turn = await _typed_turn(brain, "hello")
    _took(brain, "p1", "hello")
    assert brain.interrupt(brain.answering()) is True
    await until(lambda: keys.pressed == [" hello", "escape", "ctrl_c"])
    return turn


async def test_a_stop_s_ctrl_c_held_in_the_keyboard_holds_the_drain() -> None:
    brain, keys = _built(VirtualClock())
    gate = threading.Event()
    try:
        turn = await _stopping_held(brain, keys, gate)
        draining = asyncio.ensure_future(brain.drained())
        await settled()
        assert not draining.done()
    finally:
        gate.set()
    # The stop's work, and the stopped turn's send, which ends with it.
    assert (await draining, turn.answered.result()) == (2, BrainStopped())


async def test_the_model_still_performing_holds_the_drain_and_work_it_keeps_meanwhile_is_waited_on() -> None:
    brain, keys = _built(VirtualClock())
    gate = threading.Event()
    keys.before["ctrl_c"] = gate.wait
    await brain._apply(Located(Membership(SessionId(SESSION), PID, Path(CWD), Path(TRANSCRIPT))))
    await _untaken(brain, "hello")
    # The drain begins with no work of the brain's own, as the model decides the untaken words taken late and has not yet
    # performed it: performed, it keeps their stop (`_took`), held at its Ctrl-C.
    draining = asyncio.ensure_future(brain.drained())
    brain._sessions.hear(Prompted(SessionId(SESSION), 0.0, "default", PromptId("p1"), "hello"))
    try:
        await until(lambda: keys.pressed == [" hello", "escape"])
        # The Escape stopped them, as the transcript's record says.
        await brain._apply(Interrupted(SessionId(SESSION), PromptId("p1"), 1.0))
        await until(lambda: keys.pressed == [" hello", "escape", "ctrl_c"])
        assert not draining.done()
    finally:
        gate.set()
    assert (await draining, brain._claude_turns.open) == (1, ())


async def test_a_key_that_fails_is_said_by_the_time_the_drain_returns(errors: list[str]) -> None:
    brain, keys = _built(VirtualClock())
    jammed = RuntimeError("the key jammed")

    def jam() -> None:
        raise jammed

    keys.before["ctrl_c"] = jam
    turn = await _typed_turn(brain, "hello")
    _took(brain, "p1", "hello")
    assert brain.interrupt(brain.answering()) is True
    await brain.drained()
    assert taken(errors) == [f"the brain's own work failed: {jammed!r}"]
    # The turn the break ends was stopped already: no key is pressed for it again.
    assert (keys.pressed, turn.answered.exception()) == ([" hello", "escape", "ctrl_c"], jammed)


@pytest.mark.parametrize("words", ["hello", NOTICE])
async def test_a_key_the_terminal_refuses_while_the_brain_runs_is_said_as_a_failure(
    errors: list[str], words: str
) -> None:
    brain, keys = _built(VirtualClock())
    refusal = Untyped("the fritter refused")

    def refused() -> None:
        raise refusal

    keys.before["escape"] = refused
    # The stop of a turn in flight, which ends with what broke it; or of one Claude Code opened itself, which holds none.
    turn = await _typed_turn(brain, words) if words == "hello" else None
    _took(brain, "p1", words)
    assert brain.interrupt(brain.answering() or brain.current()) is True
    await brain.drained()
    assert taken(errors) == [f"the brain's own work failed: {refusal!r}"]
    assert turn is None or turn.answered.exception() is refusal


async def test_a_turn_in_flight_whose_escape_is_refused_as_claude_code_s_own_turn_is_halted_ends_with_the_refusal(
    errors: list[str],
) -> None:
    brain, keys = _built(VirtualClock())
    refusal = Untyped("the fritter refused")

    def refused() -> None:
        raise refusal

    keys.before["escape"] = refused
    # The turn in flight taken, and a turn Claude Code opened itself behind it, whose work is stopped as it is shown.
    turn = await _typed_turn(brain, "hello")
    _took(brain, "p1", "hello")
    _took(brain, "n1", NOTICE)
    (notified,) = brain._claude_turns.opened_itself
    assert brain.interrupt(notified) is True
    await brain.drained()
    assert (taken(errors), turn.answered.exception(), brain.answering()) == (
        [f"the brain's own work failed: {refusal!r}"],
        refusal,
        None,
    )


async def test_a_brain_stopped_while_a_stop_of_its_own_holds_ctrl_c_ends_its_terminal_only_once_the_key_has_gone(
    tmp_path: Path,
) -> None:
    recorded: list[Entry] = []
    listener = FakeListener()
    (tmp_path / "sockets").mkdir()
    brain, keys = _built(VirtualClock(), recorded.append, listener=listener, sockets=tmp_path / "sockets")
    gate = threading.Event()
    try:
        turn = await _stopping_held(brain, keys, gate)
        stopping = asyncio.ensure_future(brain.stop())
        await settled()
        # The terminal still takes keys: the stop waits on its own work first.
        assert (stopping.done(), keys.exit.done(), listener.let_go) == (False, False, False)
        # No turn is asked of a brain being stopped, the turn in flight still running or not.
        with pytest.raises(BrainGone, match="being stopped"):
            await brain.ask("and now?", unasked)
    finally:
        gate.set()
    await stopping
    assert (keys.pressed, turn.answered.result(), keys.exit.done()) == (
        [" hello", "escape", "ctrl_c"],
        BrainStopped(),
        True,
    )
    assert (listener.let_go, (tmp_path / "sockets").exists(), brain._reading.cancelled()) == (True, False, True)
    [shutdown] = events(recorded, "brain.shutdown")
    assert (shutdown.outcome, shutdown.facts["interrupted"], shutdown.facts["waited_after_exit"]) == ("ok", True, 0)


async def test_a_brain_stop_cancelled_while_it_drains_still_ends_the_terminal_and_lets_go_of_everything(
    tmp_path: Path,
) -> None:
    recorded: list[Entry] = []
    listener = FakeListener()
    (tmp_path / "sockets").mkdir()
    brain, keys = _built(VirtualClock(), recorded.append, listener=listener, sockets=tmp_path / "sockets")
    gate = threading.Event()
    try:
        await _stopping_held(brain, keys, gate)
        stopping = asyncio.ensure_future(brain.stop())
        await settled()
        # The caller gives up on the stop while its drain waits on the held Ctrl-C.
        stopping.cancel()
        await settled()
        assert keys.exit.done() is False
    finally:
        gate.set()
    with pytest.raises(asyncio.CancelledError):
        await stopping
    # The shutdown runs on, whole, however its caller left it: a stop made again awaits that one.
    await brain.stop()
    assert (keys.exit.done(), listener.let_go, (tmp_path / "sockets").exists(), brain._reading.cancelled()) == (
        True,
        True,
        False,
        True,
    )
    assert [shutdown.outcome for shutdown in events(recorded, "brain.shutdown")] == ["ok"]


async def test_a_brain_shutdown_cancelled_while_it_drains_as_a_loop_s_end_cancels_it_still_ends_the_terminal_and_lets_go_of_everything(
    tmp_path: Path,
) -> None:
    recorded: list[Entry] = []
    listener = FakeListener()
    (tmp_path / "sockets").mkdir()
    brain, keys = _built(VirtualClock(), recorded.append, listener=listener, sockets=tmp_path / "sockets")
    gate = threading.Event()
    try:
        await _stopping_held(brain, keys, gate)
        stopping = asyncio.ensure_future(brain.stop())
        await settled()
        # The shutdown itself is cancelled while its drain waits on the held Ctrl-C, as a loop's end cancels every task.
        shutdown = brain._shutdown
        assert shutdown is not None
        shutdown.cancel()
        await settled()
    finally:
        gate.set()
    with pytest.raises(asyncio.CancelledError):
        await stopping
    assert (keys.exit.done(), listener.let_go, (tmp_path / "sockets").exists(), brain._reading.cancelled()) == (
        True,
        True,
        False,
        True,
    )
    # The pane is ended all the same, as the brain's run says.
    [ended], [ran] = events(recorded, "brain.shutdown"), events(recorded, "brain.run")
    assert (ended.outcome, ran.facts["ending"]) == ("cancelled", "stopped")


async def test_a_turn_in_flight_as_the_brain_stops_ends_stopped_before_its_terminal_is_ended(tmp_path: Path) -> None:
    recorded: list[Entry] = []
    clock = VirtualClock()
    (tmp_path / "sockets").mkdir()
    brain, keys = _built(clock, recorded.append, sockets=tmp_path / "sockets")
    asking = asyncio.ensure_future(brain.ask("hello", unasked))
    await passed(clock, SETTLE_SECONDS)
    await until(lambda: keys.pressed == [" hello"])
    _took(brain, "p1", "hello")
    ended: list[bool] = []
    keys.before["ctrl_c"] = lambda: ended.append(keys.exit.done())
    await brain.stop()
    assert (await asking, ended) == (BrainStopped(), [False])
    # No turn is asked of a brain that has ended.
    with pytest.raises(BrainGone, match=f"^{re.escape(brain_ended(StoppedByHands(Exited(0))))} before it was asked$"):
        await brain.ask("and now?", unasked)
    [turn] = events(recorded, "brain.turn")
    assert (turn.outcome, turn.facts["stopped"], turn.facts["taken"]) == ("ok", True, "p1")


async def test_a_stopped_turn_ends_with_the_id_it_was_told_under_however_far_the_model_reads_ahead_of_its_telling() -> (
    None
):
    # [LAW:no-ambient-temporal-coupling] the model has decided the stopped turn told, and the telling is still to be
    # performed: the turn is over only once the telling is heard, under its id, and the stop's Ctrl-C goes only then.
    recorded: list[Entry] = []
    # A telling the model decided is performed only once the test lets it, and what is decided after it waits.
    performing = asyncio.Event()
    brain, keys = _built(VirtualClock(), recorded.append, changes=_ComparedOnGate(performing))
    # Each stop key as it is pressed, with whether the telling was performed by then.
    pressed: list[tuple[Keystroke, bool]] = []
    keys.before["escape"] = lambda: pressed.append(("escape", performing.is_set()))
    keys.before["ctrl_c"] = lambda: pressed.append(("ctrl_c", performing.is_set()))
    await brain._apply(Located(Membership(SessionId(SESSION), PID, Path(CWD), Path(TRANSCRIPT))))
    turn = await _typed_turn(brain, "wait")
    await brain._apply(Prompted(SessionId(SESSION), 0.0, "default", PromptId("p1"), "wait"))
    assert brain.interrupt(brain.answering()) is True
    await until(lambda: "escape" in keys.pressed)
    # Claude Code stops what the Escape stopped: the model decides the turn told, and its telling waits to be performed.
    interrupted = asyncio.ensure_future(_interrupted(brain, "p1"))
    await until(brain._all_told)
    performing.set()
    await interrupted
    await brain.drained()
    # The stop's Ctrl-C, emptying the input, went once Claude Code had acted on the Escape, as the model heard it: after
    # the telling, never while it waited, and before the turn was answered.
    assert (turn.answered.result(), pressed) == (BrainStopped(), [("escape", False), ("ctrl_c", True)])
    [ended] = events(recorded, "brain.turn")
    assert (ended.outcome, ended.facts["stopped"], ended.facts["taken"], ended.facts["told"]) == (
        "ok",
        True,
        "p1",
        "p1",
    )
    # [LAW:nothing-unseen] the stop's clear is its own event: for a turn, no wait to space its Ctrl-C from one before, and
    # how long Claude Code took to stop what it ran.
    [clear] = events(recorded, "brain.clear")
    assert (clear.outcome, clear.facts["for_turn"], clear.facts["spaced"]) == ("ok", True, 0.0)
    assert isinstance(clear.facts["stopped_in"], float)


# Claude Code's exit window: a Ctrl-C on an empty input arms its exit, which a second within it takes
# (docs/claude-code-behavior.md).
CLAUDE_CODE_EXIT_WINDOW = 0.8


async def test_no_stop_presses_ctrl_c_within_claude_codes_exit_window_of_the_last() -> None:
    # Two turns stopped one straight after the other, each by its Escape and Ctrl-C: the second Ctrl-C waits out Claude
    # Code's exit window from the first, so it never ends the brain.
    clock = VirtualClock()
    brain, keys = _built(clock)
    cleared: list[float] = []
    keys.before["ctrl_c"] = lambda: cleared.append(clock.now())
    first = await _typed_turn(brain, "hello")
    _took(brain, "p1", "hello")
    assert brain.interrupt(brain.answering()) is True
    await asyncio.wait({first.answered})
    second = await _typed_turn(brain, "and now?")
    _took(brain, "p2", "and now?")
    assert brain.interrupt(brain.answering()) is True
    await until(lambda: keys.pressed.count("escape") == 2)
    # The second stop waits on the brain's clock: until the clock is moved, its Ctrl-C is not pressed.
    await clock.sleeping(cleared[0] + EXIT_SECONDS)
    assert len(cleared) == 1
    clock.advance_to(cleared[0] + EXIT_SECONDS)
    await asyncio.wait({second.answered})
    await brain.drained()
    assert (first.answered.result(), second.answered.result()) == (BrainStopped(), BrainStopped())
    assert cleared[1] - cleared[0] > CLAUDE_CODE_EXIT_WINDOW


async def test_a_turn_whose_typing_fails_unexpectedly_fails_its_asker_says_so_once_and_the_next_turn_is_its_own(
    errors: list[str],
) -> None:
    recorded: list[Entry] = []
    clock = VirtualClock()
    brain, keys = _built(clock, recorded.append)
    # A typist that fails as a terminal gone from under it does: not the Untyped a stale socket raises.
    keys.jammed = OSError("jammed")
    asking = asyncio.ensure_future(brain.ask("what is running?", unasked))
    await passed(clock, SETTLE_SECONDS)
    with pytest.raises(OSError, match="jammed"):
        await asking
    await brain.drained()
    keys.jammed = None
    turn = await _typed_turn(brain, "and now?")
    _took(brain, "p1", "and now?")
    _told(brain, "p1", ["p1"])
    assert turn.answered.result() == BrainAnswered("p1", None)
    await brain.drained()
    assert taken(errors) == ["the brain's own work failed: OSError('jammed')"]
    failed, _ = events(recorded, "brain.turn")
    assert (failed.outcome, failed.error) == ("failed", "OSError: jammed")


async def test_a_stop_whose_keys_fail_unexpectedly_ends_its_turn_says_so_once_and_is_never_pressed_again(
    errors: list[str],
) -> None:
    def jammed() -> None:
        raise OSError("jammed")

    def asks(_held: Asked) -> None:
        # The turn breaks once it is taken, and the keys that would stop it are jammed.
        keys.before["escape"] = keys.before["ctrl_c"] = jammed
        raise RuntimeError("no voice")

    brain, turn = await _in_turn(lambda _entry: None, asks)
    keys = _keys(brain)
    await brain.posted("PermissionRequest", _permission_hook("p1"))
    await brain.drained()
    with pytest.raises(RuntimeError, match="no voice"):
        turn.answered.result()
    # A second stop would press Escape again, and its Ctrl-C would land inside Claude Code's exit window.
    assert (keys.pressed, taken(errors)) == (
        [" write", "escape"],
        ["the brain's own work failed: RuntimeError('no voice')", "the brain's own work failed: OSError('jammed')"],
    )


async def _halting(recorded: list[Entry]) -> tuple[Brain, _Keys, process.ClaudeTurn, VirtualClock]:
    """A brain whose Claude Code runs a turn it opened itself for a task's result, n1, with no turn in flight, stopped as
    the user stops its work shown: its Escape gone."""
    clock = VirtualClock()
    brain, keys = _built(clock, recorded.append)
    await brain._apply(Located(Membership(SessionId(SESSION), PID, Path(CWD), Path(TRANSCRIPT))))
    await brain._apply(Prompted(SessionId(SESSION), 0.0, "default", PromptId("n1"), NOTICE))
    await brain._apply(StatusReported(SessionId(SESSION), Report(Busy(), Stamp(1000)), 1.0))
    (notified,) = brain._claude_turns.opened_itself
    assert brain.interrupt(notified) is True
    await until(lambda: keys.pressed == ["escape"])
    return brain, keys, notified, clock


async def test_a_halt_claude_code_does_not_carry_out_is_said_on_its_event_and_leaves_the_turn_to_its_telling(
    errors: list[str],
) -> None:
    recorded: list[Entry] = []
    brain, keys, notified, clock = await _halting(recorded)
    # Claude Code runs on past the stop's time.
    await clock.sleeping(INTERRUPT_SECONDS)
    clock.advance_to(INTERRUPT_SECONDS)
    await brain.drained()
    # [LAW:one-source-of-truth] Claude Code runs the turn on, so it is still open, to end at its telling as the model
    # reads it; and the stop's own outcome is its event's, not a failure of hands' own work.
    assert (notified.ended.done(), brain._claude_turns.opened_itself, keys.pressed, errors) == (
        False,
        (notified,),
        ["escape", "ctrl_c"],
        [],
    )
    [halt] = events(recorded, "brain.halt")
    assert (halt.outcome, halt.facts["prompts"], halt.facts["with_turn"]) == ("failed", ("n1",), False)
    assert halt.error is not None
    assert "did not stop what hands pressed Escape for" in halt.error


async def test_a_halt_the_brains_end_cuts_short_ends_the_turn_it_halted_with_the_brain_and_is_no_failure_of_hands_own(
    errors: list[str],
) -> None:
    recorded: list[Entry] = []
    brain, keys, notified, _clock = await _halting(recorded)
    # The brain's Claude Code exits while the stop waits for it to stop.
    keys.exit.set_result(Exited(0))
    await brain.drained()
    with pytest.raises(BrainGone):
        notified.ended.result()
    assert errors == []
    [halt] = events(recorded, "brain.halt")
    assert (halt.outcome, halt.facts["prompts"]) == ("failed", ("n1",))
    assert halt.error is not None
    assert f"{brain_ended(Exited(0))} while hands stopped what it ran" in halt.error


async def test_a_late_stop_whose_key_fails_is_said_once_on_its_event_and_leaves_the_turn_to_its_telling(
    errors: list[str],
) -> None:
    recorded: list[Entry] = []
    brain, keys = _built(VirtualClock(), recorded.append)
    await _untaken(brain, "hello")
    jammed = OSError("jammed")

    def jam() -> None:
        raise jammed

    keys.before["escape"] = jam
    _took(brain, "p1", "hello")
    (late,) = brain._claude_turns.open
    await brain.drained()
    # Never stopped, the late words' turn runs on, to end as the model reads it.
    assert (late.ended.done(), brain._claude_turns.open) == (False, (late,))
    assert taken(errors) == ["the brain's own work failed: OSError('jammed')"]
    [decided] = events(recorded, "brain.late")
    assert (decided.outcome, decided.facts["prompt"], decided.facts["stopped"]) == ("failed", "p1", True)


async def test_a_stop_of_the_brains_own_that_is_cancelled_ends_the_turn_it_stopped_and_its_event_says_so(
    errors: list[str],
) -> None:
    recorded: list[Entry] = []
    brain, keys = _built(VirtualClock(), recorded.append)
    gate = threading.Event()
    keys.before["ctrl_c"] = gate.wait
    try:
        turn = await _typed_turn(brain, "hello")
        _took(brain, "p1", "hello")
        assert brain.interrupt(brain.answering()) is True
        await until(lambda: "ctrl_c" in keys.pressed)
        # Something cancels the stop as it waits on its Ctrl-C: its asker is answered, never left waiting.
        (stopping,) = (task for task in brain._own_work if task.get_name() == "Brain._stop")
        stopping.cancel()
        await asyncio.wait({turn.answered})
    finally:
        gate.set()
    await brain.drained()
    with pytest.raises(process.WorkCancelled, match="the brain's stop of its turn was cancelled"):
        turn.answered.result()
    # Said on the turn's own event, and not raised into its asker as a cancel of its own; no stop is pressed again.
    assert (errors, keys.pressed) == ([], [" hello", "escape", "ctrl_c"])
    [ended] = events(recorded, "brain.turn")
    assert ended.outcome == "failed"
    assert ended.error is not None
    assert "the brain's stop of its turn was cancelled" in ended.error


async def test_a_turns_send_that_is_cancelled_answers_its_asker_and_its_event_says_it_was_cancelled(
    errors: list[str],
) -> None:
    recorded: list[Entry] = []
    brain, _ = _built(VirtualClock(), recorded.append)
    turn = await _typed_turn(brain, "hello")
    (sending,) = (task for task in brain._own_work if task.get_name() == "Brain._send")
    sending.cancel()
    await asyncio.wait({turn.answered})
    await brain.drained()
    with pytest.raises(process.WorkCancelled, match=r"the brain's own work was cancelled: Brain._send"):
        turn.answered.result()
    assert errors == []
    [ended] = events(recorded, "brain.turn")
    assert ended.outcome == "cancelled"


async def test_a_halt_that_is_cancelled_holds_no_asker_and_its_event_says_it_was_cancelled(errors: list[str]) -> None:
    recorded: list[Entry] = []
    brain, _, notified, clock = await _halting(recorded)
    # Something cancels the halt as it waits on the brain's clock for Claude Code to stop.
    await clock.sleeping(INTERRUPT_SECONDS)
    (halting,) = (task for task in brain._own_work if task.get_name() == "Brain._halt")
    halting.cancel()
    await brain.drained()
    # No asker waits on it, and the turn it halted is the model's to end; its event says the halt was cut short.
    assert (errors, notified.ended.done()) == ([], False)
    [halt] = events(recorded, "brain.halt")
    assert (halt.outcome, halt.facts["prompts"]) == ("cancelled", ("n1",))


async def test_a_halt_with_a_turn_in_flight_that_is_cancelled_ends_that_turn_and_its_event_says_it_was_cancelled(
    errors: list[str],
) -> None:
    recorded: list[Entry] = []
    brain, keys = _built(VirtualClock(), recorded.append)
    await brain._apply(Located(Membership(SessionId(SESSION), PID, Path(CWD), Path(TRANSCRIPT))))
    _took(brain, "n1", NOTICE)
    (notified,) = brain._claude_turns.opened_itself
    turn = await _typed_turn(brain, "and now?")
    gate = threading.Event()
    keys.before["ctrl_c"] = gate.wait
    try:
        # Halted while the words typed behind it are not yet taken: the halt holds for their take, and stops them with it.
        assert brain.interrupt(notified) is True
        _took(brain, "n1", "and now?", queued=True)
        await until(lambda: "ctrl_c" in keys.pressed)
        # Something cancels the halt as it waits on its Ctrl-C: the asker whose words ran in the halted turn is answered.
        (halting,) = (task for task in brain._own_work if task.get_name() == "Brain._halt")
        halting.cancel()
        await asyncio.wait({turn.answered})
    finally:
        gate.set()
    await brain.drained()
    with pytest.raises(process.WorkCancelled, match="the brain's stop of its turn was cancelled"):
        turn.answered.result()
    assert errors == []
    [halt] = events(recorded, "brain.halt")
    assert (halt.outcome, halt.facts["with_turn"]) == ("cancelled", True)


async def test_a_halt_with_a_turn_in_flight_claude_code_does_not_carry_out_ends_that_turn_and_says_why_on_its_event(
    errors: list[str],
) -> None:
    recorded: list[Entry] = []
    clock = VirtualClock()
    brain, keys = _built(clock, recorded.append)
    await brain._apply(Located(Membership(SessionId(SESSION), PID, Path(CWD), Path(TRANSCRIPT))))
    await brain._apply(Prompted(SessionId(SESSION), clock.now(), "default", PromptId("n1"), NOTICE))
    await brain._apply(StatusReported(SessionId(SESSION), Report(Busy(), Stamp(1000)), clock.now()))
    (notified,) = brain._claude_turns.opened_itself
    turn = await _typed_turn(brain, "and now?")
    assert brain.interrupt(notified) is True
    _took(brain, "n1", "and now?", queued=True)
    await until(lambda: "escape" in keys.pressed)
    # Claude Code runs on past the stop's time.
    await passed(clock, INTERRUPT_SECONDS)
    await brain.drained()
    with pytest.raises(process.StopUnrecorded) as unstopped:
        turn.answered.result()
    assert _carrying(DRAWN, recorded, str(unstopped.value)) == []
    # [LAW:one-source-of-truth] the halted turn runs on in Claude Code, so it ends only as the model reads it.
    assert (notified.ended.done(), errors) == (False, [])
    [halt] = events(recorded, "brain.halt")
    assert (halt.outcome, halt.facts["with_turn"]) == ("failed", True)
    assert halt.error is not None
    assert "did not stop what hands pressed Escape for" in halt.error


async def test_a_stop_cancelled_while_it_waits_for_the_input_is_said_on_its_event(errors: list[str]) -> None:
    recorded: list[Entry] = []
    clock = VirtualClock()
    brain, keys = _built(clock, recorded.append)
    await _untaken(brain, "hello")
    await brain._apply(Located(Membership(SessionId(SESSION), PID, Path(CWD), Path(TRANSCRIPT))))
    await brain._apply(Prompted(SessionId(SESSION), clock.now(), "default", PromptId("n1"), NOTICE))
    await brain._apply(StatusReported(SessionId(SESSION), Report(Busy(), Stamp(1000)), clock.now()))
    (notified,) = brain._claude_turns.opened_itself
    # A halt holds the input, waiting on the brain's clock for Claude Code to stop.
    assert brain.interrupt(notified) is True
    await until(lambda: "escape" in keys.pressed)
    await clock.sleeping(clock.now() + INTERRUPT_SECONDS)
    # A second halt, and a late stop of the untaken words, wait behind it for the input, and are cancelled there.
    holding = set(brain._own_work)
    assert brain.interrupt(notified) is True
    _took(brain, "p1", "hello")
    waiting = set(brain._own_work) - holding
    assert sorted(task.get_name() for task in waiting) == ["Brain._halt", "Brain._late"]
    # Cancelled only once both wait on the input: one cancelled before its first step never begins its event.
    await until(lambda: len(brain._input._waiters or ()) == 2)
    for task in waiting:
        task.cancel()
    await asyncio.wait(waiting)
    assert (
        keys.pressed,
        [(entry.event, entry.outcome) for entry in events(recorded, "brain.halt") + events(recorded, "brain.late")],
    ) == ([" hello", "escape"], [("brain.halt", "cancelled"), ("brain.late", "cancelled")])
    clock.advance_to(clock.now() + INTERRUPT_SECONDS)
    await brain.drained()
    assert errors == []


async def test_a_ctrl_c_whose_stop_is_cancelled_as_it_goes_spaces_the_next_stops_ctrl_c_from_it(
    errors: list[str],
) -> None:
    clock = VirtualClock()
    brain, keys = _built(clock)
    cleared: list[float] = []
    gate = threading.Event()

    def press() -> None:
        cleared.append(clock.now())
        if len(cleared) == 1:
            gate.wait()

    keys.before["ctrl_c"] = press
    try:
        first = await _typed_turn(brain, "hello")
        _took(brain, "p1", "hello")
        assert brain.interrupt(brain.answering()) is True
        await until(lambda: cleared != [])
        # The first stop is cancelled as its Ctrl-C goes; the key goes all the same.
        (stopping,) = (task for task in brain._own_work if task.get_name() == "Brain._stop")
        stopping.cancel()
        await asyncio.wait({first.answered})
    finally:
        gate.set()
    await until(lambda: keys.pressed.count("ctrl_c") == 1)
    second = await _typed_turn(brain, "and now?")
    _took(brain, "p2", "and now?")
    assert brain.interrupt(brain.answering()) is True
    # The second stop waits out the exit window on the brain's clock: it answers its turn only once the clock is moved.
    spacing = asyncio.ensure_future(clock.sleeping(cleared[0] + EXIT_SECONDS))
    await asyncio.wait({spacing, second.answered}, return_when=asyncio.FIRST_COMPLETED)
    assert (spacing.done(), second.answered.done()) == (True, False)
    clock.advance_to(cleared[0] + EXIT_SECONDS)
    await asyncio.wait({second.answered})
    await brain.drained()
    assert (second.answered.result(), errors) == (BrainStopped(), [])
    assert cleared[1] - cleared[0] > CLAUDE_CODE_EXIT_WINDOW


async def _stopping_late(recorded: list[Entry]) -> tuple[Brain, _Keys, VirtualClock]:
    """A brain whose untaken turn's words Claude Code took late as p1, which runs, and whose stop has pressed its Escape."""
    clock = VirtualClock()
    brain, keys = _built(clock, recorded.append)
    await _untaken(brain, "hello")
    await brain._apply(Located(Membership(SessionId(SESSION), PID, Path(CWD), Path(TRANSCRIPT))))
    await brain._apply(Prompted(SessionId(SESSION), clock.now(), "default", PromptId("p1"), "hello"))
    await brain._apply(StatusReported(SessionId(SESSION), Report(Busy(), Stamp(1000)), clock.now()))
    await until(lambda: "escape" in keys.pressed)
    return brain, keys, clock


async def test_a_late_stop_claude_code_does_not_carry_out_is_said_on_its_event_and_leaves_the_turn_to_its_telling(
    errors: list[str],
) -> None:
    recorded: list[Entry] = []
    brain, _, clock = await _stopping_late(recorded)
    (late,) = brain._claude_turns.open
    # Claude Code runs on past the stop's time.
    await clock.sleeping(clock.now() + INTERRUPT_SECONDS)
    clock.advance_to(clock.now() + INTERRUPT_SECONDS)
    await brain.drained()
    assert (late.ended.done(), errors) == (False, [])
    [decided] = events(recorded, "brain.late")
    assert (decided.outcome, decided.facts["stopped"]) == ("failed", True)
    assert decided.error is not None
    assert "did not stop what hands pressed Escape for" in decided.error


async def test_a_late_stop_the_brains_end_cuts_short_is_said_on_its_event_and_is_no_failure_of_hands_own(
    errors: list[str],
) -> None:
    recorded: list[Entry] = []
    brain, keys, _clock = await _stopping_late(recorded)
    # The brain's Claude Code exits while the stop waits for it to stop.
    keys.exit.set_result(Exited(0))
    await brain.drained()
    assert errors == []
    [decided] = events(recorded, "brain.late")
    assert decided.outcome == "failed"
    assert decided.error is not None
    assert f"{brain_ended(Exited(0))} while hands stopped what it ran" in decided.error


async def test_a_turns_send_that_is_cancelled_leaves_the_turn_behind_it_to_the_model(errors: list[str]) -> None:
    brain, _keys = _built(VirtualClock())
    _took(brain, "p1", "count to ten")
    turn = await _typed_turn(brain, "and add 3?")
    _took(brain, "p1", "and add 3?", queued=True)
    # p1 told with the asker's words waiting, which run as the turn behind it.
    _told(brain, "p1", ["p1"], waiting=("and add 3?",))
    (behind,) = brain._claude_turns.open
    (sending,) = (task for task in brain._own_work if task.get_name() == "Brain._send")
    sending.cancel()
    await asyncio.wait({turn.answered})
    await brain.drained()
    assert isinstance(turn.answered.exception(), process.WorkCancelled)
    # [LAW:one-source-of-truth] Claude Code still runs the words, so their turn ends only as the model reads it.
    assert (behind.ended.done(), brain._claude_turns.open, errors) == (False, (behind,), [])


async def test_a_turns_hook_the_model_could_not_hear_loses_the_order_of_the_brains_turns_as_one_that_did_not_parse(
    errors: list[str],
) -> None:
    recorded: list[Entry] = []
    brain, turn = await _in_turn(recorded.append, unasked, reader=_UnhearingReader)
    assert (
        await brain.posted("Stop", _hooked("Stop", "p1", last_assistant_message="Done.", stop_hook_active=False)) == {}
    )
    # Which turn the Stop ended is not guessed: every turn open fails, and the turn in flight that rides one of them.
    await asyncio.wait({turn.answered})
    with pytest.raises(process.OrderLost, match="the brain's Stop hook could not be heard"):
        turn.answered.result()
    assert taken(errors) == [
        "the brain lost the order of its turns: the brain's Stop hook could not be heard: RuntimeError('the model broke')"
    ]
    [unheard] = events(recorded, "brain.unread")
    assert (unheard.facts["hook"], unheard.outcome) == ("Stop", "failed")
