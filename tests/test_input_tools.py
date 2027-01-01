"""The draft and keyboard tools as the model calls them: what is read back, what is refused, what is typed, and what the audit log keeps."""

import asyncio
import io
import json
from collections.abc import Awaitable, Callable, Sequence
from functools import partial
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol, cast, override

import pytest
from faketerminals import EMPTY_CLAUDE_PROMPT, FakeFritters, FakePane, FakeServer, FakeTerminals, keyed
from fixtures.sessionregistry import new_sessions
from loguru import logger
from pipecat.processors.aggregators.llm_response_universal import (
    AssistantTurnStoppedMessage,
    LLMUserAggregatorParams,
    UserTurnMessageAddedMessage,
)
from spooled import heard_by, spool
from test_spoolreader import Woken

from hands.clock import SYSTEM
from hands.core.effects import Command, Fritter, Input, Key, Submission, Text, Type
from hands.core.events import Ended, Joined, Launched, Prompted, StatusReported, Stopped
from hands.core.session import CommandName, Membership, Ordinary, PromptId, PromptText, RequestId, SessionId
from hands.core.status import Busy, Idle, Report, Stamp, Waiting
from hands.core.tmux import Behind, Keyboard, NotInTmux, Pane, PaneUnread, Unanswered
from hands.core.turn import AgentId
from hands.sessions.appended import Position
from hands.sessions.audit import AuditLog, Entry, Record, Typing, TypingFailed, TypingUnconfirmed, tail
from hands.sessions.home import Home
from hands.sessions.hostaction import Action, SendPrompt, apply as apply_directed
from hands.sessions.hostreport import HostName
from hands.sessions.overview import SessionRef
from hands.sessions.registry import Sessions
from hands.sessions.spoolreader import Read, follow
from hands.sessions.submissions import AppReceipts, HookReceipts
from hands.sessions.terminals import PreparePrompt, PromptWriter, SubmitPrompt, Unconfirmed, Untyped, type_into
from hands.sessions.wide import begun, unit
from hands.virtualclock import VirtualClock
from hands.voice.braindoor import BrainDoor
from hands.voice.conversation import record_turns, turns
from hands.voice.drafts import LocalDraft, draft_tools, submit_draft
from hands.voice.modelswitch import Switches
from hands.voice.player import Player
from hands.voice.tool import Result, Tool, audited, tool
from hands.voice.tools import keyboard_tools


def unrecorded(_: object) -> None:
    pass


def typing_into(typed: Callable[[Type[Input]], None]) -> Callable[[Type[Input]], Awaitable[None]]:
    """A typist that hands each effect to `typed`, which raises Untyped to refuse it."""

    async def typist(effect: Type[Input]) -> None:
        typed(effect)

    return typist


def accepting(typed: Callable[[Type[Input]], None]) -> PreparePrompt:
    async def prepare(effect: Type[Text]) -> SubmitPrompt:
        async def submit() -> None:
            typed(effect)

        return submit

    return prepare


async def reviewed(sessions: Sessions, id: SessionId, record: Record = unrecorded) -> str:
    pending = sessions.pending_drafts[id]
    target = LocalDraft(SessionRef(host=HostName("desk"), session_id=id), pending, pending.name.label, sessions)
    with unit("session.action", record, begun(SYSTEM)):
        return (await submit_draft(target, "approval")).message


def in_pane(pane: Keyboard) -> Callable[[Sequence[int]], Awaitable[list[Keyboard]]]:
    """A reader that finds every process's keys go to `pane`."""

    async def keyboards(pids: Sequence[int]) -> list[Keyboard]:
        return [pane] * len(pids)

    return keyboards


NOT_IN_TMUX = NotInTmux()


async def joined(
    tmp: Path,
    record: Record = unrecorded,
    typed: Callable[[Type[Input]], None] = lambda _: None,
    pane: Keyboard = NOT_IN_TMUX,
) -> tuple[Sessions, SessionId]:
    sessions = new_sessions(
        clock=VirtualClock(), record=record, typist=typing_into(typed), keyboards=in_pane(pane)
    )
    membership = Membership(SessionId("s1"), pid=4242, cwd=Path("/code/cc-hands"), transcript=tmp / "none.jsonl")
    await sessions.apply(Joined(membership, "startup"))
    return sessions, membership.id


async def call(tools: Sequence[Tool[Result]], name: str, **arguments: object) -> dict[str, object]:
    """A call to the tool named, inside a unit of work, as every call the daemon makes is."""
    [tool] = [tool for tool in tools if tool.name == name]
    with unit("tool.run", unrecorded, begun(SYSTEM)):
        return dict(await tool.body(**arguments))


def kind(line: dict[str, Any]) -> str:
    """What a line of the log is: a wide event's own name, and any other line's type."""
    return line["event"] if line["type"] == "WideEvent" else line["type"]


async def test_a_draft_staged_amended_and_discarded_is_read_back_at_each_step(tmp_path: Path) -> None:
    sessions, id = await joined(tmp_path)
    tools = draft_tools(sessions, HostName("desk"))
    resolved = [{"heard": "auth middleware", "meant": "authMiddleware.ts"}]

    staged = await call(
        tools, "stage_draft", session=id, text="refactor authMiddleware.ts to use the old helper", resolutions=resolved
    )
    assert staged == {
        "says": "Draft for cc-hands, reading 'auth middleware' as auth Middleware dot ts: refactor auth Middleware dot ts to use the old helper",
        "as": "the draft for cc-hands read back",
    }
    amended = await call(
        tools,
        "amend_draft",
        draft=id,
        text="refactor authMiddleware.ts to use the new token helper",
        resolutions=resolved,
    )
    assert amended == {
        "says": "New draft for cc-hands: refactor auth Middleware dot ts to use the new token helper",
        "as": "the amended draft for cc-hands read back",
    }
    assert await call(tools, "discard_draft", draft=id) == {
        "says": "Discarded the draft for cc-hands.",
        "as": "discarded the draft for cc-hands",
    }
    assert await call(tools, "discard_draft", draft=id) == {"error": "There is no draft for cc-hands."}


async def test_an_ended_session_is_told_its_draft_cannot_change_and_the_draft_can_still_be_discarded(
    tmp_path: Path,
) -> None:
    sessions, id = await joined(tmp_path)
    tools = draft_tools(sessions, HostName("desk"))
    await call(tools, "stage_draft", session=id, text="run the tests", resolutions=[])
    await sessions.apply(Ended(id, "other"))
    # Nothing changed, so it is the model's to answer.
    assert await call(tools, "amend_draft", draft=id, text="run the linter", resolutions=[]) == {
        "error": "cc-hands has ended, so its draft cannot be staged, changed, or sent."
    }
    assert await call(tools, "discard_draft", draft=id) == {
        "says": "Discarded the draft for cc-hands.",
        "as": "discarded the draft for cc-hands",
    }


@pytest.mark.parametrize(
    ("text", "resolutions", "error"),
    [
        ("  \n", [], "the draft text is empty"),
        ("clear the line\x15and press enter\r", [], "control character"),
        ("fix the\tauth middleware", [], "control character"),
        ("continue the refactor \\", [], "ends with a backslash"),
        ("fine", [{"heard": "x"}], "resolutions[0] has no meant"),
        ("fine", "none", "resolutions should be a list"),
    ],
)
async def test_arguments_that_do_not_parse_are_refused_to_the_model(
    text: str, resolutions: object, error: str, tmp_path: Path
) -> None:
    sessions, id = await joined(tmp_path)
    result = await call(
        draft_tools(sessions, HostName("desk")), "stage_draft", session=id, text=text, resolutions=resolutions
    )
    assert error in str(result["error"])


async def test_a_draft_for_no_session_or_with_none_staged_is_refused_to_the_model_which_can_retry(
    tmp_path: Path,
) -> None:
    sessions, id = await joined(tmp_path)
    [stage, amend, *_] = draft_tools(sessions, HostName("desk"))
    assert await call([stage], "stage_draft", session="cc-hands", text="run the tests", resolutions=[]) == {
        "error": "There is no session cc-hands."
    }
    assert await call([amend], "amend_draft", draft=id, text="run the tests", resolutions=[]) == {
        "error": "There is no draft for cc-hands."
    }


async def test_the_draft_tools_say_their_arguments_and_complete_through_a_barge_in(tmp_path: Path) -> None:
    sessions, _ = await joined(tmp_path)
    tools = draft_tools(sessions, HostName("desk"))
    assert [tool.name for tool in tools] == ["stage_draft", "amend_draft", "read_draft", "discard_draft"]
    assert tools[0].required == ("session", "text", "resolutions")
    assert tools[0].properties["resolutions"]["items"] == {
        "type": "object",
        "properties": {"heard": {"type": "string"}, "meant": {"type": "string"}},
        "required": ["heard", "meant"],
    }


async def fire(aggregator: object, event: str, message: object) -> None:
    """Raise one of an aggregator's events as Pipecat does when a turn is added to the context, and wait for its handlers."""
    handler = cast(Callable[..., Awaitable[None]], aggregator._call_event_handler)
    await handler(event, message)
    # Pipecat runs each async handler as a task of its own.
    await asyncio.gather(*(task for _, task in cast(set[tuple[str, asyncio.Task[None]]], aggregator._event_tasks)))


async def test_a_dictation_is_traced_in_the_audit_log_from_what_the_user_said_to_the_readback_hands_said(
    tmp_path: Path,
) -> None:
    path = tmp_path / "audit"
    record = AuditLog(path, clock=lambda: datetime.now(UTC)).record
    sessions, id = await joined(tmp_path, record)
    tools = [audited(SYSTEM, tool, record) for tool in draft_tools(sessions, HostName("desk"))]
    user, assistant = turns(LLMUserAggregatorParams())
    record_turns(user, assistant, record)

    await fire(user, "on_user_turn_message_added", UserTurnMessageAddedMessage("tell cc-hands to run the tests", "t1"))
    await call(tools, "stage_draft", session=id, text="run the tests", resolutions=[])
    # The call was the whole reply: the model said nothing of its own.
    await fire(assistant, "on_assistant_turn_stopped", AssistantTurnStoppedMessage("", False, "t2"))

    written = [json.loads(line) for line in tail(path, 1000)[0]]
    trace = [(kind(line), line.get("text") or line.get("facts", {}).get("tool")) for line in written]
    assert trace == [
        ("applied", None),
        ("Transcribed", "tell cc-hands to run the tests"),
        ("tool.run", "stage_draft"),
    ]
    assert written[2]["facts"]["called"]["result"] == {
        "says": "Draft for cc-hands: run the tests",
        "as": "the draft for cc-hands read back",
    }
    assert [datetime.fromisoformat(line["at"]) for line in written] == sorted(
        datetime.fromisoformat(line["at"]) for line in written
    )


async def test_what_was_heard_is_shown_in_the_terminal_in_the_words_heard() -> None:
    from hands.daemon.cli import on_terminal

    lines: list[str] = []
    sink = logger.add(lambda message: lines.append(message.record["message"]), filter=on_terminal)
    user, assistant = turns(LLMUserAggregatorParams())
    record_turns(user, assistant, unrecorded)
    try:
        await fire(
            user,
            "on_user_turn_message_added",
            UserTurnMessageAddedMessage('Don\'t say "stop",\n  can you hear me?', "t1"),
        )
    finally:
        logger.remove(sink)

    assert lines == ['heard: Don\'t say "stop", can you hear me?']


async def test_a_control_in_what_was_heard_reaches_the_terminal_as_its_escape_and_never_as_a_control() -> None:
    from hands.daemon.cli import to_terminal

    terminal = io.StringIO()
    sink = to_terminal(terminal)
    user, assistant = turns(LLMUserAggregatorParams())
    record_turns(user, assistant, unrecorded)
    try:
        await fire(
            user,
            "on_user_turn_message_added",
            UserTurnMessageAddedMessage("\x1b[2Kgone\x07 back\x08\x08 {x}\x9b2J\x7f\u202eo", "t1"),
        )
    finally:
        for each in sink:
            logger.remove(each)

    written = terminal.getvalue()
    assert written.endswith(" - heard: \\u001b[2Kgone\\u0007 back\\u0008\\u0008 {x}\\u009b2J\\u007f\\u202eo\n")
    assert not {"\x1b", "\x07", "\x08", "\x9b", "\x7f", "\u202e"} & set(written)


async def wrapped(
    tmp: Path, typist: Callable[[Type[Input]], None], record: Record = unrecorded
) -> tuple[Sessions, SessionId]:
    sessions = new_sessions(
        clock=SYSTEM,
        record=record,
        typist=typing_into(typist),
        prepare_prompt=accepting(typist),
        keyboards=in_pane(NotInTmux()),
    )
    await sessions.apply(
        Joined(Membership(SessionId("s1"), 4242, Path("/code/cc-hands"), tmp / "none.jsonl", tmp / "f.sock"), "startup")
    )
    return sessions, SessionId("s1")


async def test_a_sent_draft_is_typed_into_its_session_once_and_is_gone(tmp_path: Path) -> None:
    typed: list[Type[Input]] = []
    sessions, id = await wrapped(tmp_path, typed.append)
    tools = draft_tools(sessions, HostName("desk"))
    await call(tools, "stage_draft", session=id, text="/compact the tests", resolutions=[])
    assert await reviewed(sessions, id) == "Sent the draft to cc-hands."
    assert id not in sessions.pending_drafts
    [effect] = typed
    assert (effect.writer, effect.input) == (Fritter(tmp_path / "f.sock", 4242), Text(PromptText("/compact the tests")))


async def test_a_send_fritter_could_not_type_is_said_with_the_draft_it_was(tmp_path: Path) -> None:
    def refused(_: Type[Input]) -> None:
        raise Untyped("fritter did not type into session s1: cannot write to the session")

    recorded: list[Entry] = []
    sessions, id = await wrapped(tmp_path, refused, recorded.append)
    tools = draft_tools(sessions, HostName("desk"))
    await call(tools, "stage_draft", session=id, text="run the tests", resolutions=[])
    assert await reviewed(sessions, id) == (
        "The draft for cc-hands was not sent, and is no longer staged: "
        "fritter did not type into session s1: cannot write to the session. It said: run the tests"
    )
    # The log pairs the send with its failure, which is how recall tells a send that never arrived.
    [typing] = [entry for entry in recorded if isinstance(entry, Typing)]
    assert [entry for entry in recorded if isinstance(entry, TypingFailed)] == [
        TypingFailed(typing.effect, "fritter did not type into session s1: cannot write to the session")
    ]


async def test_a_send_fritter_never_answered_for_is_said_to_have_maybe_been_sent_so_it_is_not_sent_twice(
    tmp_path: Path,
) -> None:
    def unanswered(_: Type[Input]) -> None:
        raise Unconfirmed("the fritter wrapping 4242 was asked to type and never said whether it did: timed out")

    recorded: list[Entry] = []
    sessions, id = await wrapped(tmp_path, unanswered, recorded.append)
    tools = draft_tools(sessions, HostName("desk"))
    await call(tools, "stage_draft", session=id, text="run the tests", resolutions=[])
    assert "Check that terminal before sending again" in await reviewed(sessions, id)
    assert id not in sessions.pending_drafts
    # The log pairs the send with its unknown end, which is how recall tells a send that may have arrived.
    [typing] = [entry for entry in recorded if isinstance(entry, Typing)]
    assert [entry for entry in recorded if isinstance(entry, TypingUnconfirmed | TypingFailed)] == [
        TypingUnconfirmed(
            typing.effect, "the fritter wrapping 4242 was asked to type and never said whether it did: timed out"
        )
    ]


async def test_a_send_cancelled_while_it_is_typed_is_logged_as_maybe_typed_and_stays_cancelled(tmp_path: Path) -> None:
    def cancelled(_: Type[Input]) -> None:
        raise asyncio.CancelledError

    recorded: list[Entry] = []
    sessions, id = await wrapped(tmp_path, cancelled, recorded.append)
    tools = draft_tools(sessions, HostName("desk"))
    await call(tools, "stage_draft", session=id, text="run the tests", resolutions=[])
    with pytest.raises(asyncio.CancelledError):
        _ = await reviewed(sessions, id)
    [typing] = [entry for entry in recorded if isinstance(entry, Typing)]
    assert [entry for entry in recorded if isinstance(entry, TypingUnconfirmed | TypingFailed)] == [
        TypingUnconfirmed(
            typing.effect, "the typing was stopped before its writer said whether it typed: CancelledError()"
        )
    ]


async def test_a_session_nobody_wrapped_is_refused_by_name_and_its_draft_survives(tmp_path: Path) -> None:
    sessions, id = await joined(tmp_path)
    tools = draft_tools(sessions, HostName("desk"))
    await call(tools, "stage_draft", session=id, text="run the tests", resolutions=[])
    assert (
        await reviewed(sessions, id)
        == "cc-hands is visible, but Hands can’t type there. Open a new terminal connected to Hands and run claude in that project. The draft is still staged."
    )
    assert await call(tools, "discard_draft", draft=id) == {
        "says": "Discarded the draft for cc-hands.",
        "as": "discarded the draft for cc-hands",
    }


async def test_a_session_nobody_wrapped_in_a_tmux_pane_is_sent_a_draft_a_command_and_an_interrupt_through_it(
    tmp_path: Path,
) -> None:
    pane = Pane(tmp_path / "default", "%3", "work", 1)
    typed: list[Type[Input]] = []
    clock = VirtualClock()
    written: asyncio.Future[None] = asyncio.Future()
    terminal = FakePane(pane.id, 101, pane.session, screen=EMPTY_CLAUDE_PROMPT)
    terminals = FakeTerminals({pane.socket: FakeServer([terminal])})

    async def type_recorded(effect: Type[Input]) -> None:
        await type_into(terminals, FakeFritters(), effect)
        typed.append(effect)
        if isinstance(effect, Submission):
            written.set_result(None)

    typist: Callable[[Type[Input]], Awaitable[None]] = type_recorded
    hooks = HookReceipts(clock, Home(tmp_path).spool, lambda sid: sessions.live_session(sid), typist)
    writer: PromptWriter = hooks
    sessions: Sessions = new_sessions(clock=clock, typist=typist, keyboards=in_pane(pane), prepare_prompt=writer.prepare)
    id = SessionId("s1")
    await sessions.apply(Joined(Membership(id, 4242, Path("/code/cc-hands"), tmp_path / "none.jsonl"), "startup"))
    await sessions.apply(StatusReported(id, Report(Busy(), Stamp(1)), 0.0))
    await call(draft_tools(sessions, HostName("desk")), "stage_draft", session=id, text="run the tests", resolutions=[])
    confirmation: Awaitable[str] = reviewed(sessions, id)
    sending = asyncio.ensure_future(confirmation)
    await written
    hooks.submitted(Prompted(id, sessions.now(), None, PromptId("wrong"), "unrelated"), Position())
    assert not sending.done()
    hooks.submitted(Prompted(id, sessions.now(), None, PromptId("queued"), "run the tests"), Position())
    assert await sending == "Sent the draft to cc-hands."
    assert await call(keyboard_tools(sessions), "send_command", session=id, command="compact") == {
        "readback": "Typed /compact into cc-hands."
    }
    assert await call(keyboard_tools(sessions), "interrupt_session", session=id) == {
        "readback": "Typed Escape into cc-hands."
    }
    assert typed == [
        Submission(id, pane, Text(PromptText("run the tests")), "approval", "cc-hands"),
        Type(id, pane, Command(CommandName("compact"), None)),
        Type(id, pane, Key("escape")),
    ]
    assert terminal.read == "".join(keyed(effect.input) for effect in typed)
    assert id not in sessions.pending_drafts


OCCUPIED_PROMPT = "───────\n❯\u00a0unfinished prompt\n───────"


@pytest.mark.parametrize("prompt", [OCCUPIED_PROMPT, "Claude Code is starting"])
async def test_a_tmux_draft_refuses_before_typing_for_local_and_directed_sends(tmp_path: Path, prompt: str) -> None:
    pane = Pane(tmp_path / "default", "%3", "work", 0)
    terminal = FakePane(pane.id, 101, pane.session, screen=prompt)
    terminals = FakeTerminals({pane.socket: FakeServer([terminal])})
    typist: Callable[[Type[Input]], Awaitable[None]] = partial(type_into, terminals, FakeFritters())
    clock = VirtualClock()
    receipts: PromptWriter = HookReceipts(clock, Home(tmp_path).spool, lambda sid: sessions.live_session(sid), typist)
    sessions: Sessions = new_sessions(clock=clock, typist=typist, keyboards=in_pane(pane), prepare_prompt=receipts.prepare)
    id = SessionId("s1")
    await sessions.apply(Joined(Membership(id, 4242, Path("/code/cc-hands"), tmp_path / "none.jsonl"), "startup"))
    await call(draft_tools(sessions, HostName("desk")), "stage_draft", session=id, text="run the tests", resolutions=[])
    original = sessions.pending_drafts[id]

    assert "Your draft is still staged" in await reviewed(sessions, id)
    request = Action("test connection", 1, id, SendPrompt(original.words.text), str(original.generation))
    with unit("host.action", unrecorded, begun(clock)):
        assert (await apply_directed(sessions, request)).status == "unwritten"
    assert terminal.read == ""
    assert terminal.screen == prompt
    assert sessions.pending_drafts[id] is original

    terminal.screen = EMPTY_CLAUDE_PROMPT
    with unit("host.action", unrecorded, begun(clock)):
        assert (await apply_directed(sessions, replace(request, number=2))).status == "written"
    assert terminal.read == keyed(Text(original.words.text))
    assert sessions.pending_drafts[id] is original


async def test_tmux_checks_the_latest_prompt_and_preserves_a_newer_draft_on_refusal(tmp_path: Path) -> None:
    pane = Pane(tmp_path / "default", "%3", "work", 0)
    terminal = FakePane(pane.id, 101, pane.session, screen=EMPTY_CLAUDE_PROMPT)
    reading: asyncio.Future[None] = asyncio.Future()
    captured: asyncio.Future[None] = asyncio.Future()

    class GatedTerminals(FakeTerminals):
        @override
        async def styled(self, socket: Path, pane: str) -> str | Unanswered:
            assert (socket, pane) == (destination.socket, destination.id)
            reading.set_result(None)
            await captured
            return terminal.screen

    destination = pane

    async def current_pane(pids: Sequence[int]) -> list[Keyboard]:
        return [destination] * len(pids)

    terminals = GatedTerminals({pane.socket: FakeServer([terminal])})
    fritters = FakeFritters()
    typist: Callable[[Type[Input]], Awaitable[None]] = partial(type_into, terminals, fritters)
    clock = VirtualClock()
    receipts: PromptWriter = AppReceipts(clock, Home(tmp_path).spool, lambda sid: sessions.live_session(sid), typist, fritters)
    keyboards: Callable[[Sequence[int]], Awaitable[list[Keyboard]]] = current_pane
    sessions: Sessions = new_sessions(clock=clock, typist=typist, keyboards=keyboards, prepare_prompt=receipts.prepare)
    id = SessionId("s1")
    await sessions.apply(Joined(Membership(id, 4242, Path("/code/cc-hands"), tmp_path / "none.jsonl"), "startup"))
    tools = draft_tools(sessions, HostName("desk"))
    await call(tools, "stage_draft", session=id, text="run the tests", resolutions=[])
    original = sessions.pending_drafts[id]
    confirmation: Awaitable[str] = reviewed(sessions, id)
    sending = asyncio.ensure_future(confirmation)
    await reading
    destination = replace(pane, session="moved", window=3)
    assert "Wait for the previous draft send" in await reviewed(sessions, id)

    terminal.screen = OCCUPIED_PROMPT
    await call(tools, "amend_draft", draft=id, text="run the unit tests", resolutions=[])
    captured.set_result(None)
    assert "was not sent" in await sending
    assert terminal.read == ""
    assert sessions.pending_drafts[id] is not original
    assert sessions.pending_drafts[id].words.text == "run the unit tests"


async def test_a_session_nobody_wrapped_whose_pane_could_not_be_read_is_refused_saying_why(tmp_path: Path) -> None:
    sessions, id = await joined(
        tmp_path, pane=PaneUnread("tmux at /tmp/tmux-501/default did not answer list-panes in 2 seconds")
    )
    assert await call(keyboard_tools(sessions), "send_command", session=id, command="compact") == {
        "readback": "cc-hands was not started under fritter, and which tmux pane it runs in could not be read, so hands cannot type into it: tmux at /tmp/tmux-501/default did not answer list-panes in 2 seconds."
    }


async def test_only_a_send_waits_on_its_pane_so_staging_and_amending_are_decided_as_they_are_asked(
    tmp_path: Path,
) -> None:
    read: list[Sequence[int]] = []

    async def keyboards(pids: Sequence[int]) -> list[Keyboard]:
        read.append(pids)
        return [NotInTmux()] * len(pids)

    sessions = new_sessions(clock=SYSTEM, keyboards=keyboards)
    await sessions.apply(
        Joined(
            Membership(SessionId("s1"), pid=4242, cwd=Path("/code/cc-hands"), transcript=tmp_path / "none.jsonl"),
            "startup",
        )
    )
    tools = draft_tools(sessions, HostName("desk"))
    await call(tools, "stage_draft", session="s1", text="run the tests", resolutions=[])
    await call(tools, "amend_draft", draft="s1", text="run the tests again", resolutions=[])
    assert read == []
    _ = await reviewed(sessions, SessionId("s1"))
    assert read == [[4242]]


async def test_a_session_nobody_wrapped_behind_another_program_in_its_pane_is_refused_and_nothing_is_typed(
    tmp_path: Path,
) -> None:
    typed: list[Type[Input]] = []
    sessions, id = await joined(tmp_path, typed=typed.append, pane=Behind(Pane(tmp_path / "default", "%3", "work", 1)))
    assert await call(keyboard_tools(sessions), "interrupt_session", session=id) == {
        "readback": "cc-hands was not started under fritter, and another program has the keyboard of its tmux pane %3, so hands cannot type into it: it is stopped, runs inside another program such as an editor or ssh, or was started from inside another session."
    }
    assert typed == []


async def test_a_session_waiting_at_a_permission_dialog_is_sent_nothing(tmp_path: Path) -> None:
    typed: list[Type[Input]] = []
    sessions, id = await wrapped(tmp_path, typed.append)
    tools = draft_tools(sessions, HostName("desk"))
    await call(tools, "stage_draft", session=id, text="run the tests", resolutions=[])
    # Claude Code says it waits at a dialog, whether or not hands holds the dialog's hook.
    await sessions.apply(StatusReported(id, Report(Waiting("permission prompt"), Stamp(1)), 0.0))
    assert (
        await reviewed(sessions, id)
        == "cc-hands is waiting at a dialog, which would take the draft as its answer. The draft is still staged."
    )
    assert typed == []


async def test_what_is_typed_is_in_the_audit_log_before_the_readback(tmp_path: Path) -> None:
    path = tmp_path / "audit"
    record = AuditLog(path, clock=lambda: datetime.now(UTC)).record
    sessions, id = await wrapped(tmp_path, lambda _: None, record)
    tools = [audited(SYSTEM, tool, record) for tool in draft_tools(sessions, HostName("desk"))]
    await call(tools, "stage_draft", session=id, text="run the tests", resolutions=[])
    _ = await reviewed(sessions, id, record)
    written = [json.loads(line) for line in tail(path, 1000)[0]]
    # The receipt settles this attempt under the session action that dispatched it.
    assert [kind(line) for line in written][-3:] == ["Typing", "TypingConfirmed", "session.action"]
    assert written[-3]["effect"] == written[-2]["effect"]
    assert written[-3]["effect"]["input"] == {"type": "Text", "prompt": "run the tests"}
    # Which writer typed it: the fritter that wrapped the session, or tmux in its pane.
    assert written[-3]["effect"]["writer"] == {"type": "Fritter", "socket": str(tmp_path / "f.sock"), "pid": 4242}
    # What was typed is joined to the call that typed it by the call's span.
    assert written[-3]["span"]["span_id"] == written[-1]["span_id"]
    assert written[-3]["effect"]["attempt"] == "approval"


async def test_a_command_with_blank_arguments_is_typed_without_them(tmp_path: Path) -> None:
    typed: list[Type[Input]] = []
    sessions, id = await wrapped(tmp_path, typed.append)
    await call(keyboard_tools(sessions), "send_command", session=id, command="compact", args="  ")
    assert [effect.input for effect in typed] == [Command(CommandName("compact"), None)]


async def test_a_command_is_typed_with_its_slash_and_read_back(tmp_path: Path) -> None:
    typed: list[Type[Input]] = []
    sessions, id = await wrapped(tmp_path, typed.append)
    result = await call(keyboard_tools(sessions), "send_command", session=id, command="/model", args="opus")
    assert result == {"readback": "Typed /model opus into cc-hands."}
    assert typed == [Type(id, Fritter(tmp_path / "f.sock", 4242), Command(CommandName("model"), PromptText("opus")))]


async def test_stop_presses_escape_in_a_working_session_and_nothing_in_one_at_its_prompt(tmp_path: Path) -> None:
    typed: list[Type[Input]] = []
    sessions, id = await wrapped(tmp_path, typed.append)
    tools = keyboard_tools(sessions)
    await sessions.apply(StatusReported(id, Report(Idle(), Stamp(1)), 0.0))
    assert await call(tools, "interrupt_session", session=id) == {
        "readback": "cc-hands is at its prompt, so there is nothing to interrupt."
    }
    await sessions.apply(StatusReported(id, Report(Busy(), Stamp(2)), 1.0))
    assert await call(tools, "interrupt_session", session=id) == {"readback": "Typed Escape into cc-hands."}
    assert typed == [Type(id, Fritter(tmp_path / "f.sock", 4242), Key("escape"))]


async def test_stop_presses_nothing_in_a_session_at_its_prompt_while_a_subagent_works_in_the_background(
    tmp_path: Path,
) -> None:
    typed: list[Type[Input]] = []
    sessions, id = await wrapped(tmp_path, typed.append)
    turn = PromptId("p1")
    for event in (
        StatusReported(id, Report(Idle(), Stamp(1)), 0.0),
        Prompted(id, at=1.0, mode=None, prompt=turn, text=""),
        StatusReported(id, Report(Busy(), Stamp(2)), 1.0),
        Launched(id, AgentId("a1"), Stamp(3)),
        Stopped(id, "Started it.", mode=None, prompt=turn, again=False, heard=Stamp(4), request=RequestId("stop")),
    ):
        await sessions.apply(event)
    readback = "cc-hands is at its prompt, so there is nothing to interrupt. It has one subagent working in the background, which Escape does not stop, so nothing was typed."
    assert await call(keyboard_tools(sessions), "interrupt_session", session=id) == {"readback": readback}
    assert typed == []


async def test_a_command_fritter_could_not_type_is_said_with_why(tmp_path: Path) -> None:
    def refused(_: Type[Input]) -> None:
        raise Untyped("fritter did not type into session s1: cannot write to the session")

    sessions, id = await wrapped(tmp_path, refused)
    assert await call(keyboard_tools(sessions), "send_command", session=id, command="compact") == {
        "readback": "/compact was not typed into cc-hands: fritter did not type into session s1: cannot write to the session."
    }


async def test_a_command_tmux_never_answered_for_is_said_to_have_maybe_been_typed(tmp_path: Path) -> None:
    def unanswered(_: Type[Input]) -> None:
        raise Unconfirmed(
            "tmux at /tmp/tmux-501/default was asked to type into pane %3 and never said whether it did: tmux was killed"
        )

    sessions, id = await wrapped(tmp_path, unanswered)
    assert await call(keyboard_tools(sessions), "send_command", session=id, command="compact") == {
        "readback": "/compact may have been typed into cc-hands: tmux at /tmp/tmux-501/default was asked to type into pane %3 and never said "
        "whether it did: tmux was killed. Read cc-hands before typing it again."
    }


async def test_a_session_at_a_permission_dialog_is_sent_no_command(tmp_path: Path) -> None:
    typed: list[Type[Input]] = []
    sessions, id = await wrapped(tmp_path, typed.append)
    await sessions.apply(StatusReported(id, Report(Waiting("permission prompt"), Stamp(1)), 0.0))
    assert await call(keyboard_tools(sessions), "send_command", session=id, command="compact") == {
        "readback": "cc-hands is waiting at a dialog, which would take the command as its answer. Nothing was sent."
    }
    assert typed == []


@pytest.mark.parametrize(
    ("command", "args", "error"),
    [
        ("", "", "slash command's name"),
        ("compact now", "", "slash command's name"),
        ("//compact", "", "slash command's name"),
        (7, "", "command should be a string"),
        ("model", "opus\nand run the tests", "one line"),
        ("model", "opus\x1b[A", "control character"),
        ("model", "opus \\", "ends with a backslash"),
    ],
)
async def test_command_arguments_that_do_not_parse_are_refused_out_loud(
    command: object, args: str, error: str, tmp_path: Path
) -> None:
    typed: list[Type[Input]] = []
    sessions, id = await wrapped(tmp_path, typed.append)
    result = await call(keyboard_tools(sessions), "send_command", session=id, command=command, args=args)
    assert error in str(result["error"])
    assert typed == []


async def test_the_keyboard_tools_say_their_arguments(tmp_path: Path) -> None:
    sessions, _ = await joined(tmp_path)
    tools = keyboard_tools(sessions)
    assert [tool.name for tool in tools] == ["send_command", "interrupt_session"]
    assert tools[0].required == ("session", "command")


async def test_a_command_is_in_the_audit_log_before_the_readback(tmp_path: Path) -> None:
    path = tmp_path / "audit"
    record = AuditLog(path, clock=lambda: datetime.now(UTC)).record
    sessions, id = await wrapped(tmp_path, lambda _: None, record)
    await call(
        [audited(SYSTEM, tool, record) for tool in keyboard_tools(sessions)],
        "send_command",
        session=id,
        command="compact",
    )
    written = [json.loads(line) for line in tail(path, 1000)[0]]
    assert [kind(line) for line in written][-3:] == ["Typing", "TypingConfirmed", "tool.run"]
    assert written[-3]["effect"]["input"] == {"type": "Command", "name": "compact", "args": None}


async def test_an_act_served_in_a_voice_turn_says_hands_is_acting_as_it_is_called_and_answers_as_before(
    tmp_path: Path,
) -> None:
    happened: list[str] = []

    async def look(where: str) -> Result:
        """Look somewhere.

        Args:
            where: where to look.
        """
        happened.append(f"looked {where}")
        return {"saw": where}

    [served] = BrainDoor(
        {}, (), Home(tmp_path), lambda: happened.append("acting"), Switches(Player(lambda _entry: None))
    ).serve([tool(look)])
    looking = served.tool
    assert await looking.body(where="up") == {"saw": "up"}
    assert happened == ["acting", "looked up"]
    assert looking.name == "look"


async def test_development_draft_without_a_matching_hook_stays_uncertain(tmp_path: Path) -> None:
    clock = VirtualClock()
    written: asyncio.Future[None] = asyncio.Future()

    def entered(effect: Type[Input]) -> None:
        assert isinstance(effect, Submission)
        written.set_result(None)

    hooks = HookReceipts(clock, Home(tmp_path).spool, lambda sid: sessions.live_session(sid), typing_into(entered))
    writer: PromptWriter = hooks
    sessions = new_sessions(clock=clock, prepare_prompt=writer.prepare)
    member = Membership(SessionId("dev"), 314, Path("/code/Shop"), tmp_path / "history", tmp_path / "term")
    await sessions.apply(Joined(member, "startup"))
    tools = draft_tools(sessions, HostName("desk"))
    await call(tools, "stage_draft", session=member.id, text="Check only", resolutions=[])
    clock.advance_to(2)
    confirmation: Awaitable[str] = reviewed(sessions, member.id)
    sending = asyncio.ensure_future(confirmation)
    await written
    await sessions.apply(Ended(member.id, "other"))
    await sessions.apply(Joined(member, "resume"))
    hooks.submitted(Prompted(member.id, clock.now(), None, PromptId("other"), "Check only"), Position())
    clock.advance(5)
    assert "Check that terminal" in await sending


@pytest.mark.parametrize("matching", [False, True])
async def test_a_backlogged_hook_can_only_confirm_words_spooled_after_the_send(tmp_path: Path, matching: bool) -> None:
    home, clock = Home(tmp_path), VirtualClock()
    member = Membership(SessionId("dev"), 4242, Path("/code/Shop"), tmp_path / "history")
    written: asyncio.Future[None] = asyncio.Future()
    pane = Pane(tmp_path / "default", "%3", "work", 1)
    hooks = HookReceipts(clock, home.spool, lambda sid: sessions.live_session(sid), typing_into(lambda _: written.set_result(None)))
    writer: PromptWriter = hooks
    sessions = new_sessions(clock=clock, keyboards=in_pane(pane), prepare_prompt=writer.prepare)
    await sessions.apply(Joined(member, "startup"))
    tools = draft_tools(sessions, HostName("desk"))
    await call(tools, "stage_draft", session=member.id, text="Check only", resolutions=[])
    prompt = {
        "hook_event_name": "UserPromptSubmit", "cwd": str(member.cwd), "session_id": member.id,
        "transcript_path": str(member.transcript), "prompt_id": "earlier", "prompt": "Check only",
    }
    _ = spool(home, prompt)
    confirmation: Awaitable[str] = reviewed(sessions, member.id)
    sending = asyncio.ensure_future(confirmation)
    await written
    _ = spool(home, {**prompt, "prompt_id": "later", "prompt": "Check only" if matching else "Other question"})
    # Release both records as one read. They have the same mtime, and
    # membership I/O for both finishes after the second submission.
    class HookReader(Protocol):
        def live(self, read: Read, at: float, /) -> Awaitable[None]: ...

    heard: HookReader = heard_by(home, sessions, submitted=hooks.submitted)
    records: list[Read] = []
    done: asyncio.Future[None] = asyncio.Future()

    async def live(read: Read, at: float) -> None:
        await heard.live(read, at)
        records.append(read)
        if len(records) == 2:
            done.set_result(None)

    read_live: Callable[[Read, float], Awaitable[None]] = live
    reading: Awaitable[None] = follow(home.spool, Woken(), {}, read_live, lambda _: None)
    reader = asyncio.ensure_future(reading)
    try:
        await done
        clock.advance(5)
        outcome = await sending
        if matching:
            assert outcome == "Sent the draft to Shop."
        else:
            assert "Check that terminal" in outcome
    finally:
        _ = reader.cancel()
        _ = await asyncio.gather(reader, return_exceptions=True)


@pytest.mark.parametrize("source", ["plugin", "transcript", "timeout", "resume"])
async def test_a_reviewed_app_draft_needs_new_evidence_from_that_conversation(tmp_path: Path, source: str) -> None:
    clock = VirtualClock()
    ordinary = Home(tmp_path / "existing")
    transcript = tmp_path / "project.jsonl"
    sid = SessionId("project")
    socket = tmp_path / "wrapper"
    member = Membership(sid, 301, Path("/code/shop"), transcript, socket if source == "plugin" else None,
                        Ordinary(tmp_path / "status", ordinary.spool / "project.jsonl"))
    fritters = FakeFritters({socket: member.pid})
    fritters.prompts[sid] = "ordinary"
    pane = Pane(tmp_path / "mux", "%8", "desk", 0)
    typed: list[Type[Input]] = []
    writer: PromptWriter = AppReceipts(clock, tmp_path / "app", lambda key: sessions.live_session(key),
                                       typing_into(typed.append), fritters)
    sessions = new_sessions(clock=clock, keyboards=in_pane(pane), prepare_prompt=writer.prepare)
    await sessions.apply(Joined(member, "startup"))
    await call(draft_tools(sessions, HostName("desk")), "stage_draft", session=sid, text="try again", resolutions=[])

    def line(session: str, text: str) -> str:
        return json.dumps({"type": "user", "sessionId": session, "message": {"role": "user", "content": text}},
                          separators=(",", ":")) + "\n"

    hook = {"session_id": sid, "hook_event_name": "UserPromptSubmit", "prompt": "try again"}
    _ = spool(ordinary, hook, pid=member.pid)
    _ = transcript.write_text(line(sid, "try again"))
    confirmation: Awaitable[str] = reviewed(sessions, sid)
    sending = asyncio.ensure_future(confirmation)
    await clock.sleeping(0.05)
    _ = spool(ordinary, hook, pid=999)
    with transcript.open("a") as stream:
        _ = stream.write(line("elsewhere", "try again") + line(sid, "old words"))
    clock.advance(0.05)
    await clock.sleeping(0.1)
    assert not sending.done()
    if source == "resume":
        await sessions.apply(Joined(member, "resume"))
    if source == "plugin":
        _ = spool(ordinary, hook, pid=member.pid)
    elif source != "timeout":
        with transcript.open("a") as stream:
            _ = stream.write(line(sid, " try again"))
    clock.advance(5 if source == "timeout" else 0.05)
    if source in {"resume", "timeout"}:
        assert "Check that terminal" in await sending
        assert sid not in sessions.pending_drafts
    else:
        assert await sending == "Sent the draft to shop."
    assert typed == [Submission(sid, Fritter(socket, member.pid) if source == "plugin" else pane,
                                Text(PromptText("try again")), "approval", "shop")]


async def test_a_foreground_change_during_app_draft_preparation_leaves_the_pane_untouched(tmp_path: Path) -> None:
    pane = Pane(tmp_path / "mux", "%8", "desk", 0)
    readings: list[Keyboard] = [pane, Behind(pane)]

    async def keyboards(pids: Sequence[int]) -> list[Keyboard]:
        return [readings.pop(0) for _ in pids]

    typed: list[Type[Input]] = []
    read: Callable[[Sequence[int]], Awaitable[list[Keyboard]]] = keyboards
    sessions = new_sessions(clock=VirtualClock(), keyboards=read, prepare_prompt=accepting(typed.append))
    sid = SessionId("desk")
    await sessions.apply(Joined(Membership(sid, 301, Path("/code/shop"), tmp_path / "desk.jsonl"), "startup"))
    await call(draft_tools(sessions, HostName("desk")), "stage_draft", session=sid, text="check", resolutions=[])
    result = await reviewed(sessions, sid)
    assert "Sent the draft" not in result
    assert not typed
    assert sid in sessions.pending_drafts
