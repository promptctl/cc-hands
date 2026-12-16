"""A permission hook as the plugin's script spools it and waits on its FIFO: it waits, and the voice answer or the deadline
decides it."""

import asyncio
import json
import os
from collections.abc import AsyncIterator, Coroutine, Mapping
from pathlib import Path

import pytest
from conftest import patiently
from fixtures.sessionregistry import new_sessions
from loguru import logger
from spooled import Listening, Waiting, append, listening, record
from test_draft_review import Conversation
from test_draft_review import call as voice_call
from test_narrator import rendered
from test_recall import written

from hands.core.effects import Allow, Asking, Heard, HookReply, Narrate, Withdraw
from hands.core.events import Joined, Located, PermissionRequested, StatusReported, Tick, ToolFinished
from hands.core.permissions import Answer, NotWaiting, SpokenAnswer
from hands.core.session import AskedQuestion, Held, Membership, Option, Permission, Plan, Question, RequestId, SessionId
from hands.core.status import Busy, Idle, Report, Stamp
from hands.sessions.audit import Entry
from hands.sessions.home import Home
from hands.sessions.hooks import PermissionHook
from hands.sessions.reader import Reader
from hands.sessions.recall import recall
from hands.sessions.registry import Sessions
from hands.sessions.tail import Tails
from hands.sessions.wide import WideEvent
from hands.virtualclock import VirtualClock
from hands.voice.speech import Narrated
from hands.voice.tool import Result, Tool
from hands.voice.tools import DENIED_BY_VOICE, SENT_BACK_BY_VOICE, permission_tools

SID = SessionId("0f1e2d3c-aaaa-bbbb-cccc-000000000002")
COMMON = {"session_id": SID, "transcript_path": "/nowhere/t.jsonl", "cwd": "/code/cc-hands"}
START = {**COMMON, "hook_event_name": "SessionStart", "source": "startup"}
ASK: dict[str, object] = {
    **COMMON,
    "hook_event_name": "PermissionRequest",
    "tool_name": "Bash",
    "tool_input": {"command": "rm -r build"},
    "permission_suggestions": [],
}
PROMPT = {**COMMON, "hook_event_name": "UserPromptSubmit", "prompt": "clean the build", "prompt_id": "p"}
# Past where the deadline hands no longer keeps stood, and a whole day of Claude Code's hook on.
LATE = 86400.0
BUSY = Report(Busy(), Stamp(1))


@pytest.fixture
def home(tmp_path: Path) -> Home:
    return Home(tmp_path)


@pytest.fixture
def clock() -> VirtualClock:
    return VirtualClock()


@pytest.fixture
async def heard(home: Home, clock: VirtualClock) -> AsyncIterator[Listening]:
    async with listening(home, new_sessions(clock=clock)) as hearing:
        yield hearing


@pytest.fixture
def sessions(heard: Listening) -> Sessions:
    return heard.sessions


def still_held(sessions: Sessions) -> bool:
    """Whether a dialog is still held: no reply has been decided for it."""
    return any(listing.session.dialogs for listing in sessions.live())


QUESTIONS: dict[str, object] = {
    "questions": [
        {
            "question": "Which color?",
            "header": "Color",
            "options": [{"label": "red", "description": "warm"}, {"label": "green", "description": "cool"}],
            "multiSelect": False,
        },
        {
            "question": "Which fruits?",
            "header": "Fruits",
            "options": [{"label": "pear", "description": ""}, {"label": "plum", "description": ""}],
            "multiSelect": True,
        },
    ]
}
QUESTION: dict[str, object] = {**ASK, "tool_name": "AskUserQuestion", "tool_input": QUESTIONS}
QUESTIONS_ASKED = (
    AskedQuestion("Which color?", (Option("red", "warm"), Option("green", "cool")), several=False),
    AskedQuestion("Which fruits?", (Option("pear", None), Option("plum", None)), several=True),
)


PLAN_TEXT = "# Plan\n\n1. Create hello.txt.\n2. Write hi into it.\n"
PLAN: dict[str, object] = {
    **ASK,
    "tool_name": "ExitPlanMode",
    "tool_input": {"plan": PLAN_TEXT, "planFilePath": "/nowhere/plan.md"},
}


async def asked(heard: Listening, payload: Mapping[str, object] = ASK) -> tuple[Waiting, Asking]:
    _ = await heard.hook(START)
    # A request is asked inside the turn a prompt opened, and the Stop that ends that turn names it.
    _ = await heard.hook(PROMPT)
    # Claude Code set the session busy before the prompt's hooks ran: only a running session can be held at a dialog.
    await heard.sessions.apply(StatusReported(SID, BUSY, at=0.0))
    shim = await heard.ask(payload)
    narrated = await heard.sessions.heard()
    assert isinstance(narrated, Narrate)
    return shim, narrated.moment


def named(sessions: Sessions, name: str) -> Tool[Result]:
    [tool] = [tool for tool in permission_tools(sessions) if tool.name == name]
    return tool


async def call(tool: Tool[Result], **arguments: object) -> dict[str, object]:
    return dict(await tool.body(**arguments))


def decision(stdout: str) -> object:
    return json.loads(stdout)["hookSpecificOutput"]["decision"]


async def test_a_voice_allow_is_what_the_waiting_hook_prints(heard: Listening, sessions: Sessions) -> None:
    shim, moment = await asked(heard)
    assert [[(held.on, held.request) for held in listing.session.dialogs] for listing in sessions.live()] == [
        [(moment.on, moment.request)]
    ]
    assert shim.unanswered(), "the hook returned before anyone answered"

    tool = named(sessions, "answer_permission")
    assert await call(tool, request=moment.request, decision="allow") == {"readback": "Allowed Bash for cc-hands."}
    stdout = await shim.printed()
    assert decision(stdout) == {"behavior": "allow"}
    assert [listing.session.dialogs for listing in sessions.live()] == [()]
    assert await call(tool, request=moment.request, decision="deny") == {
        "readback": "That request is no longer waiting for a voice answer: it was already answered, by voice or at the keyboard, or the session moved on past it."
    }


async def test_a_permission_request_held_is_one_event_saying_what_it_was_answered_or_that_its_hook_was_killed(
    home: Home, clock: VirtualClock
) -> None:
    recorded: list[Entry] = []

    def held() -> list[WideEvent]:
        return [entry for entry in recorded if isinstance(entry, WideEvent) and entry.event == "permission"]

    async with listening(home, new_sessions(clock=clock), record=recorded.append) as heard:
        sessions = heard.sessions
        shim, moment = await asked(heard)
        await call(named(sessions, "answer_permission"), request=moment.request, decision="allow")
        _ = await shim.printed()
        closed = await heard.ask(ASK)
        await sessions.heard()
        # The user answered at the dialog, which kills the hook.
        await heard.kill(closed)
        await heard.until(lambda: len(held()) >= 2)
    assert [(entry.outcome, entry.facts.get("decided")) for entry in held()] == [("ok", Allow()), ("cancelled", None)]


async def test_a_request_read_with_its_hook_s_going_holds_nothing_and_says_it_was_cancelled(
    home: Home, clock: VirtualClock
) -> None:
    recorded: list[Entry] = []

    def held() -> list[WideEvent]:
        return [entry for entry in recorded if isinstance(entry, WideEvent) and entry.event == "permission"]

    async with listening(home, new_sessions(clock=clock), record=recorded.append) as heard:
        _ = await heard.hook(START)
        _ = await heard.hook(PROMPT)
        await heard.sessions.apply(StatusReported(SID, BUSY, at=0.0))
        waiting = Waiting.made(home, SID)
        waiting.gone()
        # The user pressed Esc as the dialog came up: the request and what the hook's TERM trap wrote are read in one
        # go, the second heard before anything has waited on the first.
        append(home, SID, record(ASK, waiting), waiting.unheard())
        await heard.until(lambda: len(held()) >= 1)
        assert not still_held(heard.sessions)
    assert [(entry.outcome, entry.facts.get("decided")) for entry in held()] == [("cancelled", None)]


async def test_voice_answers_to_a_question_are_what_the_waiting_hook_prints_in_its_input(
    heard: Listening, sessions: Sessions
) -> None:
    shim, moment = await asked(heard, QUESTION)
    assert shim.unanswered(), "the hook returned before anyone answered"
    assert await call(named(sessions, "answer_question"), request=moment.request, answers=["green", "pear, plum"]) == {
        "readback": "Answered green; pear, plum for cc-hands."
    }
    stdout = await shim.printed()
    answers = {"Which color?": "green", "Which fruits?": "pear, plum"}
    assert decision(stdout) == {"behavior": "allow", "updatedInput": {**QUESTIONS, "answers": answers}}


@pytest.mark.parametrize(
    ("tool", "arguments", "readback"),
    [
        ("answer_question", {"answers": ["green"]}, "it asked 2 questions and was given 1 answers"),
        ("answer_permission", {"decision": "allow"}, "that request is a question"),
    ],
)
async def test_an_answer_that_does_not_fit_the_question_sends_nothing_and_it_still_waits(
    heard: Listening, sessions: Sessions, tool: str, arguments: dict[str, object], readback: str
) -> None:
    shim, moment = await asked(heard, QUESTION)
    assert readback in str((await call(named(sessions, tool), request=moment.request, **arguments))["readback"])
    assert shim.unanswered(), "the hook was answered with something that does not answer it"
    assert still_held(sessions), "the hook was answered with something that does not answer it"
    assert [[(held.on, held.request) for held in listing.session.dialogs] for listing in sessions.live()] == [
        [(moment.on, moment.request)]
    ]
    await call(named(sessions, "answer_question"), request=moment.request, answers=["red", "pear"])
    _ = await shim.printed()


async def test_an_empty_answer_leaves_its_question_unanswered(heard: Listening, sessions: Sessions) -> None:
    shim, moment = await asked(heard, QUESTION)
    assert await call(named(sessions, "answer_question"), request=moment.request, answers=["green", ""]) == {
        "readback": "Answered green; nothing for cc-hands."
    }
    stdout = await shim.printed()
    assert decision(stdout) == {
        "behavior": "allow",
        "updatedInput": {**QUESTIONS, "answers": {"Which color?": "green", "Which fruits?": ""}},
    }


@pytest.mark.parametrize(
    ("answers", "error"),
    [("green", "answers should be a list"), ([3], "answers[0] should be a string, got int")],
)
async def test_answers_that_do_not_parse_are_refused_out_loud(sessions: Sessions, answers: object, error: str) -> None:
    assert error in str((await call(named(sessions, "answer_question"), request="r", answers=answers))["error"])


def test_the_brain_takes_what_a_session_asks_as_a_turn_of_its_own_after_the_users() -> None:
    [narrated] = rendered(
        Narrate(Asking(SID, RequestId("r-1"), Permission("Bash", {"command": "ls"}))), names=lambda id: id
    )
    assert isinstance(narrated, Narrated)
    assert "is waiting for permission to use Bash" in narrated.text
    # Said as written if the brain cannot take it, so a session waiting on the user is still heard waiting.
    assert narrated.fallback == f"{SID} is waiting on you about Bash."
    # Told the user once the brain takes it, so what they say next is taken as their answer to it.
    assert narrated.session == SID


def test_a_question_reaches_the_model_whole_with_its_options_and_request_id() -> None:
    long = "a description long enough that the questions together run past what a tool input is shown " * 4
    asked = (
        AskedQuestion("Which color?", (Option("red", long), Option("green", None)), several=False),
        AskedQuestion("Which fruits?", (Option("pear", long), Option("plum", long)), several=True),
        AskedQuestion("Name it?", (), several=False),
    )
    [narrated] = rendered(Narrate(Asking(SID, RequestId("q-7"), Question(asked, {}))), names=lambda id: id)
    assert isinstance(narrated, Narrated)
    assert narrated.session == SID
    content = narrated.text
    assert f"1. Which color? Options: red ({long}); green." in content
    assert f"2. Which fruits? Options: pear ({long}); plum ({long}). More than one may be chosen." in content
    assert "3. Name it? Answered in the user's own words." in content
    assert "Request id: q-7" in content
    assert "answer_question" in content
    assert "cut short" not in content


@pytest.mark.parametrize(
    ("message", "agent_reads"), [("use git clean instead", "use git clean instead"), ("", DENIED_BY_VOICE)]
)
async def test_a_voice_deny_carries_its_message_to_the_agent(
    heard: Listening, sessions: Sessions, message: str, agent_reads: str
) -> None:
    shim, moment = await asked(heard)
    assert await call(
        named(sessions, "answer_permission"), request=moment.request, decision="deny", message=message
    ) == {"readback": "Denied Bash for cc-hands."}
    stdout = await shim.printed()
    assert decision(stdout) == {"behavior": "deny", "message": agent_reads}


async def test_a_request_nobody_answers_waits_past_any_clock_and_a_voice_answer_still_reaches_it(
    heard: Listening, sessions: Sessions, clock: VirtualClock
) -> None:
    """No answer is timed. Ticks well past where the old deadline stood, and past a day of them,
    neither deny it nor say anything of it, and the user's answer then is the one the hook prints."""
    shim, moment = await asked(heard)
    for at in (85.0, 90.0, 3600.0, LATE):
        clock.advance_to(at)
        await sessions.apply(Tick(at))
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(sessions.heard(), 0.1)
    assert shim.unanswered()
    assert await call(named(sessions, "answer_permission"), request=moment.request, decision="allow") == {
        "readback": "Allowed Bash for cc-hands."
    }
    stdout = await shim.printed()
    assert decision(stdout) == {"behavior": "allow"}


async def test_a_session_that_moves_on_lets_its_hook_return_undecided(heard: Listening, sessions: Sessions) -> None:
    shim, _ = await asked(heard)
    # Claude Code says it is at its prompt: the dialog was answered at the keyboard, or escaped, and the turn is over.
    await sessions.apply(StatusReported(SID, Report(Idle(), Stamp(2)), at=1.0))
    # Empty output decides nothing, so Claude Code's own dialog, or the keyboard answer it already had, stands.
    assert await shim.printed() == ""


async def test_a_hook_that_went_away_is_neither_answered_nor_spoken_of(
    heard: Listening, sessions: Sessions, clock: VirtualClock
) -> None:
    logged: list[str] = []
    sink = logger.add(lambda message: logged.append(message.record["message"]), level="INFO")
    try:
        shim, moment = await asked(heard)
        await heard.kill(shim)
        clock.advance_to(LATE)
        await sessions.apply(Tick(clock.at))
    finally:
        logger.remove(sink)
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(sessions.heard(), 0.1)
    assert [line for line in logged if moment.request in line] == [
        f"the hook for session {moment.session} request {moment.request} closed"
    ]


async def asking_in_process(heard: Listening) -> tuple[PermissionRequested, asyncio.Task[HookReply]]:
    """A permission request r1 asked straight of the registry, as a hook handler would, once its dialog is heard."""
    sessions = heard.sessions
    _ = await heard.hook(START)
    await sessions.apply(StatusReported(SID, BUSY, at=0.0))
    request = PermissionRequested(SID, at=0.0, request=RequestId("r1"), on=Permission("Bash", {}), mode=None)
    waiting = asyncio.create_task(sessions.waited(request, sessions.hold(request)))
    await sessions.heard()
    return request, waiting


async def test_a_reply_decided_as_the_hook_closes_is_logged_as_never_delivered(
    heard: Listening, sessions: Sessions
) -> None:
    logged: list[str] = []
    sink = logger.add(lambda message: logged.append(message.record["message"]), level="INFO")
    try:
        request, waiting = await asking_in_process(heard)
        sessions.answer(request.request, Allow())
        waiting.cancel()  # the connection closes before the handler resumes with the reply
        with pytest.raises(asyncio.CancelledError):
            await waiting
    finally:
        logger.remove(sink)
    assert f"the hook for session {SID} request r1 closed; its reply Allow() was never delivered" in logged


async def waits_on_its_reply(handler: asyncio.Task[HookReply], sessions: Sessions, request: RequestId) -> None:
    """Return once the started handler is past applying its request: the future it is suspended on is its reply's."""
    await patiently(
        lambda: handler._fut_waiter is sessions._waiting.get(request),  # (asyncio keeps what a task waits on private)
        lambda: None,
    )


async def test_a_reply_decided_while_a_closed_hooks_cancellation_is_in_flight_is_dropped(
    heard: Listening, sessions: Sessions
) -> None:
    logged: list[str] = []
    sink = logger.add(lambda message: logged.append(message.record["message"]), level="INFO")
    try:
        request, waiting = await asking_in_process(heard)
        await waits_on_its_reply(waiting, sessions, request.request)
        waiting.cancel()  # cancels the request's future at once; the handler forgets the request only when it next runs
        # The answer cannot be handed to the closed hook.
        assert sessions.answer(request.request, Allow()) == NotWaiting(request.request)
        with pytest.raises(asyncio.CancelledError):
            await waiting
    finally:
        logger.remove(sink)
    assert f"reply Allow() for session {SID} request r1 was never delivered: its hook has closed" in logged


async def test_a_reply_decided_after_shutdown_let_its_hook_go_is_logged_as_never_delivered(
    heard: Listening, sessions: Sessions
) -> None:
    logged: list[str] = []
    sink = logger.add(lambda message: logged.append(message.record["message"]), level="INFO")
    try:
        request, waiting = await asking_in_process(heard)
        sessions.release_waiting()
        # The hook already has its withdrawal.
        assert sessions.answer(request.request, Allow()) == NotWaiting(request.request)
        assert await waiting == Withdraw()
    finally:
        logger.remove(sink)
    assert (
        f"reply Allow() for session {SID} request r1 was never delivered: its hook was already given Withdraw()"
        in logged
    )


async def test_a_daemon_shutting_down_lets_a_waiting_hook_go_instead_of_waiting_out_its_day(
    home: Home, clock: VirtualClock
) -> None:
    async with listening(home, new_sessions(clock=clock)) as heard:
        shim, _ = await asked(heard)
    # Empty output decides nothing: Claude Code's own dialog stands.
    assert await shim.printed() == ""


async def test_a_hook_that_asks_after_shutdown_began_is_let_go_at_once(heard: Listening, sessions: Sessions) -> None:
    _ = await heard.hook(START)
    sessions.release_waiting()
    request = PermissionRequested(SID, at=0.0, request=RequestId("late"), on=Permission("Bash", {}), mode=None)
    assert await sessions.waited(request, sessions.hold(request)) == Withdraw()


async def test_tool_calls_from_a_session_that_never_joined_are_not_warned_about(sessions: Sessions) -> None:
    # Every tool call of a session started before the daemon would otherwise bury the warnings that matter.
    levels: list[str] = []
    sink = logger.add(lambda message: levels.append(message.record["level"].name), level="DEBUG")
    try:
        await sessions.apply(ToolFinished(SID, at=1.0, call=Permission("Bash", {}), mode=None))
    finally:
        logger.remove(sink)
    assert levels == ["DEBUG"]


async def test_a_request_from_a_session_this_daemon_never_met_joins_it_and_is_answered_aloud(
    heard: Listening, sessions: Sessions
) -> None:
    # A session running since before the plugin was: no SessionStart ever fired, so the request is where it joins.
    shim = await heard.ask(ASK)
    narrated = await sessions.heard()
    assert isinstance(narrated, Narrate)
    assert await call(named(sessions, "answer_permission"), request=narrated.moment.request, decision="allow") == {
        "readback": "Allowed Bash for cc-hands."
    }
    stdout = await shim.printed()
    assert decision(stdout) == {"behavior": "allow"}


async def test_a_voice_answer_after_the_hook_went_away_is_told_nothing_was_answered(
    heard: Listening, sessions: Sessions
) -> None:
    shim, moment = await asked(heard)
    await heard.kill(shim)
    assert [listing.session.dialogs for listing in sessions.live()] == [()]
    assert await call(named(sessions, "answer_permission"), request=moment.request, decision="allow") == {
        "readback": "That request is no longer waiting for a voice answer: it was already answered, by voice or at the keyboard, or the session moved on past it."
    }


async def test_the_tool_running_after_a_keyboard_answer_lets_the_hook_go(heard: Listening) -> None:
    shim, _ = await asked(heard)
    finished = {
        **COMMON,
        "hook_event_name": "PostToolUse",
        "tool_name": "Bash",
        "tool_input": {"command": "rm -r build"},
        "tool_use_id": "t",
        "tool_response": {},
    }
    _ = await heard.hook(finished)
    assert await shim.printed() == ""


@pytest.mark.parametrize(
    ("arguments", "error"),
    [
        ({"request": "r", "decision": "maybe"}, "decision should be 'allow' or 'deny', got 'maybe'"),
        ({"request": "r", "decision": "allow", "message": "sure"}, "a message goes only with deny"),
        ({"request": "", "decision": "allow"}, "request should be the request id string"),
    ],
)
async def test_an_answer_that_does_not_parse_is_refused_out_loud(
    sessions: Sessions, arguments: dict[str, object], error: str
) -> None:
    assert error in str((await call(named(sessions, "answer_permission"), **arguments))["error"])


def test_the_tools_say_their_arguments(sessions: Sessions) -> None:
    tools = permission_tools(sessions)
    assert [(tool.name, tool.required) for tool in tools] == [
        ("answer_permission", ("request", "decision")),
        ("answer_question", ("request", "answers")),
        ("answer_plan", ("request", "decision")),
        ("repeat_decision", ("request",)),
    ]


def test_a_request_reaches_the_model_with_its_tool_input_and_request_id() -> None:
    moment = Asking(SID, RequestId("r-42"), Permission("Bash", {"command": "rm -r build"}))
    [narrated] = rendered(Narrate(moment), names=lambda id: id)
    assert isinstance(narrated, Narrated)
    content = narrated.text
    assert "session 0f1e2d3c-aaaa-bbbb-cccc-000000000002 is waiting for permission to use Bash" in content
    assert '{"command": "rm -r build"}' in content
    assert "Request id: r-42" in content


SET_MODE = (
    [{"type": "setMode", "mode": "acceptEdits", "destination": "session"}],
    [{"type": "setMode", "mode": "default", "destination": "session"}],
)


@pytest.mark.parametrize(
    ("choice", "permissions", "readback"),
    [
        # No mode set: ExitPlanMode goes back to the mode the session had before it planned, bypass or auto included.
        ("approve", [], "Approved its plan for cc-hands, in the mode it had before planning."),
        ("auto-accept edits", SET_MODE[0], "Approved its plan for cc-hands, with its edits accepted automatically."),
        ("manually approve edits", SET_MODE[1], "Approved its plan for cc-hands, asking you about each edit."),
    ],
)
async def test_a_plan_approved_by_voice_leaves_plan_mode_for_the_mode_chosen(
    heard: Listening, sessions: Sessions, choice: str, permissions: list[object], readback: str
) -> None:
    shim, moment = await asked(heard, PLAN)
    assert moment.on == Plan(PLAN_TEXT)
    assert shim.unanswered(), "the hook returned before anyone answered"
    assert await call(named(sessions, "answer_plan"), request=moment.request, decision=choice) == {"readback": readback}
    stdout = await shim.printed()
    assert decision(stdout) == {"behavior": "allow", "updatedInput": {}, "updatedPermissions": permissions}


@pytest.mark.parametrize(
    ("message", "agent_reads"), [("split step 2 in two", "split step 2 in two"), ("", SENT_BACK_BY_VOICE)]
)
async def test_a_plan_sent_back_by_voice_tells_the_agent_what_to_change(
    heard: Listening, sessions: Sessions, message: str, agent_reads: str
) -> None:
    shim, moment = await asked(heard, PLAN)
    assert await call(
        named(sessions, "answer_plan"), request=moment.request, decision="keep planning", message=message
    ) == {"readback": "Sent its plan back to keep planning for cc-hands."}
    stdout = await shim.printed()
    assert decision(stdout) == {"behavior": "deny", "message": agent_reads}


async def test_a_plan_allowed_as_a_permission_sends_nothing_and_it_still_waits(
    heard: Listening, sessions: Sessions
) -> None:
    shim, moment = await asked(heard, PLAN)
    assert "that request is a plan" in str(
        (await call(named(sessions, "answer_permission"), request=moment.request, decision="allow"))["readback"]
    )
    assert shim.unanswered(), "a plain allow would leave plan mode for a mode nobody chose"
    assert still_held(sessions), "a plain allow would leave plan mode for a mode nobody chose"
    await call(named(sessions, "answer_plan"), request=moment.request, decision="keep planning")
    _ = await shim.printed()


async def test_feedback_for_a_plan_sent_to_a_permission_sends_nothing_and_it_still_waits(
    heard: Listening, sessions: Sessions
) -> None:
    shim, moment = await asked(heard)
    assert "that request is a permission" in str(
        (await call(named(sessions, "answer_plan"), request=moment.request, decision="keep planning", message="x"))[
            "readback"
        ]
    )
    assert shim.unanswered(), "a tool was refused with feedback meant for a plan"
    assert still_held(sessions), "a tool was refused with feedback meant for a plan"
    await call(named(sessions, "answer_permission"), request=moment.request, decision="deny")
    _ = await shim.printed()


@pytest.mark.parametrize(
    ("arguments", "error"),
    [
        (
            {"decision": "yes"},
            "decision should be 'approve', 'auto-accept edits', 'manually approve edits', or 'keep planning'",
        ),
        ({"decision": "approve", "message": "go"}, "a message goes only with keep planning"),
        ({"decision": "approve", "message": 3}, "message should be a string"),
        ({"decision": "keep planning", "message": 3}, "message should be a string"),
    ],
)
async def test_plan_answers_that_do_not_parse_are_refused_out_loud(
    sessions: Sessions, arguments: dict[str, object], error: str
) -> None:
    assert error in str((await call(named(sessions, "answer_plan"), request="r", **arguments))["error"])


def test_a_plan_reaches_the_model_whole_with_its_request_id() -> None:
    long = "\n".join(
        f"{step}. A step described at length so the plan runs past what a tool input is shown." for step in range(1, 30)
    )
    [narrated] = rendered(Narrate(Asking(SID, RequestId("p-3"), Plan(long))), names=lambda id: id)
    assert isinstance(narrated, Narrated)
    content = narrated.text
    assert long in content
    assert "Request id: p-3" in content
    assert "answer_plan" in content


async def test_a_permission_request_is_held_in_the_model_before_reader_asked_returns_with_its_session_joined(
    sessions: Sessions,
) -> None:
    """[LAW:no-ambient-temporal-coupling] held as its hook arrives: nothing is awaited between the post and the hold, so no
    hook still being applied and no read of Claude Code through now comes first."""
    member = Membership(SID, pid=os.getpid(), cwd=Path("/code/a"), transcript=Path("/nowhere.jsonl"))
    asked = PermissionRequested(SID, at=0.0, request=RequestId("r1"), on=Permission("Bash", {}), mode=None)
    reader = Reader(sessions, Tails(sessions), sessions.apply)
    replying = reader.asked(PermissionHook("PermissionRequest", SID, Located(member), "p1", "Bash", asked))
    held = sessions.live_session(SID)
    assert held is not None
    assert held.dialogs == (Held(on=asked.on, request=asked.request, asked=asked.at),)
    sessions.answer(asked.request, Allow())
    assert replying.done()
    assert replying.result() == Allow()


async def test_an_answer_has_replied_to_its_hook_by_the_time_it_returns(heard: Listening, sessions: Sessions) -> None:
    _ = await heard.hook(START)
    asked = PermissionRequested(SID, at=0.0, request=RequestId("r1"), on=Permission("Bash", {}), mode=None)
    replying = sessions.hold(asked)
    sessions.answer(asked.request, Allow())
    assert replying.done()
    assert replying.result() == Allow()


async def test_a_hold_the_model_could_not_decide_raises_and_leaves_nothing_for_shutdown_to_let_go(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken(*_: object) -> None:
        raise RuntimeError("the reducer broke")

    monkeypatch.setattr("hands.sessions.registry.reduce", broken)
    sessions = new_sessions(clock=VirtualClock())
    asked = PermissionRequested(SID, at=0.0, request=RequestId("r1"), on=Permission("Bash", {}), mode=None)
    with pytest.raises(RuntimeError, match="the reducer broke"):
        sessions.hold(asked)
    logged: list[str] = []
    sink = logger.add(lambda message: logged.append(message.record["message"]), level="INFO")
    try:
        sessions.release_waiting()
    finally:
        logger.remove(sink)
    assert logged == []


async def test_a_held_request_s_reply_is_never_an_error_though_performing_what_its_hold_decided_failed() -> None:
    """The hold's future resolves only with a reply: what failed performing the rest of what was decided is the
    registry's to say, on its applied event and its line."""

    def failing(_: Heard) -> None:
        raise RuntimeError("the narration sink broke")

    sessions = new_sessions(clock=VirtualClock(), heard_sink=failing)
    await sessions.apply(
        Joined(Membership(SID, pid=os.getpid(), cwd=Path("/code/a"), transcript=Path("/nowhere.jsonl")), "startup")
    )
    asked = PermissionRequested(SID, at=0.0, request=RequestId("r1"), on=Permission("Bash", {}), mode=None)
    replying = sessions.hold(asked)
    for _ in range(5):
        await asyncio.sleep(0)
    assert not replying.done()
    sessions.answer(asked.request, Allow())
    assert replying.result() == Allow()


@pytest.mark.parametrize("received", [False, True])
async def test_speech_and_recall_wait_for_the_same_hook_write(home: Home, clock: VirtualClock, received: bool) -> None:
    entries: list[Entry] = []
    recorded: asyncio.Future[None] = asyncio.Future()

    def record_entry(entry: Entry) -> None:
        entries.append(entry)
        if isinstance(entry, WideEvent) and isinstance(entry.facts.get("applied"), Answer):
            recorded.set_result(None)

    sessions = new_sessions(clock=clock, record=record_entry)
    member = Membership(SID, 441, Path("/work/Shop"), home.root / "sample.jsonl")
    await sessions.apply(Joined(member, "startup"))
    requested = PermissionRequested(SID, 1, RequestId("allow"), Permission("Bash", {"command": "ls"}), None)
    delivered: asyncio.Future[bool] = asyncio.Future()
    hook = sessions.hold(requested, delivered=delivered)
    job: Coroutine[object, object, dict[str, object]] = call(
        named(sessions, "answer_permission"), request="allow", decision="allow"
    )
    confirming = asyncio.create_task(job)
    assert await hook == Allow()
    assert not recorded.done()
    assert not confirming.done()
    delivered.set_result(received)
    result = await confirming
    await recorded
    _ = written(home, entries)
    [answer] = [m for m in recall(home.audit, [], 20).moments if m.kind == "answered"]
    if received:
        assert "Allowed Bash for Shop" in str(result)
        assert answer.heading == "allowed in Shop"
    else:
        assert "didn’t reach Shop" in str(result)
        assert "terminal" in str(result)
        assert answer.heading == "answer undelivered in Shop"
        assert "terminal" in answer.text


async def test_a_gone_fifo_cannot_confirm_a_denial(heard: Listening, sessions: Sessions) -> None:
    shim, moment = await asked(heard)
    shim.gone()
    result = await call(named(sessions, "answer_permission"), request=moment.request, decision="deny")
    assert "didn’t reach cc-hands" in str(result)
    assert "terminal" in str(result)


async def test_spoken_decisions_reach_the_waiting_program_as_separate_replies(tmp_path: Path) -> None:
    desk = Conversation(tmp_path)
    operations: list[str] = []
    reason = "Ask me before changing the database."

    def answer(words: str) -> SpokenAnswer:
        return SpokenAnswer(desk.actions.questions_at_start("desk"), words)

    async with listening(desk.home, desk.sessions) as heard:
        for action, choice in (("change the database", "deny"), ("list the tables", "allow")):
            shim, moment = await asked(heard, {**ASK, "tool_input": {"command": action}})
            question = f"cc-hands wants to {action}. Allow it?"
            offered = desk.actions.question(moment, question)
            assert offered is not None
            receipt = offered[1].receipt
            assert receipt is not None
            receipt.confirm()
            if choice == "deny":
                replay = await voice_call(desk, "repeat_decision", request=moment.request, response=answer("Repeat that."))
                assert replay["says"] == question
                assert shim.unanswered()
            result = await voice_call(
                desk, "answer_permission", request=moment.request, decision=choice,
                message=reason if choice == "deny" else "",
                response=answer(f"Deny that. {reason}" if choice == "deny" else "Allow it."),
            )
            assert not shim.unanswered()
            received = decision(await shim.printed())
            if received == {"behavior": "allow"}:
                operations.append(action)
            else:
                assert received == {"behavior": "deny", "message": reason}
            assert result["says"] == ("Denied Bash for cc-hands." if choice == "deny" else "Allowed Bash for cc-hands.")
    assert operations == ["list the tables"]
