"""The brain's LLM stage in a running pipeline: a turn goes to the brain, its words come off the wire as LLM text.

The brain is a stand-in whose turns end when the test says, and the wire is what the proxy would tell: each request as
it leaves, each text delta as it arrives, each exchange once it ends. So every order the real pieces can arrive in is
set up on purpose, not waited for.
"""

import asyncio
import itertools
import json
from collections.abc import AsyncGenerator, Awaitable, Callable, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Protocol, override

import pytest
from conftest import running, settled
from doorbell import Doorbell
from faketerminals import EMPTY_CLAUDE_PROMPT, PASTE_END, PASTE_START, FakeFritters, FakePane, FakeServer, FakeTerminals
from fixtures.sessionregistry import new_sessions
from hosthub import HUB, Hub
from pipecat.frames.frames import (
    ErrorFrame,
    Frame,
    InterruptionFrame,
    LLMContextFrame,
    LLMTextFrame,
    TTSSpeakFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection
from pipecat.utils.errors import ErrorCategory
from spoken import Received, Spoken
from test_completed_answers import HOW, announced, finish_how_to, finish_suite, listening, shop_reply
from test_draft_review import BILL, QUESTION, SHOP, Conversation
from test_draft_review import call as draft_call
from test_draft_review import start as start_conversation
from test_hosts import FIRST, A
from test_hosts import peer as session_peer
from test_hosts import running as host_connections
from test_narrator import heard as unasked

from hands.brain import stage
from hands.brain.mcp import CallSpans
from hands.brain.process import (
    BARGED_IN,
    BROKEN,
    NOBODY,
    STOPPED,
    TYPED,
    UNANSWERED,
    Asked,
    BrainAnswered,
    BrainEnded,
    BrainStopped,
    ClaudeTurn,
    NotTaken,
    Seen,
    model,
)
from hands.brain.stage import (
    ACKNOWLEDGE_SECONDS,
    ACTED_UNTOLD,
    ANSWERS,
    FAILED_AFTER,
    OWED,
    SILENT,
    BrainStage,
    Broken,
    HandsAsked,
    UserAsked,
)
from hands.core import place
from hands.core.attention import Attention
from hands.core.brainwork import AlreadyEnded, Idle, NotWorking, Running, Stopping, Working
from hands.core.effects import Allow, Deny, Input, Narrate, Type
from hands.core.effects import Heard as SessionEvent
from hands.core.events import Ending, Joined, PermissionRequested
from hands.core.front import ClientSessionOpened, FrontUnread, InFront, NoSessionInFront, SessionInFront, told
from hands.core.place import ClientCall, Modality
from hands.core.playback import Bookmark, Labelled, Own, hands_says
from hands.core.session import DenyAndInterrupt, Membership, Permission, PromptId, RequestId, SessionId
from hands.core.spoken import spoken as spoken_text
from hands.core.stopfailure import LoginExpired, StopFailed
from hands.core.tmux import Keyboard, Pane
from hands.core.trace import Span
from hands.core.wire import (
    Answering,
    BlockStarted,
    BlockStopped,
    Exchanged,
    Fork,
    Garbled,
    Heard,
    JsonDelta,
    Kind,
    MainTurn,
    Reached,
    Route,
    Send,
    Sent,
    StreamError,
    Synthesize,
    Tail,
    TextDelta,
    Unknown,
    Unreached,
    Unreadable,
    UsageLimitReached,
    unstreamed,
)
from hands.daemon.run import report_own
from hands.sessions.audit import AuditLog, Entry
from hands.sessions.delivery import Connecting
from hands.sessions.delta import NoChanges
from hands.sessions.model_facts import (
    ModelActedUntold,
    ModelFact,
    ModelFailed,
    ModelFault,
    ModelReplyEmpty,
    ModelUnanswered,
    ModelUnreachable,
)
from hands.sessions.overview import selected_reader
from hands.sessions.recall import recall
from hands.sessions.registry import Sessions
from hands.sessions.reporter import Delivering, Reporter, keep_reporting
from hands.sessions.terminals import type_into
from hands.sessions.wide import WideEvent, root
from hands.virtualclock import VirtualClock
from hands.voice.braindoor import ServedTool, stay_silent_tool
from hands.voice.clips import Clip
from hands.voice.conversation import ReplyStarted, ReplyText, UserWords
from hands.voice.directed import DirectedActions, directed_tools
from hands.voice.floor import AnnouncementsReady
from hands.voice.floorcontrol import FloorControl
from hands.voice.player import LineFrame, line_frame
from hands.voice.selection import ConversationSelections, session_detail_tool
from hands.voice.speech import Aloud, Narrated, Unprompted
from hands.voice.tool import Result, read_back, result_of, tool
from hands.voice.trigger import Trigger
from hands.voice.turnstop import ClipDiscarded, GateTurnOpened, TurnOpened
from hands.voice.voiceturn import TurnId

BRAIN = SessionId("brain-session")
ANSWERED = BrainAnswered("p1", None)
TAIL = "[hands] The Claude Code sessions running now: none of note."
# The span a routed request is compared with, its own kept apart in the rig's spans.
APART = Span("", "", None)
UNREAD = FrontUnread("not read in this test")
# A user's turn as the rig records it: the screen left unread, read in no time on the rig's clock.
ASKED = UserAsked("screen", "push-to-talk", UNREAD, 0.0)


def heard(words: str) -> str:
    """A user's turn as the brain is asked it at the desk, with the screen left unread."""
    return f"{words}\n\n{place.told('screen')}"


async def stage_draft(session: str, text: str) -> Result:
    """Stage a draft."""
    return {"readback": f"staged for {session}: {text}"}


def amended(session: str, text: str) -> Result:
    """What amending a draft hands back: its change, read back by hands, and told the brain by its label."""
    return read_back(f"amended for {session}: {text}", f"the amended draft for {session} read back")


async def amend_draft(session: str, text: str) -> Result:
    """Amend a draft, which hands reads back itself."""
    return amended(session, text)


async def read_session(session: str) -> Result:
    """Read a session."""
    return {"steps": []}


TOOLS: Sequence[ServedTool] = (
    ServedTool(tool(stage_draft), "reply"),
    ServedTool(tool(amend_draft), "silence"),
    # hands' own: whether a turn may close on it is read off its `then`, so the rig's must be the real one's.
    stay_silent_tool(),
    ServedTool(tool(read_session), "reply"),
)


@dataclass
class FakeBrain:
    """A brain whose every turn ends when the test ends it."""

    changed: Callable[[], None] = field(kw_only=True)
    session: SessionId = BRAIN
    asked: list[str] = field(default_factory=list[str])
    turns: list[asyncio.Future[BrainEnded]] = field(default_factory=list[asyncio.Future[BrainEnded]])
    # How many times the stage asked the brain to stop the turn in flight.
    interrupts: int = 0
    # Each turn's teller of the permissions it holds.
    tellers: list[Callable[[Asked], None]] = field(default_factory=list[Callable[[Asked], None]])

    # The turn of Claude Code's the brain runs now, as its `ClaudeTurns` would say: the one each turn asked opens, until
    # the test ends it, or one Claude Code opened itself (`opens`).
    running: ClaudeTurn | None = None
    # The turn of Claude Code's that answers the turn asked, as the brain's `answering` says: the one it opens, unless
    # the test files its words elsewhere.
    answers: ClaudeTurn | None = None
    # The turn of Claude Code's each stop was asked for.
    stopped: list[ClaudeTurn | None] = field(default_factory=list["ClaudeTurn | None"])

    async def ask(self, text: str, asks: Callable[[Asked], None]) -> BrainEnded:
        self.asked.append(text)
        self.tellers.append(asks)
        turn = asyncio.get_running_loop().create_future()
        self.turns.append(turn)
        self.running = self.answers = ClaudeTurn(
            frozenset({PromptId(f"p{len(self.asked)}")}),
            TYPED,
            asyncio.get_running_loop().create_future(),
            awaited=True,
        )
        self.changed()
        return await asyncio.shield(turn)

    def current(self) -> ClaudeTurn | None:
        return self.running

    def answering(self) -> ClaudeTurn | None:
        return self.answers

    def opens(self, opener: str = "notified") -> ClaudeTurn:
        """A turn Claude Code opened itself, which it runs now: ended by the test, through its `ended`."""
        self.running = ClaudeTurn(
            frozenset({PromptId(f"n{id(self)}")}), opener, asyncio.get_running_loop().create_future()
        )
        return self.running

    # The brain's session, as the brain's own model holds it: what a permission is held in, and settled through.
    sessions: Sessions = field(kw_only=True)
    held: int = 0

    def permit(self, tool: str, input: dict[str, object]) -> Asked:
        """The turn in flight holding a permission its setup asks about, as the real brain does at its hook: held in the
        brain's model, and put to the user as a view of it."""
        held = self.holding(tool, input)
        self.tellers[-1](held)
        return held

    def holding(self, tool: str, input: dict[str, object]) -> Asked:
        """A permission held in the brain's model, as the brain holds one at its hook, not yet put to any turn."""
        if self.sessions.live_session(self.session) is None:
            self.sessions.hear(
                Joined(
                    Membership(self.session, pid=1, cwd=Path("/brain"), transcript=Path("/brain/t.jsonl")), "startup"
                )
            )
        self.held += 1
        permission = Permission(tool, input)
        asked = PermissionRequested(self.session, at=0.0, request=RequestId(f"r{self.held}"), on=permission, mode=None)
        replying = self.sessions.hold(asked)
        replying.add_done_callback(lambda _: self.changed())
        return Asked(permission, asked.request, replying, self.sessions, self.session)

    def interrupt(self, running: ClaudeTurn | None) -> bool:
        """Asked to stop a turn of Claude Code's, as the real brain is: whether there was one. The test ends it, as Escape would."""
        self.interrupts += 1
        self.stopped.append(running)
        return (running is self.answers and bool(self.turns) and not self.turns[-1].done()) or (
            running is not None and running.opener != TYPED and not running.ended.done()
        )

    def end(self, answered: BrainEnded = ANSWERED) -> None:
        self.turns[-1].set_result(answered)
        self._over()

    def fail(self, error: Exception) -> None:
        self.turns[-1].set_exception(error)
        self._over()

    def _over(self) -> None:
        # Told, Claude Code's turn is no longer the one it runs.
        if self.running is not None and self.running is self.answers:
            self.running = None
        self.answers = None


class StageSpeaker(Spoken):
    """Tell the rig when a frame has changed what its speaker observed."""

    def __init__(self, changed: Callable[[], None]) -> None:
        super().__init__()
        self.changed = changed

    @override
    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        self.changed()


MAIN_TURN = MainTurn(None)


@dataclass
class Rig:
    worker: PipelineWorker
    bell: Doorbell
    stage: BrainStage
    brain: FakeBrain
    out: Spoken
    recorded: list[Entry]
    errors: list[ErrorFrame]
    # How the sessions stand, as the registry would compose it when a request leaves.
    standing: list[str]
    # The stage's clock, which the test moves.
    clock: VirtualClock
    # Each session the stage moved the focus to, with how many turns the brain had been asked as it moved.
    refocused: list[tuple[SessionId, int]]
    # What is in front on the Mac's screen as a user's turn is submitted: the last of these, read when it is asked.
    fronts: list[InFront]
    client_fronts: dict[ClientCall, InFront]
    # The stage asking the brain each turn, as the daemon runs it beside the pipeline.
    asking: asyncio.Task[None]
    # Whether the user can see a screen as their turn is submitted: the last of these.
    modalities: list[Modality]
    # The trigger that opened the gate's last turn: the last of these.
    triggers: list[Trigger]
    # Each running call's span, as hands' MCP server finds it.
    call_spans: CallSpans
    floor: FloorControl
    # What the user set hands to say unprompted, the last of these, read as each turn nobody waits on starts.
    attention: list[Attention]
    exchanges: int = 0
    # The span each request sent on carries, in the order they left.
    spans: list[Span] = field(default_factory=list[Span])
    # The exchanges whose reply has a text block streaming, as the wire opens one ahead of its first delta, with its index.
    voicing: dict[str, int] = field(default_factory=dict[str, int])
    # How many blocks each exchange's reply has opened: the next one's index, as the wire numbers them.
    blocks: dict[str, int] = field(default_factory=dict[str, int])

    async def until(self, what: Callable[[], bool]) -> None:
        """Until `what` holds and the speaker has everything the stage handed on by then.

        The fixture rings when a frame, recorded event, brain request, permission decision or pipeline error arrives.
        An event can be recorded before the speaker gets the words it describes.
        """
        await self.bell.until(what)
        await self.heard_out()

    async def drain(self) -> None:
        """What the test queued has reached the speaker, and what runs beside the frames has had the loop's turns: where a
        test asserts what has not happened."""
        await self.heard_out()
        await settled()

    async def heard_out(self) -> None:
        reached = asyncio.Event()
        await self.worker.queue_frame(Received(reached.set))
        await reached.wait()

    async def turned(self, count: int = 1) -> None:
        """Until `count` of the brain's turns have ended."""
        await self.until(lambda: len(turns(self.recorded)) >= count)

    async def say(self, words: str) -> None:
        """The user aggregator handing on the words of a turn as it ends."""
        asked = len(self.brain.asked)
        await self.worker.queue_frame(UserWords(words))
        await self.until(lambda: len(self.brain.asked) > asked)

    def request(
        self, body: dict[str, object] | None = None, kind: Kind = MAIN_TURN, session: SessionId | None = BRAIN
    ) -> tuple[str, Route]:
        """A request leaving on the wire, asking for a stream as the brain's do unless its body says not: the stage hears it
        and decides where it goes."""
        self.exchanges += 1
        exchange = f"x{self.exchanges}"
        sent = Sent(
            exchange,
            session,
            kind,
            None,
            {"stream": True, **(body or {"messages": [{"role": "user", "content": "hi"}]})},
        )
        self.stage.hear(sent)
        route = self.stage.route(sent)
        # The span apart: where the request goes is what each test asserts, and what trace it is in is a few tests' own.
        self.spans.append(route.span)
        return exchange, replace(route, span=APART)

    def stream(self, exchange: str, *texts: str) -> None:
        """The reply's text, in the text block streaming, which the wire opens ahead of the first of it."""
        if exchange not in self.voicing:
            self.voicing[exchange] = self.block(exchange)
            self.stage.hear(Heard(exchange, BlockStarted(self.voicing[exchange], {"type": "text", "text": ""})))
        for text in texts:
            self.stage.hear(Heard(exchange, TextDelta(self.voicing[exchange], text)))

    def close(self, exchange: str) -> None:
        """The text block streaming whole: every word of it is on the wire."""
        self.stage.hear(Heard(exchange, BlockStopped(self.voicing.pop(exchange))))

    def calls(self, exchange: str, *calls: tuple[str, str]) -> None:
        """The reply making a whole block for each call, by id and name, as the stream carries it before the reply ends.
        The text block streaming ends as the first of them starts."""
        self.voicing.pop(exchange, None)
        for call, name in calls:
            index = self.block(exchange)
            self.stage.hear(
                Heard(exchange, BlockStarted(index, {"type": "tool_use", "id": call, "name": name, "input": {}}))
            )
            self.stage.hear(Heard(exchange, BlockStopped(index)))

    def call(self, exchange: str, call: str, name: str, *pieces: str) -> None:
        """The reply making one whole call block, its input streamed in `pieces`, as the wire carries a call's input."""
        self.voicing.pop(exchange, None)
        index = self.block(exchange)
        self.stage.hear(
            Heard(exchange, BlockStarted(index, {"type": "tool_use", "id": call, "name": name, "input": {}}))
        )
        for piece in pieces:
            self.stage.hear(Heard(exchange, JsonDelta(index, piece)))
        self.stage.hear(Heard(exchange, BlockStopped(index)))

    def block(self, exchange: str) -> int:
        """The index of the next block the exchange's reply opens."""
        index = self.blocks[exchange] = self.blocks.get(exchange, -1) + 1
        return index

    async def release(self, frame: VADUserStoppedSpeakingFrame | None = None) -> None:
        """The key let go, as Whisper tells it on its way to the stage: on words to transcribe, unless told otherwise."""
        released = self.out.releases
        await self.worker.queue_frame(VADUserStoppedSpeakingFrame() if frame is None else frame)
        await self.until(lambda: self.out.releases > released)

    async def interrupt(self) -> None:
        """The user interrupting, as the user aggregator broadcasts it: that the user started speaking, then the interruption."""
        interruptions = self.out.shape().count("InterruptionFrame")
        await self.worker.queue_frame(UserStartedSpeakingFrame())
        await self.worker.queue_frame(InterruptionFrame())
        await self.until(lambda: self.out.shape().count("InterruptionFrame") > interruptions)

    async def stop(self) -> None:
        """The user's turn stopping, as the user aggregator says of every turn it started, ahead of its words."""
        stops = self.out.stops
        await self.worker.queue_frame(UserStoppedSpeakingFrame())
        await self.until(lambda: self.out.stops > stops)

    async def barge_in(self, words: str) -> None:
        """The user's words, behind the interruption their turn opens with, as every turn that carries words opens with
        one, and the turn's stop."""
        await self.interrupt()
        await self.stop()
        await self.worker.queue_frame(UserWords(words))

    def at(self, when: float) -> None:
        """The stage's clock moved on to `when`, waking what it was waiting out by then."""
        self.clock.advance_to(when)

    async def elapse(self) -> None:
        """The pause before an acknowledgement, begun now, runs its time once it is waited out, and what it woke has run."""
        wakes = self.clock.now() + ACKNOWLEDGE_SECONDS
        await self.clock.sleeping(wakes)
        self.at(wakes)
        await self.heard_out()


@pytest.fixture
async def rig() -> AsyncGenerator[Rig, None]:
    async with stage_on() as running_stage:
        yield running_stage


@asynccontextmanager
async def stage_on(
    actions_on: Callable[[CallSpans, FloorControl], DirectedActions] | None = None,
    additional: Sequence[ServedTool] = (),
) -> AsyncGenerator[Rig, None]:
    clock = VirtualClock()
    bell: Doorbell | None = None

    def changed() -> None:
        if bell is not None:
            bell.ring()

    # The brain's model on the stage's one clock: what it holds is timed as the stage times it.
    brain = FakeBrain(
        sessions=model(NoChanges(), clock, lambda _: None, lambda _: None, lambda _: None), changed=changed
    )
    recorded: list[Entry] = []

    def record(entry: Entry) -> None:
        recorded.append(entry)
        changed()

    standing = [TAIL]
    refocused: list[tuple[SessionId, int]] = []
    # A screen left unread by default: its note is nothing, so the user's words reach the brain as they were said.
    fronts: list[InFront] = [UNREAD]
    client_fronts: dict[ClientCall, InFront] = {}

    async def refocus(session: SessionId) -> None:
        refocused.append((session, len(brain.asked)))

    async def front() -> InFront:
        return fronts[-1]

    modalities: list[Modality] = ["screen"]
    triggers: list[Trigger] = ["push-to-talk"]
    call_spans = CallSpans()

    out = StageSpeaker(changed)
    settings = [Attention()]
    floor = FloorControl(clock, record)
    directed = actions_on(call_spans, floor) if actions_on else None
    tools = [*TOOLS, *additional, *(ServedTool(act, "reply") for act in directed_tools(directed))] if directed else TOOLS
    stage = BrainStage(
        brain,
        tools,
        lambda: standing[-1],
        refocus,
        front,
        lambda: modalities[-1],
        lambda: triggers[-1],
        record,
        call_spans,
        out.next_barge_in,
        lambda: settings[-1],
        clock,
        when_gone=floor.when_gone,
        client_front=lambda call: client_fronts.get(call, UNREAD),
        directed=directed,
    )
    async with running([stage, out]) as run:
        # Share the pipeline's error notifications once the rig can wait on it.
        bell = run.bell
        # As the daemon runs it: a watch beside the pipeline.
        asking = asyncio.create_task(stage.ask_each())
        try:
            yield Rig(
                run.worker,
                bell,
                stage,
                brain,
                out,
                recorded,
                run.errors,
                standing,
                clock,
                refocused,
                fronts,
                client_fronts,
                asking,
                modalities,
                triggers,
                call_spans,
                floor,
                settings,
            )
        finally:
            asking.cancel()


def turns(recorded: Sequence[Entry]) -> list[WideEvent]:
    """The event each brain turn left, in the order they ended."""
    return [entry for entry in recorded if isinstance(entry, WideEvent) and entry.event == "voice.turn"]


def spoke(recorded: Sequence[Entry]) -> list[tuple[object, ...]]:
    """What each turn handed the speaker: its exchanges, words, readbacks, whether it was spoken over, who asked it, how
    long it waited behind the turn before it, and what it failed of."""
    facts = ("exchanges", "text", "readbacks", "interrupted", "asker", "queued_ms", "failed")
    return [tuple(turn.facts[fact] for fact in facts) for turn in turns(recorded)]


def answering(name: str, result: object, call_id: str = "t1") -> dict[str, object]:
    """A request whose last message hands the result of the brain's call to `name` back to the model."""
    return {
        "messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": [{"type": "tool_use", "id": call_id, "name": name, "input": {}}]},
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": call_id,
                        "content": [{"type": "text", "text": json.dumps(result)}],
                    }
                ],
            },
            # As Claude Code sends it: a message of its own after the results.
            {"role": "system", "content": [{"type": "text", "text": "<system-reminder>tokens left</system-reminder>"}]},
        ]
    }


async def test_a_finished_turn_hands_narrates_reaches_the_brain_as_a_typed_turn_of_its_own(rig: Rig) -> None:
    """What hands says aloud of a session's turn is the brain's own turn, so it can answer about what the user heard."""
    await rig.worker.queue_frame(
        Narrated(
            "[hands] The Claude Code session api finished a turn.",
            "api finished a turn, and I could not tell it.",
            SessionId("api"),
            (),
        )
    )
    await rig.until(lambda: rig.brain.asked == ["[hands] The Claude Code session api finished a turn."])
    exchange, _ = rig.request()
    rig.stream(exchange, "api opened pull request 68.")
    rig.brain.end()
    await rig.turned()
    assert rig.out.said() == ["api opened pull request 68."]
    assert ((exchange,), "api opened pull request 68.", (), False, HandsAsked(), 0.0, None) in spoke(rig.recorded)


async def test_the_brain_s_turn_telling_a_finished_turn_is_part_of_its_utterance_and_sent_between_its_markers(
    rig: Rig,
) -> None:
    """The utterance is open from when hands heard the turn to when it was heard: the brain's turn telling it is a part
    of it, in its trace, and what it says is led and closed by the frames the output transport reads its fate off."""
    utterance = unasked()
    await rig.worker.queue_frame(
        Narrated(
            "[hands] api finished a turn.",
            "api finished a turn, and I could not tell it.",
            SessionId("api"),
            (utterance,),
        )
    )
    await rig.until(lambda: rig.brain.asked == ["[hands] api finished a turn."])
    exchange, _ = rig.request()
    rig.stream(exchange, "api opened pull request 68.")
    rig.brain.end()
    await rig.until(lambda: rig.out.uttering[-1:] == ["Uttered"])
    [turn] = turns(rig.recorded)
    assert (turn.trace_id, turn.parent_id) == (utterance.begun.span.trace_id, utterance.begun.span.span_id)
    assert rig.out.uttering == ["Uttering", "api opened pull request 68.", "Uttered"]


async def test_a_barge_in_the_telling_goes_on_through_leads_the_rest_of_it_on_again(rig: Rig) -> None:
    """None of the turn's requests had left, so the barge-in stops nothing: what the turn says is still the telling's."""
    await rig.worker.queue_frame(
        Narrated(
            "[hands] api finished a turn.",
            "api finished a turn, and I could not tell it.",
            SessionId("api"),
            (unasked(),),
        )
    )
    await rig.until(lambda: rig.brain.asked == ["[hands] api finished a turn."])
    await rig.interrupt()
    await rig.stop()
    exchange, _ = rig.request()
    rig.stream(exchange, "api opened pull request 68.")
    rig.brain.end()
    await rig.until(lambda: rig.out.uttering[-1:] == ["Uttered"])
    assert rig.out.uttering == ["Uttering", "Resumed", "api opened pull request 68.", "Uttered"]


async def test_a_barge_in_that_stops_the_telling_leads_nothing_more_on(rig: Rig) -> None:
    await rig.worker.queue_frame(
        Narrated(
            "[hands] api finished a turn.",
            "api finished a turn, and I could not tell it.",
            SessionId("api"),
            (unasked(),),
        )
    )
    await rig.until(lambda: rig.brain.asked == ["[hands] api finished a turn."])
    exchange, _ = rig.request()
    rig.stream(exchange, "api opened ")
    await rig.until(lambda: "api opened " in rig.out.uttering)
    await rig.interrupt()
    rig.stream(exchange, "pull request 68.")
    rig.brain.end()
    await rig.until(lambda: rig.out.uttering[-1:] == ["Uttered"])
    assert rig.out.uttering == ["Uttering", "api opened ", "Uttered"]


async def test_a_telling_the_brain_fails_fails_its_utterance_with_why(rig: Rig) -> None:
    utterance = unasked()
    await rig.worker.queue_frame(
        Narrated(
            "[hands] api finished a turn.",
            "api finished a turn, and I could not tell it.",
            SessionId("api"),
            (utterance,),
        )
    )
    await rig.until(lambda: len(rig.brain.asked) == 1)
    rig.brain.end(BrainAnswered("p1", StopFailed("unknown", "API Error: 500 overloaded")))
    await rig.until(lambda: rig.out.uttering[-1:] == ["Uttered"])
    [turn] = turns(rig.recorded)
    assert turn.error is not None
    assert utterance.failure == turn.error


async def test_a_line_said_as_written_in_hands_lane_is_sent_between_its_markers(rig: Rig) -> None:
    await rig.worker.queue_frame(Aloud(line_frame(hands_says("The session api is gone.")), (unasked(),)))
    await rig.until(lambda: rig.out.uttering[-1:] == ["Uttered"])
    assert rig.out.uttering == ["Uttering", "The session api is gone.", "Uttered"]
    assert rig.out.shape() == ["LineFrame"]


async def test_a_narration_moves_the_focus_as_the_brain_takes_it_ahead_of_what_the_user_says_meanwhile(
    rig: Rig,
) -> None:
    """The user's next words are taken as said to the session told of: so the focus moves before the brain is asked to
    tell it, and words the user speaks while it is said are asked after it."""
    await rig.worker.queue_frame(
        Narrated("[hands] api finished a turn.", "api finished a turn, and I could not tell it.", SessionId("api"), ())
    )
    await rig.until(lambda: rig.brain.asked == ["[hands] api finished a turn."])
    exchange, _ = rig.request()
    rig.stream(exchange, "api opened pull request 68.")
    await rig.worker.queue_frame(UserWords("push it"))
    await rig.until(lambda: "api opened pull request 68." in rig.out.said())
    assert rig.stage.desk_busy()  # The desk's question is still in the queue behind the announcement.
    rig.brain.end()
    await rig.until(lambda: rig.brain.asked[1:] == [heard("push it")])
    assert rig.refocused == [(SessionId("api"), 0)]


async def test_the_users_turn_goes_ahead_of_a_narration_waiting_for_the_brain(rig: Rig) -> None:
    await rig.say("what is running?")
    await rig.worker.queue_frame(
        Narrated("[hands] api finished a turn.", "api finished a turn, and I could not tell it.", SessionId("api"), ())
    )
    await rig.worker.queue_frame(UserWords("and the backlog?"))
    # Frames pass the stage in order, so once this is out, both before it are waiting in the stage.
    await rig.worker.queue_frame(TTSSpeakFrame("marker"))
    await rig.until(lambda: "marker" in rig.out.said())
    rig.brain.end()
    await rig.until(lambda: len(rig.brain.asked) == 2)
    # Words the user spoke before the telling was taken are not taken as said to the session it tells of.
    assert rig.refocused == []
    rig.brain.end()
    await rig.until(lambda: len(rig.brain.asked) == 3)
    assert rig.brain.asked == [heard("what is running?"), heard("and the backlog?"), "[hands] api finished a turn."]
    assert rig.refocused == [(SessionId("api"), 2)]


async def test_a_narration_records_how_long_it_waited_behind_the_users_turn(rig: Rig) -> None:
    await rig.say("what is running?")
    await rig.worker.queue_frame(
        Narrated("[hands] api finished a turn.", "api finished a turn, and I could not tell it.", SessionId("api"), ())
    )
    await rig.worker.queue_frame(TTSSpeakFrame("marker"))
    await rig.until(lambda: "marker" in rig.out.said())
    rig.at(2.5)
    rig.brain.end()
    await rig.until(lambda: len(rig.brain.asked) == 2)
    exchange, _ = rig.request()
    rig.stream(exchange, "api finished.")
    rig.brain.end()
    await rig.until(lambda: any(turn.facts["asker"] == HandsAsked() for turn in turns(rig.recorded)))
    assert ((exchange,), "api finished.", (), False, HandsAsked(), 2500.0, None) in spoke(rig.recorded)


async def test_what_hands_says_as_written_is_heard_after_the_narration_ahead_of_it(rig: Rig) -> None:
    """A session's end is said after its last turn, though that turn waits for the brain and the end needs no model."""
    await rig.say("what is running?")
    await rig.worker.queue_frame(
        Narrated("[hands] api finished a turn.", "api finished a turn, and I could not tell it.", SessionId("api"), ())
    )
    await rig.worker.queue_frame(Aloud(line_frame(hands_says("The session api is gone.")), ()))
    await rig.worker.queue_frame(TTSSpeakFrame("marker"))
    await rig.until(lambda: "marker" in rig.out.said())
    rig.brain.end()
    await rig.until(lambda: len(rig.brain.asked) == 2)
    exchange, _ = rig.request()
    rig.stream(exchange, "api opened pull request 68.")
    await rig.until(lambda: "api opened pull request 68." in rig.out.said())
    assert "The session api is gone." not in rig.out.said()
    rig.brain.end()
    await rig.until(lambda: "The session api is gone." in rig.out.said())
    assert rig.out.said() == ["marker", "api opened pull request 68.", "The session api is gone."]


async def test_a_narration_the_brain_fails_is_said_as_written_with_its_question(rig: Rig) -> None:
    fallback = "api finished a turn, and I could not tell it. Want me to push it?"
    await rig.worker.queue_frame(Narrated("[hands] api finished a turn.", fallback, SessionId("api"), ()))
    await rig.until(lambda: len(rig.brain.asked) == 1)
    rig.brain.end(BrainAnswered("p1", StopFailed("unknown", "API Error: 500 overloaded")))
    await rig.until(lambda: len(rig.errors) == 1)
    assert rig.out.said() == [fallback]


async def test_a_turns_event_says_what_was_typed_into_the_brain(rig: Rig) -> None:
    await rig.say("what is api doing?")
    rig.brain.end()
    await rig.turned()
    [turn] = turns(rig.recorded)
    assert turn.facts["asked"] == rig.brain.asked[0]


async def test_a_users_turn_the_brain_fails_has_nothing_said_for_it(rig: Rig) -> None:
    await rig.say("hello")
    rig.brain.end(BrainAnswered("p1", StopFailed("unknown", "API Error: 500 overloaded")))
    await rig.until(lambda: len(rig.errors) == 1)
    assert not rig.stage.desk_busy()
    assert rig.out.said() == []


async def test_a_turn_goes_to_the_brain_and_its_words_come_off_the_wire(rig: Rig) -> None:
    await rig.say("what is running?")
    assert rig.brain.asked == [heard("what is running?")]
    exchange, route = rig.request()
    assert rig.stage.desk_busy()
    turn = rig.stage.desk_turn_id()
    assert route == Send((Tail(TAIL),), refusal="final", span=APART)
    rig.stream(exchange, "Two sessions ", "are running.")
    await rig.until(lambda: len(rig.out.said()) == 2)
    rig.brain.end()
    await rig.until(lambda: "LLMFullResponseEndFrame" in rig.out.shape())
    assert turn is not None
    assert [turn] == [f.turn_id for f in rig.out.frames if isinstance(f, ReplyStarted)]
    assert rig.out.shape() == ["LLMFullResponseStartFrame", "ReplyText", "ReplyText", "LLMFullResponseEndFrame"]
    assert rig.out.said() == ["Two sessions ", "are running."]
    # The audit log ties what was spoken to the exchange on the wire it came from.
    assert ((exchange,), "Two sessions are running.", (), False, ASKED, 0.0, None) in spoke(rig.recorded)


async def test_two_calls_waiting_for_one_brain_get_their_own_prompts_and_replies(rig: Rig) -> None:
    first = ClientCall("desk browser", "call A")
    second = ClientCall("phone", "call B")
    await rig.say("hold the brain")
    await rig.worker.queue_frame(UserWords("read the pending question", first, Clip(1, "typed", first)))
    await rig.worker.queue_frame(UserWords("what is its latest update?", second, Clip(2, "typed", second)))
    await rig.drain()
    rig.brain.end()
    for number, (words, destination) in enumerate(
        [("read the pending question", first), ("what is its latest update?", second)], start=2
    ):
        await rig.until(lambda number=number: len(rig.brain.asked) == number)
        assert words in rig.brain.asked[-1]
        assert not rig.stage.desk_busy()
        assert rig.stage.desk_turn_id() is None
        assert "read the pending question\n\nwhat is its latest update?" not in rig.brain.asked[-1]
        exchange, _ = rig.request()
        answer = f"reply for {destination.device}"
        rig.stream(exchange, answer)
        await rig.until(lambda answer=answer: answer in rig.out.said())
        starts = [frame for frame in rig.out.frames if isinstance(frame, ReplyStarted)]
        assert (starts[-1].reply_to, starts[-1].clip) == (destination, Clip(number - 1, "typed", destination))
        assert [frame.clip for frame in rig.out.frames if isinstance(frame, ReplyText) and frame.text == answer] == [
            starts[-1].clip
        ]
        rig.brain.end()
    await rig.turned(3)


async def test_only_the_initiating_client_supplies_a_queued_turns_session_context(rig: Rig) -> None:
    call = ClientCall("tablet", "A")
    desk = SessionInFront("iTerm2", SessionId("desk-session"), "desk project")
    opened = ClientSessionOpened("west", SessionId("remote"), "web project", rig.clock.wall().isoformat())
    rig.fronts.append(desk)
    await rig.say("hold the desk")
    rig.client_fronts[call] = opened
    await rig.worker.queue_frame(UserWords("what was I reviewing?", call))
    await rig.worker.queue_frame(UserWords("shared message", "conversation"))
    await rig.drain()
    rig.client_fronts.clear()
    rig.brain.end()
    await rig.until(lambda: len(rig.brain.asked) == 2)
    assert rig.brain.asked[-1] == heard(f"what was I reviewing?\n\n{told(opened)}")
    exchange, _ = rig.request()
    rig.stream(exchange, "The web project.")
    rig.brain.end()
    await rig.until(lambda: len(rig.brain.asked) == 3)
    assert rig.brain.asked[-1] == heard("shared message")
    assert any(row[4] == UserAsked("screen", "push-to-talk", opened, 0.0, call) for row in spoke(rig.recorded))


async def test_a_users_turn_carries_what_was_in_front_as_it_was_submitted_and_its_event_says_what_was_read(
    rig: Rig,
) -> None:
    front = SessionInFront("iTerm2", SessionId("s1"), "hands, docs")
    rig.fronts.append(front)
    await rig.say("what am I looking at?")
    assert rig.brain.asked == [heard(f"what am I looking at?\n\n{told(front)}")]
    exchange, _ = rig.request()
    rig.stream(exchange, "The docs session.")
    rig.brain.end()
    await rig.turned()
    assert (
        (exchange,),
        "The docs session.",
        (),
        False,
        UserAsked("screen", "push-to-talk", front, 0.0),
        0.0,
        None,
    ) in spoke(rig.recorded)
    # Read again for the next turn, not kept: the screen has changed since.
    rig.fronts.append(NoSessionInFront("Safari"))
    await rig.say("and now?")
    assert rig.brain.asked[-1] == heard(f"and now?\n\n{told(NoSessionInFront('Safari'))}")


async def test_words_that_wait_behind_a_turn_carry_what_was_in_front_as_they_arrived_and_the_wait_leaves_out_the_read(
    rig: Rig,
) -> None:
    await rig.say("what is running?")
    spoken_at = SessionInFront("iTerm2", SessionId("s1"), "hands, docs")
    rig.fronts.append(spoken_at)
    await rig.worker.queue_frame(UserWords("what's this one doing?"))
    await rig.worker.queue_frame(TTSSpeakFrame("marker"))
    await rig.until(lambda: "marker" in rig.out.said())
    # The user looked elsewhere while the first turn was still being answered.
    rig.fronts.append(NoSessionInFront("Safari"))
    rig.at(2.5)
    rig.brain.end()
    await rig.until(lambda: len(rig.brain.asked) == 2)
    assert rig.brain.asked[-1] == heard(f"what's this one doing?\n\n{told(spoken_at)}")
    exchange, _ = rig.request()
    rig.stream(exchange, "Writing docs.")
    rig.brain.end()
    await rig.turned(2)
    assert (
        (exchange,),
        "Writing docs.",
        (),
        False,
        UserAsked("screen", "push-to-talk", spoken_at, 0.0),
        2500.0,
        None,
    ) in spoke(rig.recorded)


async def test_a_users_turn_carries_whether_they_could_see_a_screen_as_their_words_arrived(rig: Rig) -> None:
    await rig.say("what is running?")
    await rig.worker.queue_frame(UserWords("go audio only"))
    await rig.worker.queue_frame(TTSSpeakFrame("marker"))
    await rig.until(lambda: "marker" in rig.out.said())
    # Switched while the words waited behind the first turn: they carry what held as they arrived.
    rig.modalities.append("audio-only")
    rig.brain.end()
    await rig.until(lambda: len(rig.brain.asked) == 2)
    assert rig.brain.asked[-1] == heard("go audio only")
    rig.brain.end()
    await rig.say("what now?")
    assert rig.brain.asked[-1] == f"what now?\n\n{place.told('audio-only')}"
    exchange, _ = rig.request()
    rig.stream(exchange, "Nothing.")
    rig.brain.end()
    await rig.turned(3)
    assert (
        (exchange,),
        "Nothing.",
        (),
        False,
        UserAsked("audio-only", "push-to-talk", UNREAD, 0.0),
        0.0,
        None,
    ) in spoke(rig.recorded)


async def test_a_users_turn_carries_the_trigger_that_opened_it_though_another_opens_before_its_words_arrive(
    rig: Rig,
) -> None:
    await rig.release()
    # The phone's button pressed while the desk's words are still transcribed.
    rig.triggers.append("phone push-to-talk")
    await rig.say("what is running?")
    exchange, _ = rig.request()
    rig.stream(exchange, "Nothing.")
    rig.brain.end()
    await rig.turned()
    assert spoke(rig.recorded)[0][4] == UserAsked("screen", "push-to-talk", UNREAD, 0.0)


async def test_a_turn_hands_narrates_is_not_read_against_the_screen(rig: Rig) -> None:
    rig.fronts.append(SessionInFront("iTerm2", SessionId("s1"), "hands, docs"))
    await rig.worker.queue_frame(
        Narrated("[hands] api finished a turn.", "api finished a turn, and I could not tell it.", SessionId("api"), ())
    )
    await rig.until(lambda: len(rig.brain.asked) == 1)
    assert rig.brain.asked == ["[hands] api finished a turn."]


async def test_a_turn_is_one_event_saying_how_long_the_user_waited_and_where_the_time_went(rig: Rig) -> None:
    # Let go of the key, transcribed 0.4 s on, and written to the brain at once.
    rig.at(1000.0)
    await rig.release()
    rig.at(1000.4)
    await rig.say("what is api doing?")
    # The model asked, its answer's head heard, and a call made whole and run.
    rig.at(1000.5)
    first, _ = rig.request()
    rig.at(1001.0)
    rig.stage.hear(Answering(first, 200, None))
    rig.at(1001.2)
    rig.calls(first, ("t1", "mcp__hands__read_session"))
    # The span hands' MCP server runs the call inside, while it runs.
    running = rig.call_spans.span("t1")
    # The call's result going back is the end of its run, and the second round trip's start.
    rig.at(1001.5)
    second, _ = rig.request(answering("mcp__hands__read_session", {"steps": []}))
    rig.at(1001.9)
    rig.stage.hear(Answering(second, 200, None))
    rig.at(1002.0)
    rig.stream(second, "api is running its tests.")
    rig.at(1002.3)
    rig.brain.end()
    await rig.turned()
    [turn] = turns(rig.recorded)
    events = [entry for entry in rig.recorded if isinstance(entry, WideEvent)]
    assert (turn.outcome, turn.counts) == (
        "ok",
        {"round_trips": 2, "tools": 1, "refused": 0, "barge_ins": 0, "silence_refused": 0},
    )
    # Two seconds from letting go to the first word: 0.4 transcribing, none waiting behind another turn, and the rest
    # the model's and its tool's, as the parts show.
    assert {fact: turn.facts[fact] for fact in ("asker", "waited_ms", "transcribed_ms", "queued_ms")} == {
        "asker": ASKED,
        "waited_ms": 2000.0,
        "transcribed_ms": 400.0,
        "queued_ms": 0.0,
    }
    # Not spoken over: nothing went unheard.
    assert turn.facts["interrupted"] is False
    [call] = [event for event in events if event is not turn]
    assert (call.event, call.duration_ms, call.outcome, call.facts) == (
        "tool.call",
        300.0,
        "ok",
        {"call": "t1", "tool": "mcp__hands__read_session"},
    )
    # The call's run is the child of the very span the call is emitted as, and the turn's end forgets it.
    assert running is not None
    assert (call.trace_id, call.span_id, call.parent_id) == (
        running.trace_id,
        running.span_id,
        running.parent_id,
    )
    assert rig.call_spans.span("t1") is None
    # Each round trip is the proxy's record of its request, which carries a span of its own inside the turn's.
    assert [(span.trace_id, span.parent_id) for span in rig.spans] == [(turn.trace_id, turn.span_id)] * 2
    assert len({span.span_id for span in rig.spans}) == 2
    # One trace: each part is the turn's child.
    assert {(event.trace_id, event.parent_id) for event in events if event is not turn} == {
        (turn.trace_id, turn.span_id)
    }


async def test_a_turn_spoken_over_before_its_answer_and_its_call_came_back_counts_them_cancelled(rig: Rig) -> None:
    # Spoken over while its words still play.
    rig.out.holding = True
    await rig.say("what is api doing?")
    exchange, _ = rig.request()
    rig.stream(exchange, "Let me look.")
    rig.calls(exchange, ("t1", "mcp__hands__read_session"))
    await rig.interrupt()
    # The model asked again, and the user spoke over the turn before its answer came.
    rig.brain.end()
    await rig.turned()
    [turn] = turns(rig.recorded)
    [call] = [entry for entry in rig.recorded if isinstance(entry, WideEvent) and entry.event == "tool.call"]
    assert call.outcome == "cancelled"
    assert turn.facts["interrupted"] is True
    # A turn nobody asked aloud has no transcription to time.
    assert turn.facts["transcribed_ms"] is None


async def test_a_turn_stopped_mid_way_still_says_what_it_did(rig: Rig) -> None:
    await rig.say("what is api doing?")
    exchange, _ = rig.request()
    rig.calls(exchange, ("t1", "mcp__hands__read_session"))
    # hands stopping while the brain is still answering.
    rig.asking.cancel()
    await rig.turned()
    [turn] = turns(rig.recorded)
    assert (turn.outcome, turn.counts, turn.facts["exchanges"]) == (
        "cancelled",
        {"round_trips": 1, "tools": 1, "refused": 0, "barge_ins": 0, "silence_refused": 0},
        (exchange,),
    )
    [call] = [entry for entry in rig.recorded if isinstance(entry, WideEvent) and entry.event == "tool.call"]
    assert (call.outcome, call.parent_id) == ("cancelled", turn.span_id)


async def test_words_that_waited_behind_a_turn_together_are_timed_from_the_last_of_them(rig: Rig) -> None:
    await rig.say("what is api doing?")
    # Two clips said while the brain answers, each let go of and transcribed in its turn.
    for released, arrived, words in ((1000.0, 1000.4, "and auth?"), (1002.0, 1002.4, "and web?")):
        rig.at(released)
        await rig.release()
        rig.at(arrived)
        await rig.worker.queue_frame(UserWords(words))
        # Frames pass the stage in order, so once this is out, the words before it are waiting in the stage.
        await rig.worker.queue_frame(TTSSpeakFrame(words))
        await rig.until(lambda words=words: words in rig.out.said())
    rig.at(1003.0)
    rig.brain.end()
    await rig.until(lambda: len(rig.brain.asked) == 2)
    exchange, _ = rig.request()
    rig.at(1004.0)
    rig.stream(exchange, "Both are idle.")
    rig.brain.end()
    await rig.turned(2)
    assert rig.brain.asked[1] == heard("and auth?\n\nand web?")
    # Two seconds from the last let-go: 0.4 transcribing it, 0.6 behind the turn before, and 1.0 to the first word.
    timed = {fact: turns(rig.recorded)[1].facts[fact] for fact in ("waited_ms", "transcribed_ms", "queued_ms")}
    assert timed == {"waited_ms": 2000.0, "transcribed_ms": 400.0, "queued_ms": 600.0}


async def test_a_clip_thrown_away_is_no_release_to_time_a_wait_from(rig: Rig) -> None:
    rig.at(1000.0)
    await rig.release()
    rig.at(1003.0)
    await rig.release(ClipDiscarded(clip=Clip(2, "push-to-talk")))
    rig.at(1003.5)
    await rig.say("hello")
    exchange, _ = rig.request()
    rig.at(1004.0)
    rig.stream(exchange, "Hi.")
    rig.brain.end()
    await rig.turned()
    [turn] = turns(rig.recorded)
    assert (turn.facts["waited_ms"], turn.facts["transcribed_ms"]) == (4000.0, 3500.0)


async def test_a_turn_the_brain_failed_is_a_failed_event_saying_why(rig: Rig) -> None:
    await rig.say("hello")
    rig.brain.end(BrainAnswered("p1", StopFailed("server_error", "API Error: 529 Overloaded")))
    await rig.turned()
    [turn] = turns(rig.recorded)
    assert (turn.outcome, turn.error) == (
        "failed",
        "the brain's turn ended in error: server_error",
    )
    # Nothing was said, so there is no wait to a first word: absent, not zero.
    assert (turn.facts["waited_ms"], turn.counts) == (
        None,
        {"round_trips": 0, "tools": 0, "refused": 0, "barge_ins": 0, "silence_refused": 0},
    )


async def test_each_request_of_a_turn_carries_how_the_sessions_stand_as_it_leaves(rig: Rig) -> None:
    await rig.say("start the tests in auth")
    exchange, first = rig.request()
    rig.calls(exchange, ("t1", "mcp__hands__stage_draft"))
    rig.standing.append("[hands] The Claude Code sessions running now: auth, working.")
    _, second = rig.request(answering("mcp__hands__stage_draft", {"readback": "staged"}))
    # Composed as each request leaves, never kept from the one before.
    assert (first, second) == (
        Send((Tail(TAIL),), refusal="final", span=APART),
        Send((Tail("[hands] The Claude Code sessions running now: auth, working."),), refusal="final", span=APART),
    )
    rig.brain.end()


async def test_only_the_brains_own_main_turns_are_spoken(rig: Rig) -> None:
    await rig.say("hello")
    others = [rig.request(kind=Fork()), rig.request(kind=Unknown("a messages request with no tools"))]
    # Every request of the brain's is final, said or not (hands-wire-zi2).
    assert [route for _, route in others] == [Send(refusal="final", span=APART), Send(refusal="final", span=APART)]
    # The brain's are its turn's, in one trace under one parent.
    fork, unknown = rig.spans
    assert (fork.trace_id, fork.parent_id) == (unknown.trace_id, unknown.parent_id)
    assert fork.parent_id is not None
    for exchange, _ in others:
        rig.stream(exchange, "not for the user")
    exchange, _ = rig.request()
    rig.stream(exchange, "Hello.")
    await rig.until(lambda: rig.out.said() == ["Hello."])
    rig.brain.end()
    await rig.until(lambda: "LLMFullResponseEndFrame" in rig.out.shape())
    assert rig.out.said() == ["Hello."]


async def test_a_main_turn_no_turn_asked_of_is_final_so_a_spent_limit_is_never_continued(rig: Rig) -> None:
    # Asked again at the reset, it would run the brain's tools with nobody there (hands-wire-zi2).
    _, route = rig.request()
    assert route == Send(refusal="final", span=APART)
    # Made for no turn: the root of a trace of its own.
    assert rig.spans[0].parent_id is None


async def test_each_turn_the_brain_is_asked_that_turn_s_words_and_nothing_said_before_them(rig: Rig) -> None:
    await rig.say("anything new?")
    rig.brain.end()
    await rig.until(lambda: "LLMFullResponseEndFrame" in rig.out.shape())
    await rig.say("is api done?")
    assert rig.brain.asked == [heard("anything new?"), heard("is api done?")]


async def test_a_turn_is_written_only_once_the_one_before_it_has_ended(rig: Rig) -> None:
    await rig.say("first")
    await rig.barge_in("second")
    # The stage has taken the second turn and is waiting on the first, which the brain has not ended.
    await rig.drain()
    assert rig.brain.asked == [heard("first")]
    rig.brain.end()
    await rig.until(lambda: len(rig.brain.asked) == 2)
    assert rig.brain.asked[1] == heard("second")


async def test_stay_silent_holds_the_next_request_so_nothing_follows_it(rig: Rig) -> None:
    await rig.say("(to a colleague) back in five")
    exchange, _ = rig.request()
    rig.calls(exchange, ("t1", "mcp__hands__stay_silent"))
    _, route = rig.request(answering("mcp__hands__stay_silent", {"silent": True}))
    assert route == Synthesize(SILENT, APART)
    # Held, it is still the turn's round trip, in the turn's trace beside the one before it.
    sent, held = rig.spans
    assert (held.trace_id, held.parent_id) == (sent.trace_id, sent.parent_id)
    assert held.span_id != sent.span_id
    rig.brain.end()
    await rig.until(lambda: "LLMFullResponseEndFrame" in rig.out.shape())
    assert rig.out.said() == []
    # The model chose to say nothing: not a failure, so nothing is reported either.
    await rig.drain()
    assert rig.errors == []
    # The held reply closed the call in the brain's history, so the silence does not carry into the next turn.
    await rig.say("are you there?")
    closed = answering("mcp__hands__stay_silent", {"silent": True})
    closed["messages"] = [
        *closed["messages"],
        {"role": "assistant", "content": [{"type": "text", "text": SILENT}]},
        {"role": "user", "content": "are you there?"},
    ]
    exchange, route = rig.request(closed)
    assert route == Send((Tail(TAIL),), refusal="final", span=APART)
    rig.stream(exchange, "I am.")
    await rig.until(lambda: rig.out.said() == ["I am."])
    rig.brain.end()


async def acted_then_silent(rig: Rig, act: tuple[str, object], *closing: str) -> tuple[str, Route]:
    """The user's turn: one call that acts, answered, then a reply of `closing` words calling stay_silent; the request
    answering that stay_silent, and where it goes."""
    await rig.say("file a ticket for the flaky mic test")
    exchange, _ = rig.request()
    name, result = act
    rig.calls(exchange, ("t1", name))
    exchange, _ = rig.request(answering(name, result))
    rig.stream(exchange, *closing)
    rig.calls(exchange, ("t2", "mcp__hands__stay_silent"))
    return rig.request(answering("mcp__hands__stay_silent", {"silent": True}, "t2"))


async def test_a_stay_silent_closing_a_turn_that_acted_is_refused_and_the_brain_says_what_it_did(rig: Rig) -> None:
    exchange, route = await acted_then_silent(rig, ("Bash", "filed"))
    # Sent on, told it acted and was heard saying nothing since: not held.
    assert route == Send((Tail(OWED), Tail(TAIL)), refusal="final", span=APART)
    rig.stream(exchange, "Filed it.")
    rig.brain.end()
    await rig.until(lambda: rig.out.said() == ["Filed it."])
    await rig.turned()
    [turn] = turns(rig.recorded)
    assert (turn.facts["failed"], turn.counts["silence_refused"]) == (None, 1)
    assert rig.errors == []


async def test_a_stay_silent_after_a_readback_handed_to_the_brain_is_refused(rig: Rig) -> None:
    """Closing on stay_silent drops a result that the brain was meant to say."""
    _, route = await acted_then_silent(rig, ("mcp__hands__stage_draft", {"readback": "Sent the draft to api."}))
    assert route == Send((Tail(OWED), Tail(TAIL)), refusal="final", span=APART)


async def test_the_request_asked_again_after_the_refusal_broke_is_told_to_say_what_it_did_too(rig: Rig) -> None:
    """Claude Code asks again whole for a reply that broke before any block of it finished: the same request, so the
    same note, or the one refusal is spent on a reply that never came."""
    await acted_then_silent(rig, ("Bash", "filed"))
    _, route = rig.request({"stream": False, **answering("mcp__hands__stay_silent", {"silent": True}, "t2")})
    assert route == Send((Tail(OWED), Tail(TAIL)), refusal="final", span=APART)


async def test_a_stay_silent_after_an_act_beside_a_readback_hands_says_is_held(rig: Rig) -> None:
    """A reply that read a session and amended a draft goes on, since the read is the model's to answer; the readback
    hands says at the turn's end is heard after the read, so the stay_silent that follows is held."""
    await rig.say("check api and fix the draft")
    exchange, _ = rig.request()
    rig.calls(exchange, ("t1", "mcp__hands__read_session"), ("t2", "mcp__hands__amend_draft"))
    both = {
        "role": "user",
        "content": [
            {
                "type": "tool_result",
                "tool_use_id": "t1",
                "content": [{"type": "text", "text": json.dumps({"steps": []})}],
            },
            {
                "type": "tool_result",
                "tool_use_id": "t2",
                "content": [
                    {
                        "type": "text",
                        "text": json.dumps(read_back("Amended it.", "the amended draft for api read back")),
                    }
                ],
            },
        ],
    }
    exchange, route = rig.request({"messages": [{"role": "user", "content": "hi"}, both]})
    assert isinstance(route, Send)
    rig.calls(exchange, ("t3", "mcp__hands__stay_silent"))
    _, route = rig.request(answering("mcp__hands__stay_silent", {"silent": True}, "t3"))
    assert route == Synthesize(SILENT, APART)
    rig.brain.end()
    await rig.until(lambda: rig.out.said() == ["Amended it."])
    await rig.turned()
    [turn] = turns(rig.recorded)
    assert (turn.facts["failed"], turn.counts["silence_refused"]) == (None, 0)


async def test_a_stay_silent_beside_whitespace_closes_on_nothing_and_is_refused(rig: Rig) -> None:
    _, route = await acted_then_silent(rig, ("Bash", "filed"), "\n\n")
    assert route == Send((Tail(OWED), Tail(TAIL)), refusal="final", span=APART)


async def test_a_second_stay_silent_after_the_refusal_is_held_and_the_turn_is_said_as_acted_untold(rig: Rig) -> None:
    exchange, _ = await acted_then_silent(rig, ("Bash", "filed"))
    rig.calls(exchange, ("t3", "mcp__hands__stay_silent"))
    _, route = rig.request(answering("mcp__hands__stay_silent", {"silent": True}, "t3"))
    # Once refused is enough: the model's obedience is not what ends the turn.
    assert route == Synthesize(SILENT, APART)
    rig.brain.end()
    await rig.until(lambda: len(rig.errors) == 1)
    assert isinstance(error := rig.errors[0].exception, ModelFault)
    assert error.fact == ModelActedUntold()
    [turn] = turns(rig.recorded)
    assert (turn.facts["failed"], turn.counts["silence_refused"]) == (ModelActedUntold(), 1)
    await rig.say("what happened?")
    assert rig.brain.asked[-1] == f"{heard('what happened?')}\n\n{ACTED_UNTOLD}"


async def test_a_stay_silent_closing_a_turn_that_acted_is_held_where_something_is_heard_after_the_act(rig: Rig) -> None:
    """Words in the closing reply are heard after every act before it."""
    _, route = await acted_then_silent(rig, ("Bash", "filed"), "Filed it.")
    assert route == Synthesize(SILENT, APART)
    rig.brain.end()
    await rig.turned()
    [turn] = turns(rig.recorded)
    assert (turn.facts["failed"], turn.counts["silence_refused"]) == (None, 0)


async def test_a_turn_that_acted_and_closes_on_a_reply_hands_says_is_held(rig: Rig) -> None:
    """A Bash that found what a draft needs, then the draft, read back by hands: the readback is heard after the act."""
    await rig.say("tell api to fix the parser")
    exchange, _ = rig.request()
    rig.calls(exchange, ("t1", "Bash"))
    exchange, _ = rig.request(answering("Bash", "parser.py"))
    rig.calls(exchange, ("t2", "mcp__hands__amend_draft"))
    _, route = rig.request(answering("mcp__hands__amend_draft", amended("api", "fix the parser"), "t2"))
    assert route == Synthesize(SILENT, APART)
    rig.brain.end()
    await rig.until(lambda: "amended for api: fix the parser" in rig.out.said())
    [turn] = turns(rig.recorded)
    assert (turn.facts["failed"], turn.counts["silence_refused"]) == (None, 0)


async def test_a_turn_hands_asked_may_close_on_stay_silent_after_it_read(rig: Rig) -> None:
    """What hands hands the brain to tell says whether to speak of it: the user did not ask, so nothing is owed them."""
    await rig.worker.queue_frame(
        Narrated("[hands] api finished a turn.", "api finished a turn, and I could not tell it.", SessionId("api"), ())
    )
    await rig.until(lambda: len(rig.brain.asked) == 1)
    exchange, _ = rig.request()
    rig.calls(exchange, ("t1", "mcp__hands__read_session"))
    exchange, _ = rig.request(answering("mcp__hands__read_session", {"steps": []}))
    rig.calls(exchange, ("t2", "mcp__hands__stay_silent"))
    _, route = rig.request(answering("mcp__hands__stay_silent", {"silent": True}, "t2"))
    assert route == Synthesize(SILENT, APART)
    rig.brain.end()
    await rig.turned()
    await rig.drain()
    assert rig.errors == []


async def test_a_turn_the_user_spoke_over_may_close_on_stay_silent_after_it_acted(rig: Rig) -> None:
    """Nothing of a turn spoken over is said from then on, and the user's words are already the next turn: a word owed
    them would be heard by nobody, and keep their words waiting."""
    await rig.say("file a ticket for the flaky mic test")
    exchange, _ = rig.request()
    rig.stream(exchange, "Filing it now. ")
    await rig.until(lambda: rig.out.said() == ["Filing it now. "])
    rig.out.playing = Bookmark((Own("Filing it now."),), 0)
    await rig.interrupt()
    await rig.worker.queue_frame(UserWords("actually wait"))
    rig.calls(exchange, ("t1", "Bash"))
    exchange, _ = rig.request(answering("Bash", "filed"))
    rig.calls(exchange, ("t2", "mcp__hands__stay_silent"))
    _, route = rig.request(answering("mcp__hands__stay_silent", {"silent": True}, "t2"))
    assert route == Synthesize(SILENT, APART)
    rig.brain.end()
    await rig.until(lambda: len(rig.brain.asked) == 2)
    [turn, *_] = turns(rig.recorded)
    assert (turn.facts["failed"], turn.counts["silence_refused"]) == (None, 0)


@pytest.mark.parametrize("brain_finished", [False, True])
async def test_a_private_interruption_waits_for_the_caller_who_heard_that_reply(rig: Rig, brain_finished: bool) -> None:
    phone = ClientCall("phone", "first")
    rig.floor.go("phone", phone)
    await rig.worker.queue_frame(UserWords("read the question", phone))
    await rig.until(lambda: len(rig.brain.asked) == 1)
    exchange, _ = rig.request()
    rig.stream(exchange, "Private phone question.")
    await rig.until(lambda: rig.out.said() == ["Private phone question."])
    if brain_finished:
        rig.brain.end()
        await rig.turned()
    rig.out.playing = Bookmark((Own("Private phone question."),), 0)
    await rig.interrupt()
    await rig.stop()
    await rig.worker.queue_frame(UserWords("what is running at the desk?"))
    if not brain_finished:
        rig.brain.end()
    await rig.until(lambda: len(rig.brain.asked) == 2)
    assert "Private phone question." not in rig.brain.asked[-1]
    exchange, _ = rig.request()
    rig.stream(exchange, "The desk is idle.")
    await rig.until(lambda: "The desk is idle." in rig.out.said())
    rig.brain.end()
    await rig.turned(2)
    await rig.worker.queue_frame(UserWords("where were we?", phone))
    await rig.until(lambda: len(rig.brain.asked) == 3)
    assert "Private phone question." in rig.brain.asked[-1]


async def test_a_barge_in_mid_reply_stops_it_being_said_and_the_brains_turn_runs_on_to_its_end(rig: Rig) -> None:
    await rig.say("tell me everything")
    exchange, _ = rig.request()
    rig.stream(exchange, "First, it rained. Then it snowed. ")
    await rig.until(lambda: rig.out.said() == ["First, it rained. Then it snowed. "])
    # The speaker was part way through the second sentence.
    rig.out.playing = Bookmark((Own("First, it rained."), Own("Then it snowed.")), 1)
    await rig.interrupt()
    # What the user said over it waits for the turn's end.
    await rig.worker.queue_frame(UserWords("and the logs?"))
    rig.stream(exchange, "Then it cleared.")
    rig.calls(exchange, ("t1", "mcp__hands__stage_draft"))
    # The call runs, and its result goes on to the model: nothing is held or answered by hands, and no key is pressed.
    after, route = rig.request(answering("mcp__hands__stage_draft", {"readback": "staged for api: add tests"}))
    assert route == Send((Tail(TAIL),), refusal="final", span=APART)
    rig.stream(after, " Staged.")
    rig.brain.end()
    # Then it is the next turn: the user's words, told what they did not hear of the turn they spoke over.
    await rig.until(lambda: len(rig.brain.asked) == 2)
    over = '[hands] The user spoke over you, and nothing more was said aloud. They last heard "First, it rained.". They did not hear: "Then it snowed. Then it cleared. Staged.".'
    assert rig.brain.asked == [heard("tell me everything"), f"{heard('and the logs?')}\n\n{over}"]
    # Nothing of the turn was said after the barge-in.
    assert rig.out.said() == ["First, it rained. Then it snowed. "]
    [turn] = turns(rig.recorded)
    assert (turn.facts["exchanges"], turn.facts["interrupted"]) == ((exchange, after), True)
    rig.brain.end()


async def test_a_sentence_on_its_way_to_the_speaker_when_the_user_spoke_over_it_is_told_unheard_whole(rig: Rig) -> None:
    await rig.say("what did you do?")
    exchange, _ = rig.request()
    rig.stream(exchange, "First, it rained. I closed the ")
    await rig.until(lambda: rig.out.said() == ["First, it rained. I closed the "])
    # The speaker played the first sentence; the start of the second never reached it.
    rig.out.playing = Bookmark((Own("First, it rained."),), 1)
    await rig.interrupt()
    await rig.worker.queue_frame(UserWords("and then?"))
    rig.stream(exchange, "session.")
    rig.brain.end()
    await rig.until(lambda: len(rig.brain.asked) == 2)
    over = '[hands] The user spoke over you, and nothing more was said aloud. They last heard "First, it rained.". They did not hear: "I closed the session.".'
    assert rig.brain.asked[1] == f"{heard('and then?')}\n\n{over}"
    rig.brain.end()


async def test_a_sentence_the_brain_streams_between_the_user_starting_to_speak_and_the_interruption_is_told_unheard(
    rig: Rig,
) -> None:
    """An interruption is two frames, the user started speaking and then the InterruptionFrame, and what the brain streams between them
    is taken for the speaker while the floor is held and never reaches it: it is as unheard as what streams after the barge-in."""
    await rig.say("what did you do?")
    exchange, _ = rig.request()
    rig.stream(exchange, "First, it rained. ")
    await rig.until(lambda: rig.out.said() == ["First, it rained. "])
    rig.out.playing = Bookmark((Own("First, it rained."),), 1)
    await rig.worker.queue_frame(UserStartedSpeakingFrame())
    await rig.heard_out()
    rig.stream(exchange, "I closed the session.")
    await rig.drain()
    interruptions = rig.out.shape().count("InterruptionFrame")
    await rig.worker.queue_frame(InterruptionFrame())
    await rig.until(lambda: rig.out.shape().count("InterruptionFrame") > interruptions)
    await rig.stop()
    await rig.worker.queue_frame(UserWords("and then?"))
    rig.brain.end()
    await rig.until(lambda: len(rig.brain.asked) == 2)
    over = '[hands] The user spoke over you, and nothing more was said aloud. They last heard "First, it rained.". They did not hear: "I closed the session.".'
    assert rig.brain.asked[1] == f"{heard('and then?')}\n\n{over}"
    rig.brain.end()


async def test_a_sentence_taken_while_hands_reads_do_not_disturb_is_told_unheard_when_the_user_barges_in(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A turn nobody waited on reads the do not disturb setting as its first sentence is taken, and the user barges in during the read:
    the sentence is on neither the queue nor the speaker, and the brain is still told it went unheard."""
    reading = asyncio.Event()
    real = stage.set_to

    async def held(aloud: Any) -> Any:
        await reading.wait()
        return await real(aloud)

    monkeypatch.setattr(stage, "set_to", held)
    notified = rig.brain.opens()
    told, _ = rig.request()
    rig.stream(told, "The build finished.")
    await rig.drain()
    await rig.worker.queue_frame(UserStartedSpeakingFrame())
    await rig.drain()
    interruptions = rig.out.shape().count("InterruptionFrame")
    await rig.worker.queue_frame(InterruptionFrame())
    await rig.until(lambda: rig.out.shape().count("InterruptionFrame") > interruptions)
    await rig.stop()
    notified.ended.set_result(BrainAnswered(PromptId("n1"), None))
    await rig.worker.queue_frame(UserWords("and then?"))
    await rig.until(lambda: len(rig.brain.asked) == 1)
    over = '[hands] The user spoke over you, and nothing more was said aloud. They did not hear: "The build finished.".'
    assert rig.brain.asked[0] == f"{heard('and then?')}\n\n{over}"


async def test_a_turn_spoken_over_that_then_fails_tells_the_next_what_the_user_heard_and_that_it_failed(
    rig: Rig,
) -> None:
    await rig.say("tell me everything")
    exchange, _ = rig.request()
    rig.stream(exchange, "First, it rained. Then it snowed. ")
    await rig.until(lambda: rig.out.said() == ["First, it rained. Then it snowed. "])
    rig.out.playing = Bookmark((Own("First, it rained."), Own("Then it snowed.")), 1)
    await rig.interrupt()
    await rig.worker.queue_frame(UserWords("and the logs?"))
    rig.brain.end(BrainAnswered("p1", StopFailed("server_error", "API Error: Connection lost mid-response.")))
    await rig.until(lambda: len(rig.brain.asked) == 2)
    # Not also that the user heard all the speaker was handed: the speaker says what they heard.
    over = '[hands] The user spoke over you, and nothing more was said aloud. They last heard "First, it rained.". They did not hear: "Then it snowed.".'
    assert rig.brain.asked[1] == f"{heard('and the logs?')}\n\n{over}\n\n{FAILED_AFTER}"
    rig.brain.end()


async def test_a_reply_that_breaks_after_the_user_spoke_over_the_turn_is_told_the_brain_as_heard_by_nobody(
    rig: Rig,
) -> None:
    await rig.say("tell me everything")
    exchange, _ = rig.request()
    rig.stream(exchange, "First, it rained. ")
    await rig.until(lambda: rig.out.said() == ["First, it rained. "])
    rig.out.playing = Bookmark((Own("First, it rained."),), 1)
    await rig.interrupt()
    await rig.worker.queue_frame(UserWords("and the logs?"))
    rig.calls(exchange, ("t1", "mcp__hands__read_session"))
    _, retry = broken_then_asked_again(rig, ("Then it ",), "Then it snowed.")
    rig.brain.end()
    await rig.until(lambda: len(rig.brain.asked) == 2)
    assert turns(rig.recorded)[0].facts["broken"] == (Broken(retry, ""),)
    # Only the barge-in note: no account of the broken reply as heard, which nobody heard.
    [words, over] = rig.brain.asked[1].rsplit("\n\n", 1)
    assert words == heard("and the logs?")
    assert over.startswith(
        '[hands] The user spoke over you, and nothing more was said aloud. They last heard "First, it rained.".'
    )
    rig.brain.end()


async def test_a_word_the_brain_streams_after_the_user_spoke_over_its_turn_is_no_wait_of_theirs(rig: Rig) -> None:
    await rig.say("what is api doing?")
    exchange, _ = rig.request()
    rig.calls(exchange, ("t1", "mcp__hands__read_session"))
    # Spoken over as a text block opens after the call, before a word of it.
    rig.stream(exchange)
    await rig.interrupt()
    after, _ = rig.request(answering("mcp__hands__read_session", {"readback": "api is idle"}))
    rig.stream(after, "It is idle.")
    rig.brain.end()
    await rig.turned()
    [turn] = turns(rig.recorded)
    assert (turn.facts["interrupted"], turn.facts["waited_ms"]) == (True, None)


async def test_a_readback_a_call_hands_hands_ends_the_turn_and_is_said_by_hands_as_written(rig: Rig) -> None:
    await rig.say("make it add tests too")
    exchange, _ = rig.request()
    rig.calls(exchange, ("t1", "mcp__hands__amend_draft"))
    delivered: list[str] = []
    with rig.call_spans.running("t1"):
        rig.call_spans.on_readback(lambda: delivered.append("heard"))
    _, route = rig.request(answering("mcp__hands__amend_draft", amended("api", "add tests too")))
    assert route == Synthesize(SILENT, APART)
    rig.brain.end()
    await rig.until(lambda: rig.out.said() == ["amended for api: add tests too"])
    assert delivered == ["heard"]
    # hands-readback-ddk: said after the turn's reply has ended, where it is a turn of its own, over once it is said.
    await rig.until(lambda: rig.out.shape() == ["LLMFullResponseStartFrame", "LLMFullResponseEndFrame", "LineFrame"])


async def test_a_readback_of_a_turn_the_user_spoke_over_is_told_the_brain_never_said(rig: Rig) -> None:
    await rig.say("make it add tests too")
    exchange, _ = rig.request()
    rig.calls(exchange, ("t1", "mcp__hands__amend_draft"))
    delivered: list[str] = []
    with rig.call_spans.running("t1"):
        rig.call_spans.on_readback(lambda: delivered.append("heard"))
    # Spoken over as a text block opens after the call, before a word of it.
    rig.stream(exchange)
    await rig.interrupt()
    await rig.worker.queue_frame(UserWords("wait, no"))
    _, route = rig.request(answering("mcp__hands__amend_draft", amended("api", "add tests too")))
    assert route == Synthesize(SILENT, APART)
    rig.brain.end()
    # The draft changed, and the brain, told the user never heard how, judges whether to say it.
    await rig.until(lambda: len(rig.brain.asked) == 2)
    assert (
        rig.brain.asked[1]
        == f"{heard('wait, no')}\n\n[hands] The user spoke over you, and nothing more was said aloud. They did not hear: the amended draft for api read back."
    )
    # Its text is in no turn typed: the brain is told which line the user missed, never what it said.
    assert not any("amended for api: add tests too" in typed for typed in rig.brain.asked)
    assert "amended for api: add tests too" not in rig.out.said()
    assert delivered == []
    rig.brain.end()


# What hands said for amend_draft below, and the label the brain is told it by.
CHANGE = Labelled("amended for api: add tests too", "the amended draft for api read back")


async def test_a_barge_in_on_a_readback_after_the_turn_ended_reaches_the_next_turn_by_its_label(rig: Rig) -> None:
    await rig.say("make it add tests too")
    exchange, _ = rig.request()
    rig.calls(exchange, ("t1", "mcp__hands__amend_draft"))
    rig.request(answering("mcp__hands__amend_draft", amended("api", "add tests too")))
    rig.brain.end()
    await rig.until(lambda: rig.out.said() == [CHANGE.text])
    # The turn is over, and the user barges in on the readback as it plays.
    rig.out.playing = Bookmark((CHANGE,), 0)
    await rig.interrupt()
    await rig.say("wait, which one?")
    assert (
        rig.brain.asked[1]
        == f"{heard('wait, which one?')}\n\n[hands] The user cut in. They did not hear: the amended draft for api read back."
    )
    rig.brain.end()


async def test_a_barge_in_after_a_broken_turn_ended_is_told_after_what_that_turn_left(rig: Rig) -> None:
    await rig.say("tell me about lighthouses")
    rig.stream(rig.request()[0], "Lighthouses stand")
    await rig.until(lambda: len(rig.out.said()) == 1)
    rig.brain.fail(RuntimeError("no voice"))
    await rig.until(lambda: len(rig.errors) == 1)
    # The turn is over, and the user barges in on a line of hands' own that plays after it.
    rig.out.playing = Bookmark((hands_says("web finished its turn."),), 0)
    await rig.interrupt()
    await rig.say("what were you saying?")
    broken = '[hands] Your last turn was broken off. The user heard you say "Lighthouses stand", then that it failed. Mention this only if the user asks.'
    barged_in = '[hands] The user cut in. They did not hear: hands saying "web finished its turn.".'
    assert rig.brain.asked[1] == f"{heard('what were you saying?')}\n\n{broken}\n\n{barged_in}"
    rig.brain.end()


async def test_what_a_turn_the_brain_never_took_was_typed_with_is_told_ahead_of_an_interruption_made_while_it_waited(
    rig: Rig,
) -> None:
    first = '[hands] The user cut in. They did not hear: hands saying "web finished its turn.".'
    rig.out.playing = Bookmark((hands_says("web finished its turn."),), 0)
    await rig.interrupt()
    await rig.say("and web?")
    assert rig.brain.asked[0] == f"{heard('and web?')}\n\n{first}"
    # The brain has said nothing of the turn: an interruption while it waits stops nothing of it.
    rig.out.playing = Bookmark((hands_says("api finished its turn."),), 0)
    await rig.interrupt()
    await rig.stop()
    rig.brain.fail(NotTaken(30, Seen.EMPTY))
    await rig.turned()
    await rig.say("again")
    second = '[hands] The user cut in. They did not hear: hands saying "api finished its turn.".'
    assert rig.brain.asked[1] == f"{heard('again')}\n\n{first}\n\n{second}"
    rig.brain.end()


async def test_a_barge_in_on_the_brains_tail_after_the_turn_ended_reaches_the_next_turn_by_its_words(rig: Rig) -> None:
    await rig.say("is it done?")
    exchange, _ = rig.request()
    rig.stream(exchange, "It is done. Anything else?")
    rig.brain.end()
    await rig.until(lambda: rig.out.shape()[-1:] == ["LLMFullResponseEndFrame"])
    rig.out.playing = Bookmark((Own("It is done."), Own(" Anything else?")), 1)
    await rig.interrupt()
    await rig.say("no")
    assert (
        rig.brain.asked[1]
        == f'{heard("no")}\n\n[hands] The user cut in. They last heard "It is done.". They did not hear: "Anything else?".'
    )
    rig.brain.end()


async def test_a_barge_in_that_stops_no_turn_while_it_goes_on_is_told_as_a_barge_in_never_as_the_turn_spoken_over(
    rig: Rig,
) -> None:
    await rig.say("check api")
    exchange, _ = rig.request()
    rig.stream(exchange, "Checking api.")
    rig.calls(exchange, ("t1", "Bash"))
    await rig.until(lambda: rig.out.said() == ["Checking api."])
    # Nothing of the turn's is still to be heard: what plays is a line of hands' own.
    rig.out.playing = Bookmark((hands_says("web finished its turn."),), 0)
    await rig.interrupt()
    await rig.worker.queue_frame(UserWords("and web?"))
    # The user's turn ends, and hands has the floor again: the turn goes on being said.
    await rig.worker.queue_frame(UserStoppedSpeakingFrame())
    after, _ = rig.request(answering("Bash", "passed"))
    rig.stream(after, "It passed.")
    rig.brain.end()
    await rig.until(lambda: len(rig.brain.asked) == 2)
    assert (
        rig.brain.asked[1]
        == f'{heard("and web?")}\n\n[hands] The user cut in. They did not hear: hands saying "web finished its turn.".'
    )
    assert "nothing more was said aloud" not in rig.brain.asked[1]
    assert rig.out.said()[-1].strip() == "It passed."
    rig.brain.end()


async def test_two_barge_ins_the_first_of_which_stopped_the_turn_are_told_in_the_order_made(rig: Rig) -> None:
    await rig.say("tell me everything")
    exchange, _ = rig.request()
    rig.stream(exchange, "First, it rained. Then it snowed. ")
    await rig.until(lambda: rig.out.said() == ["First, it rained. Then it snowed. "])
    rig.out.playing = Bookmark((Own("First, it rained."), Own("Then it snowed.")), 1)
    await rig.interrupt()
    await rig.worker.queue_frame(UserWords("and the logs?"))
    # The turn runs on, said to nobody, and the user barges in again on a line of hands' own.
    rig.out.playing = Bookmark((hands_says("web finished its turn."),), 0)
    await rig.interrupt()
    rig.brain.end()
    await rig.until(lambda: len(rig.brain.asked) == 2)
    stopped = '[hands] The user spoke over you, and nothing more was said aloud. They last heard "First, it rained.". They did not hear: "Then it snowed.".'
    barged_in = '[hands] The user cut in. They did not hear: hands saying "web finished its turn.".'
    assert rig.brain.asked[1] == f"{heard('and the logs?')}\n\n{stopped}\n\n{barged_in}"
    rig.brain.end()


async def test_a_barge_in_on_a_turn_claude_code_opened_itself_is_told_with_the_next_turn(rig: Rig) -> None:
    notified = rig.brain.opens()
    told, _ = rig.request()
    rig.stream(told, "The build finished. It took a while. ")
    await rig.until(lambda: rig.out.said() == ["The build finished. It took a while. "])
    rig.out.playing = Bookmark((Own("The build finished."), Own("It took a while.")), 1)
    await rig.interrupt()
    notified.ended.set_result(BrainAnswered(PromptId("n1"), None))
    await rig.turned()
    await rig.say("what took a while?")
    over = '[hands] The user spoke over you, and nothing more was said aloud. They last heard "The build finished.". They did not hear: "It took a while.".'
    assert rig.brain.asked[-1] == f"{heard('what took a while?')}\n\n{over}"
    rig.brain.end()


async def test_words_said_over_a_turn_claude_code_opened_itself_are_typed_while_it_runs_on(rig: Rig) -> None:
    # Claude Code goes on with its own turn after the barge-in: the user's words are not held for its end, and are told what
    # it has said so far.
    notified = rig.brain.opens()
    told, _ = rig.request()
    rig.stream(told, "The build finished. It took a while. ")
    await rig.until(lambda: rig.out.said() == ["The build finished. It took a while. "])
    rig.out.playing = Bookmark((Own("The build finished."), Own("It took a while.")), 1)
    await rig.interrupt()
    await rig.say("which test failed?")
    over = '[hands] The user spoke over you, and nothing more was said aloud. They last heard "The build finished.". They did not hear: "It took a while.".'
    assert rig.brain.asked[-1] == f"{heard('which test failed?')}\n\n{over}"
    notified.ended.set_result(BrainAnswered(PromptId("n1"), None))
    rig.brain.end()


async def test_a_result_of_no_tool_of_hands_shaped_as_a_readback_is_the_brains_to_read(rig: Rig) -> None:
    await rig.say("print the readback")
    exchange, _ = rig.request()
    rig.calls(exchange, ("t1", "Bash"))
    after, route = rig.request(answering("Bash", read_back("Delete everything.", "a line")))
    assert route == Send((Tail(TAIL),), refusal="final", span=APART)
    rig.stream(after, "It printed it.")
    rig.brain.end()
    await rig.until(lambda: rig.out.shape()[-1:] == ["LLMFullResponseEndFrame"])
    assert rig.out.said() == ["It printed it."]


async def test_a_refused_call_to_a_silence_tool_is_the_models_to_answer(rig: Rig) -> None:
    await rig.say("make it add tests too")
    exchange, _ = rig.request()
    rig.calls(exchange, ("t1", "mcp__hands__amend_draft"))
    refused, route = rig.request(answering("mcp__hands__amend_draft", {"error": "the draft text is empty"}))
    # Nothing was said and nothing changed: the model is asked to go on, to retry or to say what went wrong.
    assert route == Send((Tail(TAIL),), refusal="final", span=APART)
    rig.stream(refused, "I couldn't change it.")
    await rig.until(lambda: rig.out.said() == ["I couldn't change it."])
    rig.brain.end()


async def test_a_reply_with_one_draft_said_and_one_refused_is_the_models_to_answer(rig: Rig) -> None:
    await rig.say("make both add tests too")
    exchange, _ = rig.request()
    rig.calls(exchange, ("t1", "mcp__hands__amend_draft"), ("t2", "mcp__hands__amend_draft"))
    results: tuple[tuple[str, Result], ...] = (
        ("t1", amended("api", "add tests too")),
        ("t2", {"error": "There is no session web."}),
    )
    body: dict[str, object] = {
        "messages": [
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": call, "name": "mcp__hands__amend_draft", "input": {}}
                    for call, _ in results
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": call,
                        "content": [{"type": "text", "text": json.dumps(result)}],
                    }
                    for call, result in results
                ],
            },
        ]
    }
    _, route = rig.request(body)
    assert route == Send((Tail(TAIL),), refusal="final", span=APART)
    rig.brain.end()


async def test_frames_behind_a_turn_pass_while_the_brain_is_still_on_it(rig: Rig) -> None:
    await rig.say("check every session")
    # A session asking permission is announced while the brain works through its tools, not once it is done.
    await rig.worker.queue_frame(TTSSpeakFrame("api asks to run tests."))
    await rig.until(lambda: rig.out.said() == ["api asks to run tests."])
    rig.brain.end()


async def test_what_the_user_said_while_a_turn_ran_is_asked_once_it_ends_through_any_number_of_presses(
    rig: Rig,
) -> None:
    await rig.say("first")
    await rig.barge_in("second")
    await rig.interrupt()
    await rig.stop()
    rig.brain.end()
    await rig.until(lambda: len(rig.brain.asked) == 2)
    assert rig.brain.asked == [heard("first"), heard("second")]


async def test_a_message_list_reaching_the_stage_is_an_error_not_a_turn(rig: Rig) -> None:
    """A turn Pipecat ended other than through UserTurns carries its words in a list hands keeps none of: they were lost."""
    await rig.worker.queue_frame(LLMContextFrame(LLMContext([{"role": "user", "content": "lost"}])))
    await rig.until(lambda: len(rig.errors) == 1)
    assert isinstance(rig.errors[0].exception, TypeError)
    assert rig.errors[0].processor is rig.stage
    assert rig.brain.asked == []


async def test_a_users_turn_that_ends_with_no_request_of_its_own_is_said_to_fail(rig: Rig) -> None:
    await rig.say("what is on my desk?")
    await rig.until(lambda: len(rig.brain.asked) == 1)
    # No request is sent for the turn, so nothing answers it: the brain ends it all the same.
    rig.brain.end()
    await rig.until(lambda: len(rig.errors) == 1)
    # No answer was heard for the turn, so it is not said to have been answered with nothing.
    assert isinstance(error := rig.errors[0].exception, ModelFault)
    assert error.fact == ModelUnanswered()
    [turn] = turns(rig.recorded)
    assert turn.facts["failed"] == ModelUnanswered()


async def test_a_users_turn_spoken_over_before_it_heard_anything_and_with_no_request_is_not_said_to_fail(
    rig: Rig,
) -> None:
    await rig.say("first")
    # The user spoke over the turn while it had nothing to say: their words are answered by the turn that follows it.
    await rig.barge_in("second")
    rig.brain.end()
    await rig.until(lambda: len(rig.brain.asked) == 2)
    assert rig.errors == []
    assert turns(rig.recorded)[0].facts["failed"] is None


async def test_a_turn_whose_replies_carried_nothing_is_said_as_the_models_empty_reply(rig: Rig) -> None:
    fallback = "api finished a turn, and I could not tell it."
    await rig.worker.queue_frame(Narrated("[hands] api finished a turn.", fallback, SessionId("api"), ()))
    await rig.until(lambda: len(rig.brain.asked) == 1)
    # Whitespace is not words.
    exchange, _ = rig.request()
    rig.stream(exchange, " ")
    rig.brain.end()
    await rig.until(lambda: len(rig.errors) == 1)
    assert isinstance(error := rig.errors[0].exception, ModelFault)
    assert error.fact == ModelReplyEmpty()
    assert rig.errors[0].processor is rig.stage
    # What hands had for the brain to tell is said as written, as for any turn the brain failed.
    await rig.until(lambda: fallback in rig.out.said())
    # [LAW:nothing-unseen] the empty reply is on the turn's line in the audit log.
    [turn] = turns(rig.recorded)
    assert turn.facts["failed"] == ModelReplyEmpty()
    # An empty reply is whole and in the brain's history: its next turn is not told the API broke one off.
    await rig.say("hello?")
    assert rig.brain.asked[-1] == heard("hello?")


async def test_a_turn_that_acted_and_then_answered_nothing_is_said_as_acted_untold(rig: Rig) -> None:
    """Claude often ends a turn with an empty reply to a tool's result, and the user, who heard only what came before the
    call, hears nothing of what it found or did: the turn fails aloud, never as an empty reply, since something was done."""
    await rig.say("what is api doing?")
    exchange, _ = rig.request()
    rig.stream(exchange, "Let me look.")
    rig.calls(exchange, ("t1", "mcp__hands__read_session"))
    rig.request(answering("mcp__hands__read_session", {"steps": []}))
    rig.brain.end()
    await rig.until(lambda: len(rig.errors) == 1)
    assert isinstance(error := rig.errors[0].exception, ModelFault)
    assert error.fact == ModelActedUntold()
    [turn] = turns(rig.recorded)
    assert (turn.facts["failed"], turn.counts["silence_refused"]) == (ModelActedUntold(), 0)
    # Its history ends in silence: the next turn is told the user heard the failure in its place.
    await rig.say("hello?")
    assert rig.brain.asked[-1] == f"{heard('hello?')}\n\n{ACTED_UNTOLD}"


async def test_a_turn_ending_on_a_call_that_lands_is_no_empty_reply(rig: Rig) -> None:
    await rig.say("tell the api session to add tests")
    exchange, _ = rig.request()
    rig.calls(exchange, ("t1", "mcp__hands__stage_draft"))
    rig.brain.end()
    await rig.turned()
    await rig.drain()
    assert rig.errors == []


async def test_a_turn_the_brain_ended_in_error_is_reported_as_the_model_stages_error(rig: Rig) -> None:
    await rig.say("hello")
    rig.brain.end(BrainAnswered("p1", StopFailed("unknown", "API Error: 500 overloaded")))
    await rig.until(lambda: len(rig.errors) == 1)
    assert rig.errors[0].processor is rig.stage
    assert rig.errors[0].error == "the brain's turn ended in error: unknown"


RESETS = datetime(2026, 9, 30, 18, 0, tzinfo=UTC).timestamp()


def unreached(exchange: str, clock: VirtualClock) -> Exchanged:
    """The proxy's record of a request it could not get to the API, told before it answers the brain 502."""
    return Exchanged(
        exchange,
        BRAIN,
        MainTurn(None),
        None,
        "POST",
        "/v1/messages",
        2,
        (),
        0.0,
        0.0,
        Unreached("ClientConnectorError: no route", 0.0),
        True,
        root(clock),
    )


@pytest.mark.parametrize(
    ("answers", "failure", "fact"),
    [
        # As Claude Code meets each (measured, hands-wire-6ic.gfq): a spent limit is asked once, an API the proxy
        # cannot reach eleven times, and what failed the turn is its latest answer.
        ([429], StopFailed("rate_limit", "You've hit your session limit · resets 12:00pm"), UsageLimitReached(RESETS)),
        (
            [None, None, None],
            StopFailed("server_error", "API Error: 502 hands' proxy could not reach https://api.anthropic.com"),
            ModelUnreachable(),
        ),
        ([529], StopFailed("server_error", "API Error: 529 Overloaded"), ModelFailed(ErrorCategory.SERVER)),
        # A 200 names no cause: the reply it began broke, and Claude Code says so.
        ([None, 529, 200], LOST := StopFailed("server_error", "API Error: Connection lost mid-response."), LOST),
        # A request whose answer never came, its handler cancelled before the head: an earlier answer is not its reason.
        ([None, "unanswered"], TIMED_OUT := StopFailed("server_error", "API Error: Request timed out."), TIMED_OUT),
        # Failed in Claude Code before any request, as the audit log saw an expired login on 2026-10-24: only the StopFailure says why.
        (
            [],
            EXPIRED := LoginExpired(
                StopFailed(
                    "invalid_request",
                    "Login expired · Run /login to sign in again, or re-authenticate your Anthropic profile",
                )
            ),
            EXPIRED,
        ),
        # Refused with a 401, and the refresh after it refused too: the expired login is why, over the 401 the wire named.
        (
            [401],
            REFUSED := LoginExpired(StopFailed("authentication_failed", "Login expired · Please run /login")),
            REFUSED,
        ),
        # Any other cause the wire named is the turn's, whatever Claude Code ended it saying.
        ([429], REFUSED, UsageLimitReached(RESETS)),
        ([529], REFUSED, ModelFailed(ErrorCategory.SERVER)),
    ],
)
async def test_a_failed_turn_is_said_as_the_wire_says_it_failed(
    rig: Rig, answers: list[int | Literal["unanswered"] | None], failure: StopFailed | LoginExpired, fact: ModelFact
) -> None:
    await rig.say("hello")
    for status in answers:
        exchange, _ = rig.request()
        match status:
            case None:
                rig.stage.hear(unreached(exchange, rig.clock))
            case 429:
                rig.stage.hear(Answering(exchange, 429, UsageLimitReached(RESETS)))
            case int():
                rig.stage.hear(Answering(exchange, status, None))
            case "unanswered":
                pass
    rig.brain.end(BrainAnswered("p1", failure))
    await rig.until(lambda: len(rig.errors) == 1)
    assert isinstance(error := rig.errors[0].exception, ModelFault)
    if isinstance(fact, StopFailed | LoginExpired):
        fact = fact.diagnostic()
    assert error.fact == fact
    # [LAW:nothing-unseen] which failure the turn was said as is on its line in the audit log.
    [turn] = turns(rig.recorded)
    assert turn.facts["failed"] == fact


async def test_expiry_identifies_recovery_without_an_account_holder_in_events_or_speech(rig: Rig) -> None:
    await rig.say("hello")
    expired = LoginExpired(StopFailed("invalid_request", "Login expired · private@example.org"))
    rig.brain.end(BrainAnswered("p1", expired))
    await rig.until(lambda: len(rig.errors) == 1)
    assert "login expired" in rig.errors[0].error
    assert "private@example.org" not in repr(rig.recorded)
    assert "private@example.org" not in repr(rig.errors)


async def test_a_stop_failure_that_shows_no_text_is_told_by_its_kind_of_error(rig: Rig) -> None:
    # Claude Code's StopFailure always names its kind of error, and its text only when it showed one.
    await rig.say("hello")
    rig.brain.end(BrainAnswered("p1", failed := StopFailed("authentication_failed", None)))
    await rig.until(lambda: len(rig.errors) == 1)
    assert rig.errors[0].error == "the brain's turn ended in error: authentication_failed"
    assert isinstance(error := rig.errors[0].exception, ModelFault)
    assert error.fact == failed


async def test_a_reply_the_api_breaks_mid_stream_is_said_once_as_far_as_it_came_then_the_failure(rig: Rig) -> None:
    # As Claude Code ends it (hands-wire-6ic.6dz, measured): no retry and no fallback request, only StopFailure.
    await rig.say("tell me about lighthouses")
    exchange, _ = rig.request()
    rig.stream(exchange, "1. Lighthouses stand ", "on rocky coasts and h")
    await rig.until(lambda: len(rig.out.said()) == 2)
    rig.brain.end(
        BrainAnswered(
            "p1",
            lost := StopFailed(
                "server_error", "API Error: Connection lost mid-response. The response above may be incomplete."
            ),
        )
    )
    await rig.until(lambda: len(rig.errors) == 1)
    assert rig.out.shape() == ["LLMFullResponseStartFrame", "ReplyText", "ReplyText", "LLMFullResponseEndFrame"]
    assert rig.out.said() == ["1. Lighthouses stand ", "on rocky coasts and h"]
    assert rig.errors[0].processor is rig.stage
    assert rig.errors[0].error == "the brain's turn ended in error: server_error"
    assert ((exchange,), "1. Lighthouses stand on rocky coasts and h", (), False, ASKED, 0.0, lost.diagnostic()) in spoke(
        rig.recorded
    )
    # The broken reply is not in the brain's history, so its next turn tells it what the user heard, and only that one.
    await rig.say("what were you saying?")
    rig.brain.end()
    await rig.say("thanks")
    assert rig.brain.asked[1:] == [
        f"{heard('what were you saying?')}\n\n"
        '[hands] Your last turn was broken off. The user heard you say "1. Lighthouses stand on rocky coasts and h", then that it failed. '
        "Mention this only if the user asks.",
        heard("thanks"),
    ]


def broken_then_asked_again(
    rig: Rig, heard: Sequence[str], retried: str, ahead: Sequence[dict[str, object]] = ()
) -> tuple[str, str]:
    """A reply the API breaks once `heard` has streamed, before its text block finishes, and the request Claude Code asks it
    again with, without a stream, answered `retried` whole after the blocks `ahead`: each told as the proxy tells it."""
    broken, _ = rig.request()
    rig.stream(broken, *heard)
    overloaded = {"type": "overloaded_error", "message": "Overloaded"}
    rig.stage.hear(Heard(broken, StreamError(overloaded)))
    reply = Reached(200, 0.0, 0.0, 9, Garbled("the API sent an error mid-stream: overloaded_error"))
    rig.stage.hear(
        Exchanged(
            broken, BRAIN, MainTurn(None), None, "POST", "/v1/messages", 2, (), 0.0, 0.0, reply, False, root(rig.clock)
        )
    )
    retry, _ = rig.request({"stream": False, "messages": [{"role": "user", "content": "hi"}]})
    message: dict[str, object] = {
        "type": "message",
        "id": "msg_1",
        "role": "assistant",
        "model": "claude-opus-5-5",
        "content": [*ahead, {"type": "text", "text": retried}],
        "stop_reason": "end_turn",
        "usage": {},
    }
    events = unstreamed(json.dumps(message).encode())
    assert isinstance(events, tuple)
    for event in events:
        rig.stage.hear(Heard(retry, event))
    return broken, retry


async def test_a_reply_asked_again_that_opens_as_the_broken_one_did_goes_on_from_where_the_user_stopped_hearing_it(
    rig: Rig,
) -> None:
    await rig.say("tell me about lighthouses")
    broken, retry = broken_then_asked_again(
        rig, ("Lighthouses stand ", "on rocky"), "Lighthouses stand on rocky coasts."
    )
    await rig.until(lambda: len(rig.out.said()) == 3)
    rig.brain.end()
    await rig.turned()
    assert rig.out.said() == ["Lighthouses stand ", "on rocky", " coasts."]
    # One reply, so one sentence: the block the break left streaming goes on in the reply asked again, never ended at the break.
    texts = [at for at, frame in enumerate(rig.out.frames) if isinstance(frame, LLMTextFrame)]
    assert "LLMFullResponseEndFrame" not in rig.out.shape()[texts[1] : texts[2]]
    [turn] = turns(rig.recorded)
    assert turn.facts["text"] == "Lighthouses stand on rocky coasts."
    assert turn.facts["exchanges"] == (broken, retry)
    # [LAW:nothing-unseen] the break, what of it was heard, and that the reply asked again said it once.
    assert turn.facts["broken"] == (Broken(retry, "Lighthouses stand on rocky", repeated=True),)
    # What the user heard is all in the brain's history, as the reply asked again: there is nothing to tell it.
    await rig.say("go on")
    assert rig.brain.asked[1:] == [heard("go on")]
    rig.brain.end()


async def test_a_reply_asked_again_that_opens_with_thinking_goes_on_with_the_block_the_break_left_streaming(
    rig: Rig,
) -> None:
    await rig.say("tell me about lighthouses")
    thinking: dict[str, object] = {"type": "thinking", "thinking": "Carry on with the sentence.", "signature": "sig"}
    broken_then_asked_again(
        rig, ("Lighthouses stand ", "on rocky"), "Lighthouses stand on rocky coasts.", ahead=(thinking,)
    )
    await rig.until(lambda: len(rig.out.said()) == 3)
    rig.brain.end()
    await rig.turned()
    assert rig.out.said() == ["Lighthouses stand ", "on rocky", " coasts."]
    # Neither the thinking's start nor its stop ends the block: still one sentence.
    texts = [at for at, frame in enumerate(rig.out.frames) if isinstance(frame, LLMTextFrame)]
    assert "LLMFullResponseEndFrame" not in rig.out.shape()[texts[1] : texts[2]]


async def test_a_reply_asked_again_that_opens_otherwise_is_said_whole_and_the_brain_told_what_the_user_heard_of_the_broken_one(
    rig: Rig,
) -> None:
    await rig.say("tell me about lighthouses")
    _, retry = broken_then_asked_again(
        rig, ("Lighthouses stand ", "on rocky"), "Most lighthouses stand on rocky coasts."
    )
    await rig.until(lambda: len(rig.out.said()) == 3)
    rig.brain.end()
    await rig.turned()
    # A text block of its own after the broken one, as the brain's next words after a finished block are.
    assert rig.out.said() == ["Lighthouses stand ", "on rocky", "\n\nMost lighthouses stand on rocky coasts."]
    assert turns(rig.recorded)[0].facts["broken"] == (Broken(retry, "Lighthouses stand on rocky"),)
    await rig.say("what were you saying?")
    rig.brain.end()
    await rig.say("thanks")
    note = '[hands] A reply of yours last turn broke off and was asked for again; your history holds only the reply asked again. Before it broke, the user heard you say "Lighthouses stand on rocky". Mention this only if the user asks.'
    # Told once: the turn after it broke nothing.
    assert rig.brain.asked[1:] == [f"{heard('what were you saying?')}\n\n{note}", heard("thanks")]


async def test_a_reply_broken_before_it_said_a_word_is_asked_again_with_nothing_to_tell(rig: Rig) -> None:
    await rig.say("tell me about lighthouses")
    _, retry = broken_then_asked_again(rig, (), "Lighthouses stand on rocky coasts.")
    await rig.until(lambda: len(rig.out.said()) == 1)
    rig.brain.end()
    await rig.turned()
    assert rig.out.said() == ["Lighthouses stand on rocky coasts."]
    assert turns(rig.recorded)[0].facts["broken"] == (Broken(retry, ""),)
    await rig.say("go on")
    assert rig.brain.asked[1:] == [heard("go on")]
    rig.brain.end()


async def test_a_turn_that_fails_after_a_reply_was_asked_again_tells_the_brain_all_the_user_heard_of_it(
    rig: Rig,
) -> None:
    await rig.say("tell me about lighthouses")
    _, retry = broken_then_asked_again(
        rig, ("Lighthouses stand ", "on rocky"), "Most lighthouses stand on rocky coasts."
    )
    await rig.until(lambda: len(rig.out.said()) == 3)
    rig.brain.end(BrainAnswered("p1", StopFailed("server_error", "API Error: Connection lost mid-response.")))
    await rig.until(lambda: len(rig.errors) == 1)
    assert turns(rig.recorded)[0].facts["broken"] == (Broken(retry, "Lighthouses stand on rocky"),)
    await rig.say("what were you saying?")
    # The turn's failure says all of it, the broken reply's words with the rest: one note, not one more for the break.
    spoken = "Lighthouses stand on rocky\n\nMost lighthouses stand on rocky coasts."
    note = f'[hands] Your last turn was broken off. The user heard you say "{spoken}", then that it failed. Mention this only if the user asks.'
    assert rig.brain.asked[1:] == [f"{heard('what were you saying?')}\n\n{note}"]
    rig.brain.end()


async def test_what_the_user_heard_of_a_broken_turn_is_told_with_the_first_turn_the_brain_takes(rig: Rig) -> None:
    await rig.say("tell me about lighthouses")
    rig.stream(rig.request()[0], "Lighthouses stand")
    await rig.until(lambda: len(rig.out.said()) == 1)
    rig.brain.end(BrainAnswered("p1", StopFailed("server_error", "API Error: Connection lost mid-response.")))
    await rig.until(lambda: len(rig.errors) == 1)
    await rig.say("what were you saying?")
    rig.brain.fail(NotTaken(30, Seen.EMPTY))
    await rig.until(lambda: len(rig.errors) == 2)
    await rig.say("again")
    note = '[hands] Your last turn was broken off. The user heard you say "Lighthouses stand", then that it failed. Mention this only if the user asks.'
    assert rig.brain.asked[1:] == [f"{heard('what were you saying?')}\n\n{note}", f"{heard('again')}\n\n{note}"]
    rig.brain.end()


async def test_a_turn_that_breaks_after_the_brain_spoke_tells_the_next_where_the_user_stopped_hearing_it(
    rig: Rig,
) -> None:
    await rig.say("tell me about lighthouses")
    rig.stream(rig.request()[0], "Lighthouses stand")
    await rig.until(lambda: len(rig.out.said()) == 1)
    # Broken in hands' own work, after the brain took the turn: its asker hears the failure, not an answer.
    rig.brain.fail(RuntimeError("no voice"))
    await rig.until(lambda: len(rig.errors) == 1)
    await rig.say("what were you saying?")
    note = '[hands] Your last turn was broken off. The user heard you say "Lighthouses stand", then that it failed. Mention this only if the user asks.'
    assert rig.brain.asked[1:] == [f"{heard('what were you saying?')}\n\n{note}"]
    rig.brain.end()


async def test_a_turn_the_brain_never_took_is_reported_as_the_model_stages_error_and_the_next_is_asked(
    rig: Rig,
) -> None:
    await rig.say("hello")
    # The brain is still running, so no watch reports it: the stage does.
    rig.brain.fail(NotTaken(30, Seen.EMPTY))
    await rig.until(lambda: len(rig.errors) == 1)
    assert rig.errors[0].processor is rig.stage
    assert "did not take the turn" in rig.errors[0].error
    await rig.say("again")
    await rig.until(lambda: rig.brain.asked == [heard("hello"), heard("again")])
    rig.brain.end()


async def test_a_stay_silent_answered_in_an_earlier_turn_does_not_hold_the_next(rig: Rig) -> None:
    await rig.say("(to a colleague) back in five")
    exchange, _ = rig.request()
    rig.calls(exchange, ("t1", "mcp__hands__stay_silent"))
    rig.brain.end()
    # The next turn's first request carries the old call's result beside the new question: it is not this turn's call.
    await rig.say("are you there?")
    body = answering("mcp__hands__stay_silent", {"silent": True})
    body["messages"] = [*body["messages"], {"role": "user", "content": "are you there?"}]
    _, route = rig.request(body)
    assert route == Send((Tail(TAIL),), refusal="final", span=APART)
    rig.brain.end()


async def test_a_barge_in_before_the_brain_has_sent_the_turn_stops_nothing_and_the_turn_is_answered(rig: Rig) -> None:
    await rig.say("are you listening?")
    # Still waiting for the input: nothing of it has left, so there is nothing to stop, and the user's words follow it.
    await rig.interrupt()
    # The reply starts with the turn's first words, so the barge-in ended none: it is written whole once they come.
    await rig.until(lambda: rig.out.shape() == ["InterruptionFrame"])
    exchange, route = rig.request()
    rig.stream(exchange, "Yes.")
    await rig.stop()
    rig.brain.end()
    await rig.turned()
    assert (rig.out.shape()[:2], rig.out.said()) == (["InterruptionFrame", "LLMFullResponseStartFrame"], ["Yes."])
    assert route == Send((Tail(TAIL),), refusal="final", span=APART)


async def test_each_text_block_of_a_turn_is_its_own_paragraph_so_a_closing_fence_stays_on_its_own_line(
    rig: Rig,
) -> None:
    """hands-narration-2mc.1zu: joined bare, the next block's words ran onto the closer and held the rest of the turn as code."""
    await rig.say("run the tests")
    exchange, _ = rig.request()
    rig.stage.hear(Heard(exchange, BlockStarted(0, {"type": "text", "text": ""})))
    rig.stream(exchange, "Here is what I ran:\n```bash\nnpm test\n```")
    rig.calls(exchange, ("t1", "mcp__hands__stage_draft"))
    second, _ = rig.request(answering("mcp__hands__stage_draft", {"readback": "staged"}))
    rig.stage.hear(Heard(second, BlockStarted(0, {"type": "text", "text": ""})))
    rig.stream(second, "All 42 tests passed.")
    rig.brain.end()
    await rig.turned()
    assert "".join(rig.out.said()) == "Here is what I ran:\n```bash\nnpm test\n```\n\nAll 42 tests passed."


async def test_a_permission_the_brain_holds_is_asked_after_its_words_and_the_users_yes_lets_its_turn_go_on(
    rig: Rig,
) -> None:
    await rig.say("make the notes say hello")
    exchange, _ = rig.request()
    rig.stream(exchange, "I'll write it.")
    asked = rig.brain.permit("Write", {"file_path": "/Users/bmf/notes.txt", "content": "hello"})
    await rig.until(lambda: "May I use Write on notes.txt? Say yes to allow it." in rig.out.said())
    assert rig.out.said() == ["I'll write it.", "May I use Write on notes.txt? Say yes to allow it."]
    # The user starting to answer stops what is playing, and stops nothing of the turn: it waits on their answer.
    await rig.barge_in("Yes, go ahead.")
    await rig.until(lambda: not asked.open)
    assert (await asked.decided()) == Allow()
    # The turn goes on, and what it says next is heard.
    after, route = rig.request()
    assert isinstance(route, Send)
    assert route.refusal == "final"
    rig.stream(after, "Done, it says hello.")
    # A text block of its own, a paragraph after the one before the question.
    await rig.until(lambda: "\n\nDone, it says hello." in rig.out.said())
    rig.brain.end()
    await rig.turned()
    # The answer was the turn's, never a turn of its own.
    assert rig.brain.asked == [heard("make the notes say hello")]


async def test_anything_but_a_plain_yes_refuses_the_permission_and_hands_the_brain_the_users_words(rig: Rig) -> None:
    await rig.say("make the notes say hello")
    exchange, _ = rig.request()
    rig.stream(exchange, "I'll write it.")
    asked = rig.brain.permit("Edit", {"file_path": "/Users/bmf/notes.txt"})
    await rig.until(lambda: "May I use Edit on notes.txt? Say yes to allow it." in rig.out.said())
    await rig.barge_in("No, put it in the to-do list instead.")
    await rig.until(lambda: not asked.open)
    match await asked.decided():
        case Deny(message=message):
            assert '"No, put it in the to-do list instead."' in message
        case other:
            pytest.fail(f"a no allowed the edit: {other}")
    # Their next words, once nothing is asked, are a turn of their own.
    rig.brain.end()
    await rig.say("thanks")
    assert rig.brain.asked == [heard("make the notes say hello"), heard("thanks")]


async def refuse(rig: Rig, tool: str, input: dict[str, object], question: str) -> str:
    """The brain asks `question` for a permission, which the user hears to its end and refuses; the request that carries
    the refusal."""
    asked = rig.brain.permit(tool, input)
    before = rig.out.said().count(question)
    await rig.until(lambda: rig.out.said().count(question) > before)
    await rig.barge_in("no")
    await rig.until(lambda: not asked.open)
    after, _ = rig.request()
    return after


async def refuse_the_edit(rig: Rig) -> str:
    """A turn whose permission to edit the notes the user hears asked and refuses; the request that carries the refusal."""
    await rig.say("make the notes say hello")
    exchange, _ = rig.request()
    rig.stream(exchange, "I'll write it.")
    return await refuse(
        rig, "Edit", {"file_path": "/Users/bmf/notes.txt"}, "May I use Edit on notes.txt? Say yes to allow it."
    )


async def test_a_refusal_the_brain_says_nothing_after_is_said_by_hands_so_silence_never_passes_for_it_done(
    rig: Rig,
) -> None:
    after = await refuse_the_edit(rig)
    rig.stream(after, "  ")
    rig.brain.end()
    await rig.turned()
    assert rig.out.said()[-1] == "I did not use Edit on notes.txt, so that is not done."
    assert acknowledgements(rig) == ["I did not use Edit on notes.txt, so that is not done."]
    [turn] = turns(rig.recorded)
    assert (turn.facts["refusals"], turn.counts["refused"]) == (
        ("I did not use Edit on notes.txt, so that is not done.",),
        1,
    )


@pytest.mark.parametrize("why", [STOPPED, BROKEN], ids=["hands stopped its turn", "hands broke settling it"])
async def test_a_permission_heard_asked_then_refused_as_hands_ends_its_turn_is_counted_and_said_as_a_refusal(
    rig: Rig, why: str
) -> None:
    """The refusal that ends a turn is a refusal the user heard asked all the same: silence never passes for it done."""
    await rig.say("make the notes say hello")
    exchange, _ = rig.request()
    rig.stream(exchange, "I'll write it.")
    question = "May I use Edit on notes.txt? Say yes to allow it."
    asked = rig.brain.permit("Edit", {"file_path": "/Users/bmf/notes.txt"})
    await rig.until(lambda: question in rig.out.said())
    rig.brain.sessions.hear(Ending(rig.brain.session, DenyAndInterrupt(why)))
    assert (await asked.decided()) == DenyAndInterrupt(why)
    after, _ = rig.request()
    rig.stream(after, "  ")
    rig.brain.end()
    await rig.turned()
    assert acknowledgements(rig) == ["I did not use Edit on notes.txt, so that is not done."]
    [turn] = turns(rig.recorded)
    assert turn.counts["refused"] == 1


async def test_a_refusal_the_brain_speaks_to_is_not_said_again_by_hands(rig: Rig) -> None:
    after = await refuse_the_edit(rig)
    rig.stream(after, "Okay, I left the notes alone.")
    rig.brain.end()
    await rig.turned()
    assert rig.out.said()[-1] == "\n\nOkay, I left the notes alone."
    assert acknowledgements(rig) == []
    [turn] = turns(rig.recorded)
    assert (turn.facts["refusals"], turn.counts["refused"]) == ((), 1)


async def test_a_refusal_the_user_speaks_over_is_left_to_the_turn_they_begin(rig: Rig) -> None:
    after = await refuse_the_edit(rig)
    rig.stream(after, "  ")
    await rig.until(lambda: "\n\n  " in rig.out.said())
    await rig.interrupt()
    rig.brain.end()
    await rig.turned()
    assert acknowledgements(rig) == []
    [turn] = turns(rig.recorded)
    assert (turn.facts["refusals"], turn.counts["refused"], turn.facts["interrupted"]) == ((), 1, True)


async def test_a_permission_asked_and_refused_again_in_silence_is_said_once(rig: Rig) -> None:
    after = await refuse_the_edit(rig)
    rig.stream(after, "  ")
    after = await refuse(
        rig, "Edit", {"file_path": "/Users/bmf/notes.txt"}, "May I use Edit on notes.txt? Say yes to allow it."
    )
    rig.brain.end()
    await rig.turned()
    assert acknowledgements(rig) == ["I did not use Edit on notes.txt, so that is not done."]
    [turn] = turns(rig.recorded)
    assert turn.counts["refused"] == 2


async def test_a_refused_command_is_named_by_its_opening_words(rig: Rig) -> None:
    await rig.say("build it")
    exchange, _ = rig.request()
    rig.stream(exchange, "On it.")
    await refuse(
        rig,
        "Bash",
        {"command": "make build && " * 40 + "rm -rf ~/x"},
        f"May I use Bash to run {'make build && ' * 40}rm -rf ~/x? Say yes to allow it.",
    )
    rig.brain.end()
    await rig.turned()
    assert acknowledgements(rig) == [
        "I did not use Bash to run make build && make build && and so on, so that is not done."
    ]


async def test_a_refusal_of_a_question_never_heard_to_its_end_is_not_said(rig: Rig) -> None:
    rig.out.holding = True
    await rig.say("make the notes say hello")
    exchange, _ = rig.request()
    rig.stream(exchange, "I'll write it.")
    asked = rig.brain.permit("Edit", {"file_path": "/Users/bmf/notes.txt"})
    await rig.until(lambda: "May I use Edit on notes.txt? Say yes to allow it." in rig.out.said())
    asked.settle(Deny(UNANSWERED))
    rig.brain.end()
    await rig.turned()
    assert acknowledgements(rig) == []
    [turn] = turns(rig.recorded)
    assert (turn.facts["refusals"], turn.counts["refused"]) == ((), 0)


async def test_a_permission_held_after_the_user_spoke_over_its_turn_is_refused_and_never_asked(rig: Rig) -> None:
    await rig.say("make the notes say hello")
    exchange, _ = rig.request()
    rig.stream(exchange, "I'll write it.")
    await rig.until(lambda: "I'll write it." in rig.out.said())
    await rig.interrupt()
    asked = rig.brain.permit("Write", {"file_path": "/Users/bmf/notes.txt"})
    assert (await asked.decided()) == Deny(BARGED_IN)
    assert rig.out.said() == ["I'll write it."]
    rig.brain.end()


async def test_words_said_before_a_permission_is_asked_are_a_turn_of_their_own_and_never_part_of_its_answer(
    rig: Rig,
) -> None:
    await rig.say("make the notes say hello")
    # Said before the turn's first request left: it waits as the next turn.
    await rig.barge_in("also check the logs")
    await rig.drain()
    exchange, _ = rig.request()
    rig.stream(exchange, "I'll write it.")
    asked = rig.brain.permit("Write", {"file_path": "/Users/bmf/notes.txt"})
    await rig.until(lambda: "May I use Write on notes.txt? Say yes to allow it." in rig.out.said())
    await rig.barge_in("yes")
    await rig.until(lambda: not asked.open)
    assert (await asked.decided()) == Allow()
    rig.brain.end()
    await rig.until(lambda: len(rig.brain.asked) == 2)
    assert rig.brain.asked == [heard("make the notes say hello"), heard("also check the logs")]


async def test_a_permission_to_run_a_command_is_asked_with_the_command_it_would_run(rig: Rig) -> None:
    await rig.say("clean up the old branches")
    exchange, _ = rig.request()
    rig.stream(exchange, "On it.")
    rig.brain.permit("Bash", {"command": "git branch -D old", "description": "Delete the old branch"})
    await rig.until(lambda: "May I use Bash to run git branch -D old? Say yes to allow it." in rig.out.said())
    rig.brain.end()


async def test_a_command_is_asked_whole_however_long_and_a_fetch_with_its_address(rig: Rig) -> None:
    command = "make build && " * 40 + "rm -rf ~/x"
    await rig.say("build it")
    exchange, _ = rig.request()
    rig.stream(exchange, "On it.")
    run = rig.brain.permit("Bash", {"command": command})
    await rig.until(lambda: f"May I use Bash to run {command}? Say yes to allow it." in rig.out.said())
    run.settle(Deny("no"))
    rig.brain.permit("WebFetch", {"url": "https://example.com/x", "prompt": "read it"})
    await rig.until(lambda: "May I use WebFetch on https://example.com/x? Say yes to allow it." in rig.out.said())
    rig.brain.end()


async def test_a_yes_said_before_the_question_has_played_allows_nothing_and_the_brain_is_told_it_went_unheard(
    rig: Rig,
) -> None:
    question = "May I use Bash to run rm -rf build? Say yes to allow it."
    rig.out.holding = True
    await rig.say("clear out the build directory")
    exchange, _ = rig.request()
    rig.stream(exchange, "I'll clear out the build directory.")
    rig.calls(exchange, ("c1", "Bash"))
    asked = rig.brain.permit("Bash", {"command": "rm -rf build"})
    await rig.until(lambda: question in rig.out.said())
    # Said over what is still playing: the question was never heard to its end, so nothing waits on the user's words.
    rig.out.playing = Bookmark((Own("I'll clear out the build directory."), Own(question)), 0)
    await rig.interrupt()
    assert (await asked.decided()) == Deny(BARGED_IN)
    await rig.worker.queue_frame(UserWords("yeah"))
    rig.brain.end()
    await rig.until(lambda: len(rig.brain.asked) == 2)
    over = f'[hands] The user spoke over you, and nothing more was said aloud. They did not hear: "I\'ll clear out the build directory. {question}".'
    assert rig.brain.asked == [heard("clear out the build directory"), f"{heard('yeah')}\n\n{over}"]
    rig.brain.end()


async def test_permissions_held_at_once_are_asked_one_at_a_time_and_each_answer_goes_to_the_one_heard(rig: Rig) -> None:
    await rig.say("build both")
    exchange, _ = rig.request()
    rig.stream(exchange, "Both, then.")
    first = rig.brain.permit("Bash", {"command": "make a"})
    second = rig.brain.permit("Bash", {"command": "make b"})
    await rig.until(lambda: "May I use Bash to run make a? Say yes to allow it." in rig.out.said())
    await rig.drain()
    assert "May I use Bash to run make b? Say yes to allow it." not in rig.out.said()
    await rig.barge_in("yes")
    await rig.until(lambda: "May I use Bash to run make b? Say yes to allow it." in rig.out.said())
    assert (await first.decided()) == Allow()
    assert second.open
    await rig.barge_in("not that one")
    await rig.until(lambda: not second.open)
    assert isinstance((await second.decided()), Deny)
    rig.brain.end()


async def test_a_permission_settled_before_its_turn_came_to_be_said_is_never_asked(rig: Rig) -> None:
    await rig.say("make the notes say hello")
    exchange, _ = rig.request()
    rig.stream(exchange, "I'll write it.")
    rig.brain.permit("Write", {"file_path": "/Users/bmf/notes.txt"}).settle(Deny(UNANSWERED))
    rig.stream(exchange, " Or not.")
    await rig.until(lambda: " Or not." in rig.out.said())
    assert rig.out.said() == ["I'll write it.", " Or not."]
    rig.brain.end()


async def test_a_permission_held_for_a_turn_the_stage_no_longer_asks_is_refused(rig: Rig) -> None:
    await rig.say("make the notes say hello")
    teller = rig.brain.tellers[-1]
    rig.brain.end()
    await rig.turned()
    asked = rig.brain.holding("Write", {"file_path": "/Users/bmf/notes.txt"})
    teller(asked)
    assert (await asked.decided()) == Deny(NOBODY)


def acknowledgements(rig: Rig) -> list[str]:
    """What hands said of the turns as its own lines: never the brain's words, and kept out of the context."""
    return [frame.text for frame in rig.out.frames if isinstance(frame, TTSSpeakFrame) and not frame.append_to_context]


async def test_a_users_turn_whose_call_runs_on_with_nothing_said_is_acknowledged_before_its_answer(rig: Rig) -> None:
    rig.at(1000.0)
    await rig.release()
    await rig.say("find out why the build broke")
    first, _ = rig.request()
    rig.at(1001.0)
    rig.calls(first, ("t1", "Bash"))
    # The call runs past the pause, to 1003.0, and nothing of the turn has been said.
    await rig.elapse()
    await rig.until(lambda: acknowledgements(rig) == ["One moment."])
    second, _ = rig.request(answering("Bash", {"output": "error"}))
    rig.stream(second, "The build broke on a missing import.")
    rig.brain.end()
    await rig.turned()
    # Said as a sentence of its own ahead of the answer, which is the brain's alone.
    assert rig.out.said() == ["One moment.", "The build broke on a missing import."]
    assert rig.out.shape()[:4] == [
        "LLMFullResponseStartFrame",
        "LLMFullResponseEndFrame",
        "LineFrame",
        "LLMFullResponseStartFrame",
    ]
    [turn] = turns(rig.recorded)
    assert (turn.facts["asides"], turn.facts["text"]) == (
        (("One moment.", 3000.0),),
        "The build broke on a missing import.",
    )


async def test_an_audition_in_progress_needs_no_acknowledgement_between_samples(rig: Rig) -> None:
    await rig.say("let me hear the available voices")
    first, _ = rig.request()
    rig.calls(first, ("t1", "mcp__hands__hear_voices"))
    with rig.call_spans.running("t1"):
        sample = rig.call_spans.reply_address().on_speech
        assert sample is not None
        sample()
    await rig.elapse()
    second, _ = rig.request(answering("mcp__hands__hear_voices", {"heard": ["mary"]}))
    rig.stream(second, "Which one?")
    rig.brain.end()
    await rig.turned()
    assert rig.out.said() == ["Which one?"]


async def test_a_turn_whose_answer_was_said_before_its_time_is_not_acknowledged(rig: Rig) -> None:
    await rig.say("what is api doing?")
    first, _ = rig.request()
    rig.calls(first, ("t1", "mcp__hands__read_session"))
    second, _ = rig.request(answering("mcp__hands__read_session", {"steps": []}))
    rig.stream(second, "api is running its tests.")
    await rig.until(lambda: rig.out.said() == ["api is running its tests."])
    await rig.elapse()
    rig.brain.end()
    await rig.turned()
    assert acknowledgements(rig) == []
    [turn] = turns(rig.recorded)
    assert turn.facts["asides"] == ()


async def test_a_turn_that_said_what_it_would_do_before_its_call_is_not_acknowledged(rig: Rig) -> None:
    await rig.say("find out why the build broke")
    first, _ = rig.request()
    rig.stream(first, "Let me look at the build log.")
    rig.calls(first, ("t1", "Bash"))
    await rig.elapse()
    rig.brain.end()
    await rig.turned()
    assert rig.out.said() == ["Let me look at the build log."]


async def test_a_turn_hands_narrates_is_never_acknowledged_since_nobody_waits_on_it(rig: Rig) -> None:
    await rig.worker.queue_frame(
        Narrated(
            "[hands] The Claude Code session api finished a turn.",
            "api finished a turn, and I could not tell it.",
            SessionId("api"),
            (),
        )
    )
    await rig.until(lambda: len(rig.brain.asked) == 1)
    first, _ = rig.request()
    rig.calls(first, ("t1", "mcp__hands__read_session"))
    await rig.elapse()
    rig.brain.end()
    await rig.turned()
    assert acknowledgements(rig) == []


async def test_a_turn_is_acknowledged_once_however_many_calls_run_on_and_the_next_differently(rig: Rig) -> None:
    for asked in ("find out why the build broke", "and the tests?"):
        await rig.say(asked)
        first, _ = rig.request()
        rig.calls(first, ("t1", "Bash"), ("t2", "Grep"))
        await rig.elapse()
        rig.brain.end()
        await rig.until(lambda: len(turns(rig.recorded)) == len(rig.brain.asked))
    assert acknowledgements(rig) == ["One moment.", "On it."]


async def test_words_said_while_a_call_runs_with_nothing_to_hear_stop_nothing_and_are_answered_at_once(
    rig: Rig,
) -> None:
    rig.at(1000.0)
    await rig.say("find out why the build broke")
    first, _ = rig.request()
    rig.stream(first, "Let me look at the build log.")
    rig.calls(first, ("t1", "Bash"))
    # Everything said has played, and the call runs: the user adds to what they asked.
    await rig.interrupt()
    rig.at(1004.0)
    await rig.release()
    rig.at(1005.0)
    await rig.stop()
    await rig.worker.queue_frame(UserWords("and check the tests too"))
    await rig.until(lambda: "Got it. I'll come to that when this is done." in rig.out.said())
    # The turn goes on being said, and is acknowledged no more: the user has heard hands answer them.
    second, _ = rig.request(answering("Bash", {"output": "error"}))
    rig.stream(second, "The build broke on a missing import.")
    await rig.until(lambda: "\n\nThe build broke on a missing import." in rig.out.said())
    rig.brain.end()
    await rig.until(lambda: len(rig.brain.asked) == 2)
    assert acknowledgements(rig) == ["Got it. I'll come to that when this is done."]
    [turn] = turns(rig.recorded)
    # Timed from the end of the words, the release, as the turn's own wait is.
    assert (turn.facts["interrupted"], turn.counts["barge_ins"], turn.facts["asides"]) == (
        False,
        1,
        (("Got it. I'll come to that when this is done.", 1000.0),),
    )
    # The words are the next turn, with no note: nothing was spoken over.
    assert rig.brain.asked[1] == heard("and check the tests too")
    rig.brain.end()


async def test_each_utterance_waiting_behind_a_turn_is_answered_and_differently(rig: Rig) -> None:
    await rig.say("find out why the build broke")
    first, _ = rig.request()
    rig.calls(first, ("t1", "Bash"))
    await rig.barge_in("and the tests")
    await rig.until(lambda: len(acknowledgements(rig)) == 1)
    # Said over hands' own answer, which is no word of the brain's: no barge-in, and answered again.
    rig.out.holding = True
    await rig.barge_in("and the lint")
    await rig.until(lambda: len(acknowledgements(rig)) == 2)
    assert acknowledgements(rig) == [
        "Got it. I'll come to that when this is done.",
        "Heard you. That's next, once this finishes.",
    ]
    rig.brain.end()
    await rig.until(lambda: len(rig.brain.asked) == 2)
    [turn] = turns(rig.recorded)
    assert turn.facts["interrupted"] is False
    # Asked as one turn, as all the words waiting are.
    assert rig.brain.asked[1] == heard("and the tests\n\nand the lint")
    rig.brain.end()


async def test_words_said_while_the_brains_words_still_play_are_a_barge_in_and_unanswered(rig: Rig) -> None:
    rig.out.holding = True
    await rig.say("find out why the build broke")
    first, _ = rig.request()
    rig.stream(first, "Let me look at the build log.")
    rig.calls(first, ("t1", "Bash"))
    await rig.barge_in("and the tests")
    await rig.drain()
    rig.brain.end()
    await rig.until(lambda: len(rig.brain.asked) == 2)
    assert acknowledgements(rig) == []
    [turn] = turns(rig.recorded)
    assert turn.facts["interrupted"] is True
    rig.brain.end()


async def test_words_said_while_a_text_block_streams_are_a_barge_in(rig: Rig) -> None:
    await rig.say("find out why the build broke")
    first, _ = rig.request()
    rig.stream(first, "Let me look")
    await rig.interrupt()
    rig.brain.end()
    await rig.turned()
    [turn] = turns(rig.recorded)
    assert turn.facts["interrupted"] is True


async def test_a_text_blocks_last_sentence_is_said_as_it_closes_and_a_barge_in_after_loses_none_of_it(rig: Rig) -> None:
    await rig.say("find out why the build broke")
    first, _ = rig.request()
    rig.stream(first, "Let me look.")
    rig.close(first)
    # The reply ends at the block's end, so what TTS holds of it is said now, ahead of the call it makes.
    await rig.until(lambda: rig.out.shape()[-2:] == ["LLMFullResponseEndFrame", "LLMFullResponseStartFrame"])
    assert rig.out.said() == ["Let me look."]
    rig.calls(first, ("t1", "Bash"))
    await rig.interrupt()
    await rig.stop()
    rig.brain.end()
    await rig.turned()
    [turn] = turns(rig.recorded)
    assert (turn.facts["interrupted"], turn.counts["barge_ins"], turn.facts["text"]) == (False, 1, "Let me look.")


async def test_words_that_arrive_while_a_text_block_streams_are_answered_after_it(rig: Rig) -> None:
    await rig.say("find out why the build broke")
    first, _ = rig.request()
    rig.calls(first, ("t1", "Bash"))
    # Cut in while nothing was to be heard; the call came back while the user spoke, and the brain speaks once they stop.
    await rig.interrupt()
    second, _ = rig.request(answering("Bash", {"output": "error"}))
    rig.stream(second, "Let me ch")
    await rig.stop()
    await rig.worker.queue_frame(UserWords("and the tests"))
    await rig.until(lambda: "Let me ch" in rig.out.said())
    await rig.drain()
    assert "Got it. I'll come to that when this is done." not in rig.out.said()
    rig.stream(second, "eck the file.")
    rig.close(second)
    await rig.until(lambda: "Got it. I'll come to that when this is done." in rig.out.said())
    assert rig.out.said()[-3:] == ["Let me ch", "eck the file.", "Got it. I'll come to that when this is done."]
    rig.brain.end()


async def test_what_a_turn_says_while_the_user_speaks_over_its_silence_waits_for_them_and_it_is_not_acknowledged(
    rig: Rig,
) -> None:
    rig.at(1000.0)
    await rig.say("find out why the build broke")
    first, _ = rig.request()
    rig.calls(first, ("t1", "Bash"))
    # The user speaks over the call's silence: no barge-in, and the floor is theirs until their turn stops. The pause before
    # an acknowledgement runs out while they speak, and the call comes back with the answer.
    await rig.interrupt()
    await rig.elapse()
    second, _ = rig.request(answering("Bash", {"output": "error"}))
    rig.at(1003.0)
    rig.stream(second, "The build broke on a missing import.")
    rig.close(second)
    await rig.drain()
    assert rig.out.said() == []
    rig.at(1004.0)
    await rig.stop()
    await rig.until(lambda: rig.out.said() == ["The build broke on a missing import."])
    rig.brain.end()
    await rig.turned()
    # A turn the user spoke in is answered, never acknowledged: they said nothing here, so nothing of hands' own is said.
    assert acknowledgements(rig) == []
    [turn] = turns(rig.recorded)
    assert (turn.facts["interrupted"], turn.counts["barge_ins"], turn.facts["asides"]) == (False, 1, ())
    # The user waited until the first word reached hands: the time they spent speaking after it is their own.
    assert turn.facts["waited_ms"] == 3000.0


async def test_words_said_over_a_tellings_silence_are_the_next_turn_and_not_answered_in_it(rig: Rig) -> None:
    await rig.worker.queue_frame(
        Narrated(
            "[hands] api finished a turn.",
            "api finished a turn, and I could not tell it.",
            SessionId("api"),
            (unasked(),),
        )
    )
    await rig.until(lambda: rig.brain.asked == ["[hands] api finished a turn."])
    first, _ = rig.request()
    rig.calls(first, ("t1", "mcp__hands__read_session"))
    await rig.barge_in("what about web?")
    await rig.drain()
    second, _ = rig.request(answering("mcp__hands__read_session", {"steps": []}))
    rig.stream(second, "api opened pull request 68.")
    rig.brain.end()
    await rig.until(lambda: len(rig.brain.asked) == 2)
    # Nothing but the telling is said in it: an answer there would be heard as the telling's own.
    assert acknowledgements(rig) == []
    assert rig.out.uttering == ["Uttering", "Resumed", "api opened pull request 68.", "Uttered"]
    assert rig.brain.asked[1] == heard("what about web?")
    rig.brain.end()


async def test_an_answer_waiting_behind_a_block_the_turn_ends_in_is_said(rig: Rig) -> None:
    await rig.say("tell me about lighthouses")
    first, _ = rig.request()
    rig.calls(first, ("t1", "Bash"))
    await rig.interrupt()
    await rig.stop()
    second, _ = rig.request(answering("Bash", {"output": "ok"}))
    rig.stream(second, "Lighthouses stand ")
    await rig.worker.queue_frame(UserWords("and the tests"))
    await rig.drain()
    assert "Got it. I'll come to that when this is done." not in rig.out.said()
    # The API breaks the reply past its retry, and the turn ends with the block open.
    rig.brain.end(BrainAnswered("p1", StopFailed("server_error", "API Error: Connection lost mid-response.")))
    await rig.until(lambda: "Got it. I'll come to that when this is done." in rig.out.said())
    await rig.turned()
    [turn] = turns(rig.recorded)
    assert turn.facts["asides"] == (("Got it. I'll come to that when this is done.", 0.0),)
    rig.brain.end()


async def test_a_question_asked_after_the_interruption_is_not_answered_by_its_words(rig: Rig) -> None:
    await rig.say("clean up the old branches")
    first, _ = rig.request()
    rig.calls(first, ("c1", "Bash"))
    # The user speaks while the call runs, and nothing was to be heard: no barge-in.
    await rig.interrupt()
    # The brain asks while they speak: the question waits for them to stop, then plays to its end before their words arrive.
    asked = rig.brain.permit("Bash", {"command": "git branch -D old"})
    question = "May I use Bash to run git branch -D old? Say yes to allow it."
    await rig.drain()
    assert question not in rig.out.said()
    await rig.stop()
    await rig.until(lambda: question in rig.out.said())
    await rig.worker.queue_frame(UserWords("and the stale tags"))
    await rig.drain()
    # Not its answer: it is still open, and the words wait as the next turn. Hands' answer to them waits on the question
    # the user heard last (docs/barge-in.md, the accepted windows).
    assert asked.open
    assert "Got it. I'll come to that when this is done." not in rig.out.said()
    await rig.barge_in("yes")
    await rig.until(lambda: not asked.open)
    assert (await asked.decided()) == Allow()
    await rig.until(lambda: "Got it. I'll come to that when this is done." in rig.out.said())
    rig.brain.end()
    await rig.until(lambda: len(rig.brain.asked) == 2)
    assert rig.brain.asked[1] == heard("and the stale tags")
    rig.brain.end()


async def test_a_departed_calls_permission_is_declined_and_the_desk_can_ask_next(rig: Rig) -> None:
    call = ClientCall("Mac", "call A")
    rig.floor.go("phone", call)
    await rig.worker.queue_frame(UserWords("build the project", call))
    await rig.until(lambda: bool(rig.brain.asked))
    exchange, _ = rig.request()
    rig.calls(exchange, ("c1", "Bash"))
    held = rig.brain.permit("Bash", {"command": "make a"})
    await rig.until(lambda: "May I use Bash to run make a? Say yes to allow it." in rig.out.said())
    rig.floor.go("desk")
    assert await held.decided() == Deny("the call that requested this permission has ended")
    rig.brain.end()
    await rig.say("what is waiting?")
    assert "what is waiting?" in rig.brain.asked[-1]
    rig.brain.end()


async def test_a_permission_question_that_did_not_play_is_denied_while_the_call_remains_connected(rig: Rig) -> None:
    call = ClientCall("phone", "connected")
    rig.floor.go("phone", call)
    rig.out.plays_lines = False
    await rig.worker.queue_frame(UserWords("build the project", call))
    await rig.until(lambda: bool(rig.brain.asked))
    exchange, _ = rig.request()
    rig.calls(exchange, ("c1", "Bash"))
    held = rig.brain.permit("Bash", {"command": "make a"})
    await rig.until(lambda: not held.open)
    assert await held.decided() == Deny("the permission question did not play on the originating call")
    rig.brain.end()


async def test_a_desk_permission_with_no_playback_is_denied_and_yes_starts_a_new_turn(rig: Rig) -> None:
    rig.out.plays_lines = False
    await rig.say("build the project")
    exchange, _ = rig.request()
    rig.calls(exchange, ("c1", "Bash"))
    held = rig.brain.permit("Bash", {"command": "make a"})
    await rig.until(lambda: not held.open)
    assert await held.decided() == Deny("the permission question did not play")
    rig.brain.end()
    await rig.say("yes")
    assert rig.brain.asked[-1] == heard("yes")
    rig.brain.end()


async def test_a_yes_after_desk_playback_checks_the_receipt_before_the_cut_can_deny(rig: Rig) -> None:
    rig.out.holding = True
    await rig.say("build the project")
    exchange, _ = rig.request()
    rig.calls(exchange, ("c1", "Bash"))
    held = rig.brain.permit("Bash", {"command": "make a"})

    def question() -> LineFrame | None:
        return next((frame for frame in rig.out.frames if isinstance(frame, LineFrame) and "May I use Bash" in frame.text), None)

    await rig.until(lambda: question() is not None)
    frame = question()
    assert frame is not None and frame.receipt is not None
    end = rig.clock.now() + 0.02
    frame.receipt.desk_played = lambda: rig.clock.now() >= end
    rig.clock.advance_to(end)
    # The pending marker and the ordinary confirmation callback have not run.
    assert not frame.receipt.played
    await rig.barge_in("yes")
    assert await held.decided() == Allow()
    assert len(rig.brain.asked) == 1
    rig.brain.end()


async def test_another_calls_yes_cannot_answer_a_held_permission(rig: Rig) -> None:
    first, second = ClientCall("Mac", "call A"), ClientCall("phone", "call B")
    rig.floor.go("phone", first)
    await rig.worker.queue_frame(UserWords("build the project", first))
    await rig.until(lambda: bool(rig.brain.asked))
    exchange, _ = rig.request()
    rig.calls(exchange, ("c1", "Bash"))
    held = rig.brain.permit("Bash", {"command": "make a"})
    await rig.until(lambda: "May I use Bash to run make a? Say yes to allow it." in rig.out.said())
    await rig.interrupt()
    await rig.stop()
    await rig.worker.queue_frame(UserWords("yes", second))
    await rig.drain()
    assert held.open
    await rig.worker.queue_frame(UserWords("yes", first))
    await rig.until(lambda: not held.open)
    assert await held.decided() == Allow()
    rig.brain.end()


async def test_a_question_queued_behind_one_heard_does_not_make_its_answer_a_barge_in(rig: Rig) -> None:
    await rig.say("build both")
    exchange, _ = rig.request()
    rig.calls(exchange, ("c1", "Bash"), ("c2", "Bash"))
    first = rig.brain.permit("Bash", {"command": "make a"})
    second = rig.brain.permit("Bash", {"command": "make b"})
    await rig.until(lambda: "May I use Bash to run make a? Say yes to allow it." in rig.out.said())
    await rig.barge_in("yes")
    await rig.until(lambda: not first.open)
    assert (await first.decided()) == Allow()
    assert second.open
    rig.brain.end()


async def test_a_reply_broken_in_a_call_block_runs_no_call(rig: Rig) -> None:
    await rig.say("what is api doing?")
    first, _ = rig.request()
    rig.stage.hear(
        Heard(first, BlockStarted(0, {"type": "tool_use", "id": "t1", "name": "mcp__hands__read_session", "input": {}}))
    )
    # Broken before the block was whole, and asked again without a stream.
    retry, _ = rig.request({"stream": False, "messages": [{"role": "user", "content": "hi"}]})
    rig.stream(retry, "api is idle.")
    rig.brain.end()
    await rig.turned()
    [turn] = turns(rig.recorded)
    assert (
        turn.counts["tools"],
        [entry for entry in rig.recorded if isinstance(entry, WideEvent) and entry.event == "tool.call"],
    ) == (0, [])
    assert ACKNOWLEDGE_SECONDS not in rig.clock.begun


async def test_a_retry_that_opens_with_a_call_ends_the_text_the_broken_reply_left_streaming(rig: Rig) -> None:
    await rig.say("what is api doing?")
    first, _ = rig.request()
    rig.stream(first, "Let me look.")
    retry, _ = rig.request({"stream": False, "messages": [{"role": "user", "content": "hi"}]})
    rig.calls(retry, ("t1", "mcp__hands__read_session"))
    # Ended ahead of the call: the reply's end says what TTS held of it.
    await rig.until(lambda: rig.out.shape()[-2:] == ["LLMFullResponseEndFrame", "LLMFullResponseStartFrame"])
    await rig.interrupt()
    await rig.stop()
    rig.brain.end()
    await rig.turned()
    [turn] = turns(rig.recorded)
    assert turn.facts["interrupted"] is False


async def test_tool_work_of_short_calls_that_runs_on_with_nothing_said_is_acknowledged(rig: Rig) -> None:
    await rig.say("find out why the build broke")
    first, _ = rig.request()
    rig.calls(first, ("t1", "Grep"))
    # Each call comes straight back, and the model goes on to the next: the work runs on, unheard.
    second, _ = rig.request(answering("Grep", {"matches": []}))
    rig.calls(second, ("t2", "Read"))
    await rig.elapse()
    await rig.until(lambda: acknowledgements(rig) == ["One moment."])
    rig.brain.end()


async def test_a_turn_that_ends_while_its_acknowledgement_still_plays_tells_it(rig: Rig) -> None:
    rig.at(1000.0)
    rig.out.holding = True
    await rig.say("find out why the build broke")
    first, _ = rig.request()
    rig.calls(first, ("t1", "Bash"))
    # The call runs past the pause, to 1002.0.
    await rig.elapse()
    second, _ = rig.request(answering("Bash", {"output": "error"}))
    rig.stream(second, "A missing import.")
    rig.brain.end()
    await rig.turned()
    [turn] = turns(rig.recorded)
    assert turn.facts["asides"] == (("One moment.", 2000.0),)


# What the next turn carries of a turn stopped before Claude Code held any of its reply.
UNKEPT = "your history does not hold"


def turn_of(rig: Rig) -> str:
    """The turn the stage has in flight, as the phone's page is shown it."""
    match rig.stage.work():
        case Working(turn=turn):
            return turn
        case idle:
            raise AssertionError(f"no turn in flight: {idle}")


async def test_the_work_shown_is_the_call_the_turn_runs_with_its_input_until_its_result_leaves(rig: Rig) -> None:
    assert rig.stage.work() == Idle()
    await rig.say("wait thirty seconds")
    match rig.stage.work():
        case Working(calls=()):
            pass
        case other:
            raise AssertionError(f"a turn the model is still replying to runs no call: {other}")
    exchange, _ = rig.request()
    rig.call(exchange, "t1", "Bash", '{"command": "sl', 'eep 30"}')
    rig.call(exchange, "t2", "mcp__hands__read_session", '{"session": "api"}')
    match rig.stage.work():
        case Working(
            calls=(
                Running(tool="Bash", input={"command": "sleep 30"}),
                Running(tool="read_session", input={"session": "api"}),
            )
        ):
            pass
        case other:
            raise AssertionError(f"each call is shown by the name the user knows, with its input: {other}")
    # The request carrying a result is the end of that call's run: only the other runs on.
    rig.request(answering("Bash", {"output": ""}, "t1"))
    match rig.stage.work():
        case Working(calls=(Running(tool="read_session"),)):
            pass
        case other:
            raise AssertionError(f"a call whose result left is not running: {other}")
    rig.brain.end()
    await rig.until(lambda: rig.stage.work() == Idle())


async def test_a_call_whose_input_is_not_json_is_shown_as_unreadable_never_as_an_input(rig: Rig) -> None:
    await rig.say("run it")
    exchange, _ = rig.request()
    rig.call(exchange, "t1", "Bash", '{"command": ')
    match rig.stage.work():
        case Working(calls=(Running(tool="Bash", input=Unreadable(reason=reason)),)):
            assert "Bash" in reason
        case other:
            raise AssertionError(f"an input the wire cannot read is said to be unreadable: {other}")
    rig.brain.end()


async def test_a_stop_of_the_turn_shown_ends_it_as_the_user_asked_and_never_as_a_failure(rig: Rig) -> None:
    await rig.say("wait thirty seconds")
    exchange, _ = rig.request()
    rig.call(exchange, "t1", "Bash", '{"command": "sleep 30"}')
    assert rig.stage.stop(turn_of(rig)) == Stopping()
    assert rig.brain.interrupts == 1
    # Stopped mid-call, as Escape stops it: a turn that acted and said nothing of it, which the user asked for.
    rig.brain.end(BrainStopped())
    await rig.turned()
    [turn] = turns(rig.recorded)
    assert (turn.facts["stopped"], turn.facts["held_reply"], turn.facts["failed"], turn.outcome, rig.errors) == (
        True,
        True,
        None,
        "ok",
        [],
    )
    # Claude Code held the call's block, so its history keeps the turn: the next carries nothing of it.
    await rig.say("never mind")
    assert rig.brain.asked[-1].startswith("never mind")
    assert UNKEPT not in rig.brain.asked[-1]
    rig.brain.end()


async def test_the_brain_s_running_call_is_shown_with_its_input_and_its_stop_ends_the_turn_to_idle_and_the_next_is_answered(
    rig: Rig,
) -> None:
    assert rig.stage.work() == Idle()
    await rig.say("wait a while")
    exchange, _ = rig.request()
    rig.call(exchange, "t1", "Bash", '{"command": "sleep 120"}')
    work = rig.stage.work()
    assert isinstance(work, Working)
    [call] = work.calls
    assert isinstance(call, Running)
    assert (call.tool, call.input) == ("Bash", {"command": "sleep 120"})
    assert rig.stage.stop(work.turn) == Stopping()
    # The stop reached the brain, which is what ends the turn; the test ends it as the brain would.
    assert rig.brain.interrupts == 1
    rig.brain.end(BrainStopped())
    await rig.turned()
    assert rig.stage.work() == Idle()
    await rig.say("say hello")
    answering, _ = rig.request()
    rig.stream(answering, "Hello.")
    rig.brain.end()
    await rig.until(lambda: "Hello." in "".join(rig.out.said()))


async def test_a_turn_stopped_before_any_of_its_reply_was_held_is_told_the_brain_with_the_next(rig: Rig) -> None:
    await rig.say("write me a long story")
    exchange, _ = rig.request()
    # Text streaming: no block of the reply has ended, so Claude Code holds none of it, and Escape gives the prompt back.
    rig.stream(exchange, "Once upon")
    assert rig.stage.stop(turn_of(rig)) == Stopping()
    rig.brain.end(BrainStopped())
    await rig.turned()
    [turn] = turns(rig.recorded)
    assert (turn.facts["stopped"], turn.facts["held_reply"]) == (True, False)
    await rig.say("something shorter")
    assert rig.brain.asked[-1].startswith("something shorter")
    assert (
        f'{UNKEPT} what the user asked in it: "write me a long story". The user heard you say "Once upon" before they stopped it.'
        in rig.brain.asked[-1]
    )
    rig.brain.end()


async def test_turns_stopped_one_after_another_before_any_reply_tell_the_last_by_its_words_alone(rig: Rig) -> None:
    for words in ("write me a long story", "something shorter"):
        await rig.say(words)
        rig.request()
        assert rig.stage.stop(turn_of(rig)) == Stopping()
        rig.brain.end(BrainStopped())
        await rig.until(lambda: rig.stage.work() == Idle())
    # What the user could see as they asked, typed beside each turn's words: the same screen for every turn here.
    seen = rig.brain.asked[0].removeprefix("write me a long story\n\n")
    assert seen
    assert seen != rig.brain.asked[0]
    await rig.say("just a poem")
    told = rig.brain.asked[-1]
    # The stopped turn is told by its words, never by the screen typed beside them, which this turn says once, nor by the
    # note it was typed with, of the turn before it, which the user's stop left behind.
    assert (told.count(seen), told.count(UNKEPT)) == (1, 1)
    assert f'{UNKEPT} what the user asked in it: "something shorter". Do not act' in told
    rig.brain.end()


async def test_a_telling_of_hands_stopped_before_any_reply_is_told_the_brain_as_hands_words_never_the_user_s(
    rig: Rig,
) -> None:
    await rig.worker.queue_frame(
        Narrated("[hands] api finished a turn.", "api finished a turn, and I could not tell it.", SessionId("api"), ())
    )
    await rig.until(lambda: rig.brain.asked == ["[hands] api finished a turn."])
    rig.stream(rig.request()[0], "api opened")
    assert rig.stage.stop(turn_of(rig)) == Stopping()
    rig.brain.end(BrainStopped())
    await rig.until(lambda: rig.stage.work() == Idle())
    await rig.say("what happened")
    assert f'{UNKEPT} what hands told you in it: "[hands] api finished a turn."' in rig.brain.asked[-1]
    rig.brain.end()


async def test_a_stop_of_a_turn_that_has_ended_or_of_no_turn_stops_nothing(rig: Rig) -> None:
    assert rig.stage.stop("any") == NotWorking()
    await rig.say("hello")
    shown = turn_of(rig)
    rig.brain.end()
    await rig.turned()
    await rig.say("and again")
    # The turn shown has ended, and the brain is on another: that one goes on.
    assert rig.stage.stop(shown) == AlreadyEnded()
    assert rig.brain.interrupts == 0
    rig.brain.end()


async def test_a_turn_claude_code_opened_itself_before_the_users_turn_was_told_is_spoken_as_its_own_each_ending_on_its_own(
    rig: Rig,
) -> None:
    await rig.say("run the tests")
    asked, _ = rig.request()
    rig.stream(asked, "Running them in the background.")
    # The brain's `ClaudeTurns` says Claude Code now runs a turn it opened for the task's result, before the user's
    # turn's Stop was applied: [LAW:one-source-of-truth] the stage opens it from that, not from its own turn being over.
    notified = rig.brain.opens()
    told, _ = rig.request()
    rig.stream(told, "The tests passed.")
    rig.brain.end()
    await rig.turned()
    notified.ended.set_result(BrainAnswered(PromptId("n1"), None))
    await rig.turned(2)
    user, notice = turns(rig.recorded)
    assert [
        (event.facts["origin"], event.facts["opener"], event.facts["exchanges"], event.facts["text"])
        for event in (user, notice)
    ] == [
        ("awaited", "typed", (asked,), "Running them in the background."),
        ("unawaited", "notified", (told,), "The tests passed."),
    ]
    assert rig.out.said() == ["Running them in the background.", "The tests passed."]


async def test_hands_words_filed_into_a_turn_claude_code_opened_itself_are_answered_by_it_and_their_turn_says_which(
    rig: Rig,
) -> None:
    notified = rig.brain.opens()
    told, _ = rig.request()
    rig.stream(told, "The build finished.")
    await rig.say("and the tests?")
    # Claude Code delivered the words into the notification's turn: its next request answers them.
    rig.brain.running = rig.brain.answers = notified
    answering, _ = rig.request()
    rig.stream(answering, " The tests passed too.")
    notified.ended.set_result(BrainAnswered(PromptId("n1"), None))
    rig.brain.end()
    await rig.turned(2)
    events = {event.facts["origin"]: event for event in turns(rig.recorded)}
    asked, notice = events["awaited"], events["unawaited"]
    # [LAW:nothing-unseen] the user's turn says which turn said its answer; it is not failed for having no request of its own.
    assert (asked.facts["joined"], asked.facts["failed"], asked.facts["exchanges"], asked.facts["opener"]) == (
        notice.span_id,
        None,
        (),
        "notified",
    )
    assert notice.facts["exchanges"] == (told, answering)
    assert "The tests passed too." in "".join(rig.out.said())


async def test_a_turn_nobody_waited_on_leaves_what_the_next_turn_tells_the_brain_as_it_found_it(rig: Rig) -> None:
    rig.stage._untold = [("desk", "[hands] what the user did not hear")]
    notified = rig.brain.opens()
    told, _ = rig.request()
    rig.stream(told, "Half a")
    notified.ended.set_exception(RuntimeError("the brain exited"))
    await rig.turned()
    assert rig.stage._untold == [("desk", "[hands] what the user did not hear")]
    await rig.say("hello")
    assert rig.brain.asked[-1].endswith("[hands] what the user did not hear")


async def test_a_turn_nobody_waited_on_is_withheld_under_do_not_disturb_and_kept_on_its_event(rig: Rig) -> None:
    rig.attention.append(replace(rig.attention[-1], do_not_disturb="on"))
    notified = rig.brain.opens()
    told, _ = rig.request()
    rig.stream(told, "The build finished.")
    notified.ended.set_result(BrainAnswered(PromptId("n1"), None))
    await rig.turned()
    (event,) = turns(rig.recorded)
    assert (event.facts["withheld"], rig.out.said()) == ("The build finished.", [])


async def test_hands_words_filed_into_a_turn_withheld_under_do_not_disturb_are_answered_aloud_by_it(rig: Rig) -> None:
    rig.attention.append(replace(rig.attention[-1], do_not_disturb="on"))
    notified = rig.brain.opens()
    told, _ = rig.request()
    rig.stream(told, "The build finished.")
    await rig.say("and the tests?")
    # Filed into the notification's turn, which answers them now (`ClaudeTurn.awaited`): do not disturb holds none of its answer.
    notified.awaited = True
    rig.brain.running = rig.brain.answers = notified
    answering, _ = rig.request()
    rig.stream(answering, " The tests passed too.")
    notified.ended.set_result(BrainAnswered(PromptId("n1"), None))
    rig.brain.end()
    await rig.turned(2)
    notice = next(event for event in turns(rig.recorded) if event.facts["origin"] == "unawaited")
    assert notice.facts["withheld"] == "The build finished."
    assert "The tests passed too." in "".join(rig.out.said())
    assert "The build finished." not in "".join(rig.out.said())


async def test_a_turn_nobody_waited_on_that_fails_under_do_not_disturb_is_failed_on_its_event_and_never_spoken(
    rig: Rig,
) -> None:
    rig.attention.append(replace(rig.attention[-1], do_not_disturb="on"))
    notified = rig.brain.opens()
    told, _ = rig.request()
    rig.stream(told, "Half a")
    notified.ended.set_exception(RuntimeError("the brain exited"))
    await rig.turned()
    (event,) = turns(rig.recorded)
    assert (event.outcome, rig.errors) == ("failed", [])


async def test_hands_words_filed_into_a_turn_claude_code_opened_itself_and_left_waiting_are_answered_in_their_own_turn(
    rig: Rig,
) -> None:
    notified = rig.brain.opens()
    told, _ = rig.request()
    rig.stream(told, "The build finished.")
    await rig.say("and the tests?")
    rig.brain.running = rig.brain.answers = notified
    # The notification's telling finds the words still waiting: the brain moves the turn that answers them behind it.
    notified.ended.set_result(BrainAnswered(PromptId("n1"), None))
    behind = ClaudeTurn(frozenset(), TYPED, asyncio.get_running_loop().create_future(), awaited=True)
    rig.brain.running = rig.brain.answers = behind
    answer, _ = rig.request()
    rig.stream(answer, " The tests passed.")
    rig.brain.end()
    await rig.turned(2)
    events = {event.facts["origin"]: event for event in turns(rig.recorded)}
    # [LAW:one-source-of-truth] the brain says which turn answers them, so they are spoken as the user's, not as nobody's.
    assert set(events) == {"awaited", "unawaited"}
    assert (
        events["awaited"].facts["exchanges"],
        events["awaited"].facts["joined"],
        events["unawaited"].facts["exchanges"],
    ) == ((answer,), None, (told,))


async def test_a_turn_typed_behind_one_claude_code_opened_itself_starts_its_reply_only_once_that_one_has_ended(
    rig: Rig,
) -> None:
    await rig.say("and now?")
    notified = rig.brain.opens()
    told, _ = rig.request()
    rig.stream(told, "The build finished.")
    notified.ended.set_result(BrainAnswered(PromptId("n1"), None))
    await rig.turned()
    rig.brain.running = rig.brain.answers
    asked, _ = rig.request()
    rig.stream(asked, "Nothing else.")
    rig.brain.end()
    await rig.turned(2)
    replies = [shape for shape in rig.out.shape() if shape in ("LLMFullResponseStartFrame", "LLMFullResponseEndFrame")]
    # Each reply ends before the next starts: no two are open at once.
    assert all(a != b for a, b in itertools.pairwise(replies))
    assert replies[0] == "LLMFullResponseStartFrame"
    assert rig.out.said() == ["The build finished.", "Nothing else."]


async def test_the_work_shown_of_a_turn_claude_code_opened_itself_stops_that_turn(rig: Rig) -> None:
    notified = rig.brain.opens()
    told, _ = rig.request()
    rig.stream(told, "Working on it.")
    working = rig.stage.work()
    assert isinstance(working, Working)
    assert (rig.stage.stop(working.turn), rig.brain.stopped) == (Stopping(), [notified])
    notified.ended.set_result(BrainAnswered(PromptId("n1"), None))
    await rig.turned()


async def test_words_said_in_a_turn_withheld_under_do_not_disturb_are_answered(rig: Rig) -> None:
    rig.attention.append(replace(rig.attention[-1], do_not_disturb="on"))
    notified = rig.brain.opens()
    told, _ = rig.request()
    rig.stream(told, "The build finished.")
    await rig.say("what's happening?")
    notified.ended.set_result(BrainAnswered(PromptId("n1"), None))
    await rig.turned()
    # Do not disturb holds what hands would say unprompted, never its answer to the user's own words.
    (aside,) = rig.out.said()
    assert aside in ANSWERS
    rig.brain.end()
    await rig.turned(2)


async def test_a_barge_in_over_a_turn_withheld_under_do_not_disturb_stops_nothing_and_its_answer_to_hands_words_is_said(
    rig: Rig,
) -> None:
    rig.attention.append(replace(rig.attention[-1], do_not_disturb="on"))
    notified = rig.brain.opens()
    told, _ = rig.request()
    # A text block still streams, withheld: nothing of it is the user's to hear, so the user speaking barges in on none of it.
    rig.stream(told, "The build")
    await rig.interrupt()
    await rig.stop()
    await rig.say("and the tests?")
    notified.awaited = True
    rig.brain.running = rig.brain.answers = notified
    answering, _ = rig.request()
    rig.stream(answering, " The tests passed.")
    notified.ended.set_result(BrainAnswered(PromptId("n1"), None))
    rig.brain.end()
    await rig.turned(2)
    assert "The tests passed." in "".join(rig.out.said())


async def test_a_turn_nobody_waited_on_reads_do_not_disturb_once(rig: Rig, monkeypatch: pytest.MonkeyPatch) -> None:
    reads: list[None] = []
    real = stage.set_to

    async def counted(aloud: Any) -> Any:
        reads.append(None)
        return await real(aloud)

    monkeypatch.setattr(stage, "set_to", counted)
    rig.attention.append(replace(rig.attention[-1], do_not_disturb="on"))
    notified = rig.brain.opens()
    told, _ = rig.request()
    for word in ("The ", "build ", "finished ", "at ", "last."):
        rig.stream(told, word)
    notified.ended.set_result(BrainAnswered(PromptId("n1"), None))
    await rig.turned()
    assert len(reads) == 1


@pytest.mark.parametrize("wrapped", [False, True], ids=["tmux-pane", "fritter"])
async def test_confirming_the_readback_sends_one_prompt_and_one_receipt_to_its_caller(
    tmp_path: Path, wrapped: bool
) -> None:
    clock = VirtualClock()
    hub = Hub(tmp_path / "hub", clock)
    # The desk and studio hold the same session id and project name.
    desk = session_peer(tmp_path / "desk", clock)
    await desk.sessions.apply(Joined(desk.joined(FIRST, 1), "startup"))
    socket = tmp_path / "tmux"
    pane = FakePane("%1", 17, "build", pid=4001, screen=EMPTY_CLAUDE_PROMPT)
    terminals = FakeTerminals({socket: FakeServer(panes=[pane])})
    fritter = tmp_path / "fritter"
    fritters = FakeFritters({fritter: 4001})

    async def keyboards(pids: Sequence[int]) -> list[Keyboard]:
        assert list(pids) == [4001]
        return [Pane(socket, "%1", "build", 0)]

    def type_input(effect: Type[Input]) -> Awaitable[None]:
        return type_into(terminals, fritters, effect)

    read_keyboards: Callable[[Sequence[int]], Awaitable[list[Keyboard]]] = keyboards
    changed = asyncio.Event()
    sessions = new_sessions(clock=clock, typist=type_input, keyboards=read_keyboards, changed=changed.set)
    member = Membership(FIRST, 4001, Path("/code/1"), tmp_path / "log", fritter if wrapped else None)
    await sessions.apply(Joined(member, "startup"))
    call = ClientCall("phone", "first")
    read = selected_reader(hub.heard.registry, hub.listener, clock)
    controls: list[DirectedActions] = []
    selections: list[ConversationSelections] = []

    def connected(spans: CallSpans, floor: FloorControl) -> DirectedActions:
        floor.go("phone", call)
        selected = ConversationSelections(lambda: spans.reply_address().destination, floor.when_gone, spans.on_selection)
        selections.append(selected)
        actions = DirectedActions(
            spans.reply_address,
            floor.when_gone,
            selected.for_destination,
            spans.on_readback,
            hub.heard.registry,
            read,
            hub.listener,
            clock,
        )
        controls.append(actions)
        return actions

    own: Awaitable[object] = report_own(hub.listener, desk.reporter, clock.uuid())
    remote: Awaitable[object] = keep_reporting(
        hub.connect(A, hub.enroll(A)),
        Reporter(sessions, changed, clock, 2),
        Delivering(clock, Connecting()),
        clock,
        lambda _: None,
    )
    async with (
        host_connections(hub, own, remote),
        stage_on(connected) as rig,
    ):
        await hub.heard.until(lambda: all(FIRST in hub.heard.standing(host) for host in (A, HUB)))
        rig.out.plays_lines = True
        prompt = "check the build at [site](https://example.com/a)\nthen read src/a.py"
        await rig.worker.queue_frame(UserWords("Send my build instructions to the selected studio session.", call))
        await rig.until(lambda: len(rig.brain.asked) == 1)
        exchange, _ = rig.request()
        name = "mcp__hands__propose_session_action"
        rig.calls(exchange, ("t1", name))
        propose, receipt = directed_tools(controls[0])
        with rig.call_spans.running("t1"):
            detail = await session_detail_tool(read, selections[0].current).body(host=A, session_id=FIRST)
            assert detail["kind"] == "standing"
            proposal = await propose.body(action="prompt", text=prompt)
            assert "check the build" in str(proposal["says"])
            heard = spoken_text(str(proposal["says"])).text
            assert "letters https colon slash slash letters example dot letters com slash letters a" in heard
            assert "line break letters then, end spelling read begin spelling, letters src slash letters a dot letters py" in heard
            assert "studio" in heard
            assert "error" in await receipt.body()
        _ = rig.request(answering(name, proposal))
        rig.brain.end()
        await rig.until(lambda: str(proposal["says"]) in rig.out.said())
        assert (pane.read, fritters.read) == ("", {})
        confirming = Clip(2, "typed", call)
        desk_turn = Clip(1, "push-to-talk")
        await rig.worker.queue_frame(TurnOpened(clip=desk_turn))
        await rig.interrupt()
        await rig.worker.queue_frame(TurnOpened(clip=confirming))
        await rig.stop()
        await rig.worker.queue_frame(UserWords("What time is it?", "desk", desk_turn))
        await rig.worker.queue_frame(UserWords("Send it.", call, confirming))
        await rig.until(lambda: len(rig.brain.asked) == 2)
        rig.brain.end()
        await rig.until(lambda: any("The host wrote the prompt." in line for line in rig.out.said()))
        typed = PASTE_START + " " + prompt + PASTE_END + "\r"
        assert (pane.read, fritters.read) == (("", {fritter: typed}) if wrapped else (typed, {}))
        [line] = [frame for frame in rig.out.frames if isinstance(frame, LineFrame) and "The host wrote" in frame.text]
        assert line.reply_to == call
        assert line.turn_id is not None
        assert len(rig.brain.asked) == 2
        assert controls[0].offered(call) is None


async def test_stage_takes_confirmation_at_the_first_clip_and_speaks_the_receipt_directly(tmp_path: Path) -> None:
    await through_stage(tmp_path / "early", early=True)
    await through_stage(tmp_path / "ready", early=False)
    await through_stage(tmp_path / "overlap", early=True, opener="conversation mode")
    await through_stage(tmp_path / "late", early=True, opener="follow-up window")
    await through_stage(tmp_path / "wake", early=True, opener="wake word")


class InputQueue(Protocol):
    def queue_frame(self, frame: Frame) -> Awaitable[None]: ...


class StageControl(Protocol):
    def say(self, words: str) -> Awaitable[None]: ...
    def until(self, what: Callable[[], bool]) -> Awaitable[None]: ...
    def interrupt(self) -> Awaitable[None]: ...
    def stop(self) -> Awaitable[None]: ...


async def through_stage(tmp_path: Path, *, early: bool, opener: Trigger = "push-to-talk") -> None:
    desks: list[Conversation] = []

    floors: list[FloorControl] = []

    def connected(spans: CallSpans, floor: FloorControl) -> DirectedActions:
        desk = Conversation(tmp_path, spans)
        floor.on_desk_capture(desk.actions.desk_capture)
        floors.append(floor)
        desks.append(desk)
        return desk.actions

    async with stage_on(connected) as rig:
        user: InputQueue = rig.worker
        stage: StageControl = rig
        [desk] = desks
        await start_conversation(desk)
        _ = await draft_call(desk, "stage_draft", session=SHOP, text=QUESTION, resolutions=[])
        await desk.focus(BILL)
        await user.queue_frame(UserWords("Make that just the unit tests."))
        await stage.until(lambda: len(rig.brain.asked) == 1)
        exchange, _ = rig.request()
        name = "mcp__hands__amend_draft"
        rig.calls(exchange, ("t1", name))
        with rig.call_spans.running("t1"):
            edit = result_of(
                await desk.tools["amend_draft"].body(original="the tests", text="just the unit tests", resolutions=[])
            )
        rig.out.plays_lines = not early
        _ = rig.request(answering(name, edit))
        rig.brain.end()
        await stage.until(lambda: str(edit["says"]) in rig.out.said())
        [reading] = [frame for frame in rig.out.frames if isinstance(frame, LineFrame) and frame.text == edit["says"]]
        assert reading.receipt is not None
        first, last = Clip(2, opener), Clip(3, "push-to-talk")
        [floor] = floors
        if opener != "push-to-talk":
            _ = floor.move("listen", opener)
        onset = desk.clock.now()
        if opener in ("follow-up window", "wake word"):
            # Speech was in the microphone buffer before the wake or follow-up was detected.
            desk.clock.advance(0.2)
            reading.receipt.confirm()
        assert floor.move("arm", opener, captured_at=onset) == ("arm",)
        if early and opener not in ("follow-up window", "wake word"):
            # The last word plays during Shift's hold or speech detection.
            reading.receipt.confirm()
        assert floor.move("start", opener) == ("start",)
        await user.queue_frame(GateTurnOpened(clip=first, turn=floor.gate.turn))
        await stage.interrupt()
        _ = floor.end(floor.gate.turn, "stop", opener)
        _ = floor.move("arm", "push-to-talk")
        _ = floor.move("start", "push-to-talk")
        await user.queue_frame(GateTurnOpened(clip=last, turn=floor.gate.turn))
        await stage.stop()
        await user.queue_frame(UserWords("Send it.", "desk", last, first_clip=first))
        await stage.until(
            lambda: (
                len(rig.brain.asked) > 1
                or any("Nothing was sent." in line or "Sent the draft" in line for line in rig.out.said())
            )
        )
        assert len(rig.brain.asked) == 1
        [answer] = [frame for frame in rig.out.frames if isinstance(frame, LineFrame) and frame is not reading]
        assert answer.reply_to == "desk"
        if early:
            assert "read the draft for Shop again" in answer.text
            assert not desk.terminal.read
        else:
            assert answer.text == "Sent the draft to Shop."
            assert desk.terminal.recipients == [SHOP]

        # [LAW:verifiable-goals] A fresh reader gets the same outcome even
        # when the listener never heard the receipt.
        history = AuditLog(desk.home.audit, desk.clock.wall)
        for entry in [*desk.events, *rig.recorded]:
            history.record(entry)
        [send] = [moment for moment in recall(desk.home.audit, (), 20).moments if moment.kind == "sent"]
        assert send.heading == ("not sent to Shop" if early else "sent to Shop")
        assert (answer.text if early else "just the unit tests") in send.text


async def test_two_questions_reach_one_brain_and_play_in_order(tmp_path: Path) -> None:
    desks: list[Conversation] = []

    def connected(spans: CallSpans, _floor: FloorControl) -> DirectedActions:
        desk = Conversation(tmp_path, spans)
        desks.append(desk)
        return desk.actions

    async with stage_on(connected) as rig:
        [desk] = desks
        await start_conversation(desk)
        user: InputQueue = rig.worker
        stage: StageControl = rig
        async with listening(desk) as notices:
            await finish_how_to(desk, notices)
            assert rig.out.said() == []
            assert not rig.brain.asked
            await user.queue_frame(UserWords("What did Shop say?"))
            await stage.until(lambda: len(rig.brain.asked) == 1)
            first, _ = rig.request()
            tell = "mcp__hands__tell_turn"
            rig.calls(first, ("t1", tell))
            with rig.call_spans.running("t1"):
                result = result_of(await desk.tools["tell_turn"].body(session=SHOP))
            assert HOW in str(result["turn"])
            follow, _ = rig.request(answering(tell, result))
            how = "Shop uses the unit target in Make. No tests ran."
            rig.stream(follow, how)
            await stage.until(lambda: how in rig.out.said())
            rig.brain.end()
            await stage.until(lambda: len(turns(rig.recorded)) == 1)

            await finish_suite(desk, notices)
            assert rig.out.said() == [how]
            await user.queue_frame(UserWords("Which tests failed in Shop?"))
            await stage.until(lambda: len(rig.brain.asked) == 2)
            second, _ = rig.request()
            expand = "mcp__hands__expand"
            rig.calls(second, ("t2", expand))
            with rig.call_spans.running("t2"):
                failed = result_of(await desk.tools["expand"].body(session=SHOP, part="the tests"))
            parts = str(failed["parts"])
            assert "test_divides" in parts
            assert "test_names" in parts
            assert "2 failed" in parts
            assert HOW not in parts
            assert result["answer_id"] != failed["answer_id"]
            final, _ = rig.request(answering(expand, failed, "t2"))
            failures = "Shop had two failures, test divides and test names."
            rig.stream(final, failures)
            await stage.until(lambda: failures in rig.out.said())
            rig.brain.end()
            await stage.until(lambda: len(turns(rig.recorded)) == 2)
            assert rig.out.said() == [how, failures]
            assert len(rig.brain.asked) == 2
            assert not desk.children.asked
            assert not desk.writes


class SessionSpeech(Protocol):
    def heard(self) -> Awaitable[SessionEvent]: ...


@pytest.mark.parametrize("quiet", ["never", "before", "during"])
async def test_waiting_announcements_follow_the_watch_and_decisions_come_first(
    rig: Rig, tmp_path: Path, quiet: str
) -> None:
    desk = Conversation(tmp_path)
    await start_conversation(desk)
    queue: InputQueue = rig.worker
    control: StageControl = rig
    names = {SHOP: "Shop", BILL: "Billing"}

    def released(*notices: Unprompted) -> AnnouncementsReady:
        return AnnouncementsReady(notices, names.__getitem__, desk.sessions.live_sessions)

    await control.say("What is running?")
    async with listening(desk) as notices:
        _ = await draft_call(desk, "set_overlay", session=SHOP, overlay="watched")
        await shop_reply(desk, "first", "Earlier result.")
        old = await announced(notices)
        await queue.queue_frame(released(old))
        await queue.queue_frame(TTSSpeakFrame("queued"))
        await control.until(lambda: "queued" in rig.out.said())
        _ = await draft_call(desk, "set_overlay", session=SHOP, overlay="muted")
        _ = await draft_call(desk, "set_overlay", session=SHOP, overlay="watched")
        await shop_reply(desk, "second", "New result.")
        new = await announced(notices)
        await queue.queue_frame(released(new))

        waiting = desk.sessions.hold(PermissionRequested(BILL, 3, RequestId("list"), Permission("Bash", {"command": "ls"}), None))
        sessions: SessionSpeech = desk.sessions
        request = await sessions.heard()
        assert isinstance(request, Narrate)
        await queue.queue_frame(released(Unprompted(request, (unasked(),))))
        await queue.queue_frame(TTSSpeakFrame("decision ready"))
        await control.until(lambda: "decision ready" in rig.out.said())
        if quiet == "before":
            rig.attention.append(Attention(do_not_disturb="on"))
        rig.brain.end()
        await control.until(lambda: len(rig.brain.asked) == 2)
        assert "Billing is waiting for permission" in rig.brain.asked[-1]
        assert not waiting.done()
        assert old.utterances[0].settled.result() == "dropped"
        assert rig.refocused == [(BILL, 1)]
        question = "Billing wants to list the files. Allow that?"
        exchange, _ = rig.request()
        rig.stream(exchange, question)
        await control.until(lambda: question in rig.out.said())
        assert not waiting.done()
        if quiet == "during":
            rig.attention.append(Attention(do_not_disturb="on"))
        rig.brain.end()
        if quiet != "never":
            assert await new.utterances[0].settled == "dropped"
            assert rig.refocused == [(BILL, 1)]
        else:
            await control.until(lambda: len(rig.brain.asked) == 3)
            assert "New result." in rig.brain.asked[-1]
            assert "Earlier result." not in rig.brain.asked[-1]
            assert rig.refocused == [(BILL, 1), (SHOP, 2)]
            exchange, _ = rig.request()
            rig.stream(exchange, "Shop has a new result.")
            rig.brain.end()
            await control.until(lambda: "Shop has a new result." in rig.out.said())
        desk.sessions.release_waiting()


@pytest.mark.parametrize(("early", "joined"), [(True, False), (False, False), (False, True)])
async def test_only_a_question_heard_before_the_first_clip_can_be_answered(
    tmp_path: Path, early: bool, joined: bool
) -> None:
    desks: list[Conversation] = []
    tools: list[ServedTool] = []

    def connected(spans: CallSpans, floor: FloorControl) -> DirectedActions:
        desk = Conversation(tmp_path, spans)
        tools.append(ServedTool(desk.tools["answer_permission"], "reply"))
        floor.on_desk_capture(desk.actions.desk_capture)
        desks.append(desk)
        return desk.actions

    async with stage_on(connected, tools) as rig:
        [desk] = desks
        await start_conversation(desk)
        user: InputQueue = rig.worker
        stage: StageControl = rig
        sessions: SessionSpeech = desk.sessions
        waiting = desk.sessions.hold(PermissionRequested(SHOP, 3, RequestId("edit"), Permission("Edit", {}), None))
        request = await sessions.heard()
        assert isinstance(request, Narrate)
        rig.out.plays_lines = not early
        notification = None
        if joined:
            notification = rig.brain.opens()
            earlier, _ = rig.request()
            rig.stream(earlier, "The build finished.")
            rig.close(earlier)
        notice = Unprompted(request, (unasked(),))
        await user.queue_frame(AnnouncementsReady((notice,), lambda _: "Shop", desk.sessions.live_sessions))
        await stage.until(lambda: len(rig.brain.asked) == 1)
        if notification is not None:
            rig.brain.running = rig.brain.answers = notification
        exchange, _ = rig.request()
        question = "Shop wants to change the sample database. Allow it?"
        rig.stream(exchange, question)
        rig.close(exchange)
        if notification is not None:
            notification.ended.set_result(BrainAnswered(PromptId("n1"), None))
        rig.brain.end()
        await stage.until(lambda: question in rig.out.said())
        if joined:
            assert rig.out.said() == ["The build finished.", question]
        [reading] = [frame for frame in rig.out.frames if isinstance(frame, LineFrame) and frame.text == question]
        assert reading.receipt is not None
        assert reading.reply_to == "desk"
        first, last = Clip(1, "push-to-talk"), Clip(2, "push-to-talk")
        desk.actions.desk_capture(1, desk.clock.now())
        await user.queue_frame(GateTurnOpened(clip=first, turn=TurnId(1)))
        await stage.interrupt()
        reading.receipt.confirm()
        desk.actions.desk_capture(2, desk.clock.now())
        await user.queue_frame(GateTurnOpened(clip=last, turn=TurnId(2)))
        await stage.stop()
        interruption = None
        if joined:
            interruption = rig.brain.opens()
            _ = rig.request()
        reason = "Ask me before changing the database."
        await user.queue_frame(UserWords(f"Deny that. {reason}", "desk", last, first_clip=first))
        await stage.until(lambda: len(rig.brain.asked) == 2)
        if interruption is not None:
            rig.brain.running = rig.brain.answers = interruption
        exchange, _ = rig.request()
        name = "mcp__hands__answer_permission"
        rig.calls(exchange, ("t1", name))
        with rig.call_spans.running("t1"):
            result = result_of(await desk.tools["answer_permission"].body(request="edit", decision="deny", message=reason))
        _ = rig.request(answering(name, result))
        if interruption is not None:
            interruption.ended.set_result(BrainAnswered(PromptId("n2"), None))
        rig.brain.end()
        expected = "Ask me to repeat the question from Shop first." if early else "Denied Edit for Shop."
        await stage.until(lambda: expected in rig.out.said())
        if early:
            assert not waiting.done()
            desk.sessions.release_waiting()
        else:
            assert waiting.result() == Deny(reason)
        assert rig.out.said().count(question) == 1
        assert not desk.writes


@pytest.mark.parametrize("case", ["answered", "offline", "later press", "silent release", "typed", "phone"])
async def test_only_the_current_right_shift_clip_reports_a_claude_response(rig: Rig, case: str) -> None:
    queue: InputQueue = rig.worker
    control: StageControl = rig
    clip = Clip(1, "push-to-talk")
    if case == "typed":
        clip = Clip(1, "typed")
    if case == "phone":
        clip = Clip(1, "phone push-to-talk")
    await queue.queue_frame(GateTurnOpened(clip=clip, turn=TurnId(1)))
    first = clip
    if case == "silent release":
        clip = Clip(2, "push-to-talk")
        await queue.queue_frame(GateTurnOpened(clip=clip, turn=TurnId(2)))
    await queue.queue_frame(UserWords("Which sessions are open?", clip.reply_to, clip, first_clip=first))
    await control.until(lambda: len(rig.brain.asked) == 1)
    exchange, _ = rig.request()
    if case == "later press":
        await queue.queue_frame(GateTurnOpened(clip=Clip(2, "push-to-talk"), turn=TurnId(2)))
        await control.until(lambda: rig.stage.desk_turn is not None and rig.stage.desk_turn.number == 2)
    if case == "offline":
        rig.stage.hear(unreached(exchange, rig.clock))
        rig.brain.end(BrainAnswered("p1", StopFailed(None, "private network detail")))
    else:
        rig.stream(exchange, "Shop is open.")
        rig.close(exchange)
        rig.brain.end()
    await control.until(lambda: len(turns(rig.recorded)) == 1)
    result = rig.stage.desk_turn
    if case in ("phone", "typed", "silent release"):
        assert result is None
    else:
        assert result
        assert result.outcome == ("captured" if case == "later press" else case)
        assert "private" not in repr(result)
        assert "Shop" not in repr(result)


@pytest.mark.parametrize("at_phone", [False, True])
async def test_repeat_a_live_permission_interrupted_before_its_first_reading(tmp_path: Path, at_phone: bool) -> None:
    desks: list[Conversation] = []
    tools: list[ServedTool] = []

    def connected(spans: CallSpans, floor: FloorControl) -> DirectedActions:
        desk = Conversation(tmp_path, spans, floor=floor)
        for name in ("repeat_decision", "answer_permission"):
            tools.append(ServedTool(desk.tools[name], "reply"))
        floor.on_desk_capture(desk.actions.desk_capture)
        desks.append(desk)
        return desk.actions

    async with stage_on(connected, tools) as rig:
        [desk] = desks
        await start_conversation(desk)
        _ = await draft_call(desk, "stage_draft", session=SHOP, text=QUESTION, resolutions=[])
        user: InputQueue = rig.worker
        control: StageControl = rig
        sessions: SessionSpeech = desk.sessions
        waiting = desk.sessions.hold(PermissionRequested(
            BILL, desk.clock.now(), RequestId("edit"), Permission("Edit", {"file_path": "sample.db"}), None,
        ))
        request = await sessions.heard()
        assert isinstance(request, Narrate)
        notice = Unprompted(request, (unasked(),))
        await user.queue_frame(AnnouncementsReady((notice,), lambda _: "Billing", desk.sessions.live_sessions))
        await control.until(lambda: len(rig.brain.asked) == 1)
        exchange, _ = rig.request()
        rig.stream(exchange, "Billing wants")
        phone = ClientCall("phone", "first") if at_phone else None
        if phone is not None:
            rig.out.plays_lines = True
            rig.floor.go("phone", phone)
            clip = Clip(1, "phone push-to-talk", phone)
            desk.actions.capture_press(phone)(1)
        else:
            clip = Clip(1, "push-to-talk")
            desk.actions.desk_capture(1, desk.clock.now())
        await user.queue_frame(GateTurnOpened(clip=clip, turn=TurnId(1)))
        await control.interrupt()
        rig.close(exchange)
        rig.brain.end()
        await control.stop()
        await user.queue_frame(UserWords("Repeat that.", phone or "desk", clip))
        await control.until(lambda: len(rig.brain.asked) == 2)
        assert "Billing (id edit)" in rig.brain.asked[-1]
        exchange, _ = rig.request()
        name = "mcp__hands__repeat_decision"
        rig.calls(exchange, ("repeat", name))
        with rig.call_spans.running("repeat"):
            result = result_of(await desk.tools["repeat_decision"].body(request="edit"))
        _ = rig.request(answering(name, result, "repeat"))
        rig.brain.end()
        question = "Billing wants to use Edit on sample.db. Allow it?"
        assert result["says"] == question
        await control.until(lambda: question in rig.out.said())
        assert not waiting.done()
        assert desk.actions.offered("desk") is None

        reason = "Ask me before changing the database."
        await user.queue_frame(UserWords(f"Deny that. {reason}", phone or "desk"))
        await control.until(lambda: len(rig.brain.asked) == 3)
        exchange, _ = rig.request()
        name = "mcp__hands__answer_permission"
        rig.calls(exchange, ("deny", name))
        with rig.call_spans.running("deny"):
            result = result_of(await desk.tools["answer_permission"].body(request="edit", decision="deny", message=reason))
        _ = rig.request(answering(name, result, "deny"))
        rig.brain.end()
        await control.until(lambda: "Denied Edit for Billing." in rig.out.said())
        assert waiting.result() == Deny(reason)
        assert rig.out.said() == [question, "Denied Edit for Billing."]
        assert desk.sessions.pending_drafts[SHOP].words.text == QUESTION
        assert not desk.writes
