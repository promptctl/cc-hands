"""The brain as the pipeline's LLM stage: the user's turn goes to the brain's stdin, and its words come off the wire.

What reaches this stage is the words of each turn the user aggregator ends (`hands.voice.conversation`), and what leaves
it are the frames an LLM service pushes, which TTS already consumes. What the brain says is read from its requests on the
wire as the proxy hears them, never from its stdout [the design's rule: primary facts from the wire]: text deltas of a
main turn, whatever session it names, and of no other request.

Claude Code sends every tool result back for another response, so a turn that called stay_silent has its next request
answered by hands with a line that records why: nothing more is said, and the model is not asked to go on. Not so for
the user's turn that acted and has said nothing since: it is asked on once, told to say what it did, and a turn that still
closes on nothing is said as failed, never left to silence the user takes for nothing done. A barge-in,
the user speaking while something the brain said or asked is still to be heard, stops the turn being said, and nothing
of the brain's: its turn runs to its own end unheard, and what the user did not hear of it is told the brain with their
words, so the brain judges whether to go back to it. Words said while the brain works in silence stop nothing: they are
the next turn, and hands answers them in the turn's own voice.
"""

import asyncio
import json
from collections import deque
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from functools import partial
from itertools import cycle
from typing import Protocol, cast, override
from weakref import WeakKeyDictionary

from loguru import logger
from pipecat.frames.frames import (
    Frame,
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.utils.errors import ErrorCategory, classify_http_status_code

from hands.brain.mcp import SERVER_NAME, CallSpans
from hands.brain.process import BARGED_IN, NOBODY, Asked, BrainAnswered, BrainEnded, BrainStopped, ClaudeTurn
from hands.clock import Clock
from hands.core.attention import Attention
from hands.core.beside import beside
from hands.core.brainwork import (
    AlreadyEnded,
    BrainWork,
    Epoch,
    Idle,
    NotWorking,
    Running,
    StopOutcome,
    Stopping,
    Working,
)
from hands.core.effects import Asking as SessionQuestion
from hands.core.effects import Deny
from hands.core.front import FrontUnread, InFront
from hands.core.permissions import QuestionsAtStart, SpokenAnswer, heard
from hands.core.place import ClientCall, Modality, PlaybackReceipt, ReplyTo
from hands.core.playback import Bookmark, InterruptedReadings, Labelled, Line, Own, as_told, hands_says
from hands.core.session import DenyAndInterrupt, Permission, SessionId
from hands.core.stopfailure import LoginExpired, StopFailed
from hands.core.trace import Span
from hands.core.wire import (
    Answering,
    BlockStarted,
    BlockStopped,
    Exchanged,
    Heard,
    JsonDelta,
    MainTurn,
    Observed,
    Route,
    Seconds,
    Send,
    Sent,
    Synthesize,
    Tail,
    TextDelta,
    ToolAnswer,
    Unreached,
    Unreadable,
    UsageLimitReached,
    streams,
    tool_answers,
    tool_input,
)
from hands.sessions.audit import Record
from hands.sessions.heartbeat import DeskOutcome, DeskTurn
from hands.sessions.model_facts import (
    ModelActedUntold,
    ModelFact,
    ModelFailed,
    ModelFault,
    ModelReplyEmpty,
    ModelUnanswered,
    ModelUnreachable,
)
from hands.sessions.wide import Begun, annotate, begun, child, continuing, count, fail, here, root, unit, within
from hands.voice.braindoor import ServedTool, silent, whole
from hands.voice.clips import Clip, ReplyAddress
from hands.voice.conversation import ReplyStarted, ReplyText, UserWords
from hands.voice.decisions import decision_note
from hands.voice.directed import DraftProposal, Proposal, Receipt, SpokenActions, StartProposal
from hands.voice.floor import Announcements, AnnouncementsReady
from hands.voice.narrator import set_to
from hands.voice.player import LineFrame, Marker, line_frame
from hands.voice.speech import Aloud, Narrated, brain_asks, brain_refused
from hands.voice.system import system_text
from hands.voice.tool import Answer, Result, Tool, said_back
from hands.voice.trigger import Trigger
from hands.voice.turnstop import ClipDiscarded, GateTurnOpened, TurnFailed, TurnOpened
from hands.voice.utterance import Resumed, Utterance, Uttered, Uttering, uttering


class Asking(Protocol):
    """What the stage needs of the brain: a turn asked, told of each permission it holds for the user, which of Claude
    Code's turns runs and which answers the turn asked, and a turn of Claude Code's stopped, saying whether there was one."""

    async def ask(self, text: str, asks: Callable[[Asked], None]) -> BrainEnded: ...

    def interrupt(self, running: ClaudeTurn | None) -> bool: ...

    def current(self) -> ClaudeTurn | None: ...

    def answering(self) -> ClaudeTurn | None: ...


@dataclass(frozen=True)
class UserAsked:
    """The user's words: whether they could see a screen, the trigger that opened their turn, and the desk screen or client session
    observation at submission, with how long reading it took in milliseconds."""

    modality: Modality
    opened: Trigger
    front: InFront
    read_ms: float
    reply_to: ReplyTo = "desk"
    clip: Clip | None = None


@dataclass(frozen=True)
class HandsAsked:
    """What hands handed the brain to tell."""


@dataclass(frozen=True)
class Unawaited:
    """Nobody: Claude Code opened the turn itself, and no turn of hands' waits on it. `opener` is the kind of prompt it
    opened with (hands.brain.process.OPENERS)."""

    opener: str


# Whose turn the brain answered.
Asker = UserAsked | HandsAsked | Unawaited

# What the brain is recorded as saying for a request hands answered itself. Never spoken: such a request joins no turn.
SILENT = "(stayed silent)"
# What the next turn tells the brain of a turn the user spoke over that then failed, beside what they did not hear of it:
# the barge-in note says what was heard, so this says only the failure.
FAILED_AFTER = "[hands] Your last turn then failed. Mention this only if the user asks."
# What hands adds to the request after a stay_silent that would end a turn which acted with nothing heard after what it did.
OWED = "[hands] You acted on the user's words this turn, so they were said to you, and the user has heard nothing since you did. Say in a sentence what you did."
# What the next turn tells the brain of a turn that acted and closed on nothing: its history holds the silence as its last
# word, never the refusal nor the failure the user heard in its place.
ACTED_UNTOLD = f'[hands] You acted on the user\'s words last turn and said nothing of it, so instead of your silence the user heard "{system_text(ModelActedUntold())}" Mention this only if the user asks.'

# How long the tool work of the user's turn runs, from its first call, with nothing of the turn heard yet, before hands
# acknowledges the turn: past a call that comes straight back with its answer said soon after, so only long work is.
ACKNOWLEDGE_SECONDS = 2.0
# What hands acknowledges with, one after another, so no two turns running acknowledge alike.
ACKNOWLEDGEMENTS = ("One moment.", "On it.", "Okay, working on it.", "Give me a second.")
# What hands answers words said behind a turn with, one after another: each is true whenever it is said, since the words
# are the next turn, taken once this one ends.
ANSWERS = (
    "Got it. I'll come to that when this is done.",
    "Heard you. That's next, once this finishes.",
    "Okay, that's next.",
    "Noted. I'll get to it after this.",
)


@dataclass(frozen=True)
class _AskedAt:
    question: Asked
    destination: ReplyTo | None

    def accepts(self, reply_to: ReplyTo) -> bool:
        return self.question.open and (self.destination is None or self.destination == reply_to)


@dataclass(frozen=True)
class _Aside:
    """A line of hands' own said in a turn, and when the user's wait for it began: the turn taken, while its tools run,
    or words said behind it heard. Never the brain's, so never a point of it."""

    line: str
    since: Seconds
    reply_to: ReplyTo | None
    clip: Clip | None


@dataclass(frozen=True)
class _Close:
    """The end of one of the turn's text blocks: every word of it is handed on."""


# What the brain said or asked: each is counted until the speaker has played it, and only these make an interruption a barge-in.
_Point = _Close | Asked


def wire_name(tool: Tool[Answer]) -> str:
    """The name a hands tool has on the wire, where the brain calls it through hands' MCP server."""
    return f"mcp__{SERVER_NAME}__{tool.name}"


def has_words(text: str) -> bool:
    """Whether text the brain streamed says anything: whitespace alone is heard as nothing."""
    # [LAW:one-source-of-truth] what counts as a word, for whether the turn replied, its first word, an acknowledgement,
    # and whether it closes on nothing.
    return bool(text.strip())


# What each turn's event counts: the model's round trips on the wire, and the calls its replies made.
COUNTS = ("round_trips", "tools", "refused", "barge_ins", "silence_refused")


@dataclass
class _Opening:
    """A call block of the reply streaming now, not yet whole: its call's id and tool, and the pieces of its input so far."""

    call: str
    tool: str
    json: str = ""


@dataclass
class _Call:
    """A call one of a turn's replies made: its tool and its input, when its block was whole and Claude Code ran it, by the
    stage's clock and the wall's, its span in the turn's trace, and when the request carrying its result left, and whether
    that result was an error."""

    tool: str
    input: Mapping[str, object] | Unreadable
    ran: Seconds
    at: datetime
    span: Span
    answered: Seconds | None = None
    is_error: bool = False
    speaking: bool = False

    def on_speech(self) -> None:
        self.speaking = True


@dataclass(frozen=True)
class Broken:
    """A reply the API broke before any block of it finished, which Claude Code asked again whole: the request
    that asked it again, what the user heard of it, and whether the reply asked again opened with that, so the user heard
    it once and the brain's history holds it."""

    retry: str
    heard: str
    repeated: bool = False


@dataclass
class _Turn:
    """One question to the brain, from its write to stdin to its result line."""

    # Words heard on the wire, the ends of their text blocks, permissions the turn asks the user for, and hands' own lines
    # in it, not yet handed to the speaker; None once the brain has said the turn is over.
    said: asyncio.Queue[str | _Point | _Aside | None]
    # Hands the words on to TTS until the turn is over or the user barges in.
    speaking: asyncio.Task[None] = field(init=False)
    spoken: list[str]
    # Who asked the turn: only the user is waiting on it, so only their turn is acknowledged.
    asker: Asker
    # What the turn says of the sessions, where hands asked it to tell them; none for the user's own turn.
    utterances: tuple[Utterance, ...]
    # The turn's span: each of its requests is a span inside it, which the proxy's record of that request carries.
    span: Span
    # When the user's wait for the turn began: the end of their words where they spoke them, and when hands handed it
    # over where not.
    since: Seconds
    # When the turn was asked, by the wall's clock: what the phone's page counts the turn's time from.
    started_at: Epoch
    dialog: SessionQuestion | SpokenAnswer | None = None
    joined_listener: UserAsked | None = None
    # The turn of Claude Code's whose requests are this one's, once its first is heard (`BrainStage._of`).
    running: ClaudeTurn | None = None
    # The turn of the stage's that said what this one asked, where hands' words were filed into a turn Claude Code
    # opened itself: this one hears no request of its own, and ends as that one does.
    joined: "_Turn | None" = None
    # What the brain said in a turn nobody waited on under do not disturb: kept on its event, never spoken.
    withheld: list[str] = field(default_factory=list[str])
    # The requests on the wire that are this turn's own, in the order they left.
    exchanges: list[str] = field(default_factory=list[str])
    # Each call the turn's replies made, by id, timed as heard.
    tools: dict[str, _Call] = field(default_factory=dict[str, _Call])
    # When the first word of the turn's reply said to the user was heard on the wire; None while none has been. A word the
    # floor holds while the user speaks counts from here: the time they spend speaking is theirs, not a wait for hands.
    first_word: Seconds | None = None
    # A reply of the turn's own carried words or a call: a turn none of whose replies did said nothing to the user.
    replied: bool = False
    # What a text block opens with: nothing until the turn has said a word, then a paragraph break, as Claude Code shows
    # them. Joined bare, a block that ended on a closing fence ran the next one's words onto that fence, which no longer
    # closed it, and every word to the end of the turn was held as code (hands-narration-2mc.1zu).
    between: str = ""
    # What goes ahead of the next words heard: the `between` of the text block they open.
    ahead: str = ""
    # What the reply streaming now has said, as handed to the speaker: what the user has heard of it if it breaks.
    reply: str = ""
    # Each of the turn's replies that broke and was asked again whole, oldest first.
    broken: list[Broken] = field(default_factory=list[Broken])
    # The call blocks the reply streaming now has opened and not yet closed, by index: a call is not run until it is whole.
    opening: dict[int, _Opening] = field(default_factory=dict[int, _Opening])
    # A block of one of the turn's replies has ended, so Claude Code holds a message of its reply and its history keeps
    # the turn's prompt, an Escape then recording the turn as interrupted. Until then an Escape puts the prompt back in
    # the brain's input, which the Ctrl-C after it empties (`hands.brain.process.Brain._clear`), and nothing of it is kept.
    held_reply: bool = False
    # The calls the turn's last reply made whole, by id, which run until its next request leaves.
    calls: dict[str, str] = field(default_factory=dict[str, str])
    # What hands says for the turn's calls once its own words are said: what each handed hands to say, and its label.
    readbacks: list[Labelled] = field(default_factory=list[Labelled])
    # The user barged in on the turn, which is said to nobody from then on: the barge-in that stopped it tells the brain so.
    interrupted: bool = False
    # How many times the user interrupted the turn and stopped nothing of it: nothing it said or asked was still to be
    # heard, or what they said answers the question they heard.
    barge_ins: int = 0
    # A reply of the turn's is under way for whatever hears it: started, and not yet ended.
    replying: bool = False
    # The permissions the turn has put to the user, oldest first, which are asked one at a time.
    asked: list[Asked] = field(default_factory=list[Asked])
    # The permission whose question the user has heard to its end: what they say next answers it while it is open. Only a
    # question heard can be answered, so a yes said over the brain's words, or over a question cut off, allows nothing.
    heard: Asked | None = None
    question_audio: PlaybackReceipt | None = None
    # The permissions the user heard asked and that were refused with no word of the turn's said since, each once, which
    # hands says at its end: a refusal met with silence would pass for the work done.
    unacknowledged: list[Permission] = field(default_factory=list[Permission])
    # How many permissions the user heard asked were refused, whoever spoke to them after.
    refused: int = 0
    # How many times the turn closed on a stay_silent it owed a word in and was sent on, told to say what it did: at most
    # once, since a second ends it failed.
    silence_refused: int = 0
    # Whether the turn's latest request sent on carried OWED: one asked again whole repeats it, and carries it too.
    owing: bool = False
    # What the turn failed of, if it fails, as its latest request's answer told it: None until that answer names a cause,
    # and where it never does, Claude Code's StopFailure is the turn's only account of why.
    failure: ModelUnreachable | UsageLimitReached | ModelFailed | None = None
    # Waits out the turn's tool work to acknowledge it, which the turn's end cancels.
    acknowledging: asyncio.Task[None] = field(init=False)
    # Set at the turn's first call: its tool work has begun, and the wait to acknowledge it with it.
    working: asyncio.Event = field(default_factory=asyncio.Event)
    # Each line hands said in the turn, and how long after its `since` it was handed to the speaker, in milliseconds.
    asides: list[tuple[str, float]] = field(default_factory=list[tuple[str, float]])
    # [LAW:one-source-of-truth] a text block of the turn's is streaming. The turn's, not the reply's: a reply broken in
    # the middle of one is asked again, and the text the retry goes on with is the same block. Blocks stream one at a
    # time, so at most one is: here where it last started, the request and its index in that request's reply, so only its
    # own stop ends it, never a thinking block's of a retry opening ahead of the text it goes on with. None while none is.
    voicing: tuple[str, int] | None = None
    # Whether what the turn says is withheld now: then nothing of it is to be heard, however it streams.
    withholding: bool = False
    # Whether do not disturb was on as the turn first said something, read once for a turn nobody asked.
    do_not_disturb: bool | None = None
    # How many points the turn has put to the user, and how many of them the speaker has played: its cursor through
    # what the brain said and asked.
    marked: int = 0
    reached: int = 0
    # What the speaker has taken off `said` and not yet spoken or withheld, whether it waits on the floor or on the read of
    # the do not disturb setting: a barge-in cancels the speaker there, so it was neither spoken nor left on `said`, and no note of the
    # unheard found it. Set only by `_take`.
    in_hand: str | _Point | _Aside | None = None
    # Hands' lines given while a text block streams, which follow it once it ends, never through the middle of it.
    behind: list[_Aside] = field(default_factory=list[_Aside])

    @property
    def to_hear(self) -> bool:
        """Something the brain said or asked is still to be heard: a text block still streaming, or a point the speaker
        has not played. It plays them in order, so once the last has played, every one before it has."""
        return not self.withholding and (self.voicing is not None or self.reached < self.marked)

    def point(self, point: _Point) -> None:
        """Puts what the brain said or asked to the user, counted until its Marker has played."""
        # [LAW:single-enforcer] the one place a point is counted: `_speak` pushes its one Marker.
        self.marked += 1
        self.said.put_nowait(point)

    def heard_question(self, question: Asked) -> None:
        if question.open:
            self.heard = question

    def reach(self, point: _Point, receipt: PlaybackReceipt | None = None) -> None:
        """Advance the stream marker, releasing a question whose audio never played."""
        self.reached += 1
        if isinstance(point, Asked) and (receipt is None or not receipt.played_now()):
            destination = " on the originating call" if isinstance(self.reply_to, ClientCall) else ""
            point.settle(Deny(f"the permission question did not play{destination}"))

    def close(self) -> None:
        """Ends the text block streaming now, if one is: its words are all handed on, and the lines waiting behind it follow."""
        if self.voicing is not None:
            self.voicing = None
            self.point(_Close())
            self._let_through()

    def aside(self, aside: _Aside) -> None:
        """Gives the turn a line of hands' own, said once no text block streams."""
        self.behind.append(aside)
        self._let_through()

    def over(self) -> None:
        """Ends the turn on `said`. A text block left open, by a reply broken past its retry or a brain that failed, ends
        with it, unmarked, since nothing barges in on a turn that is over, and the lines waiting behind it are said first."""
        self.voicing = None
        self._let_through()
        self.said.put_nowait(None)

    def _let_through(self) -> None:
        # [LAW:no-ambient-temporal-coupling] where hands' line lands is the turn's state, not when it was given.
        while self.behind and self.voicing is None:
            self.said.put_nowait(self.behind.pop(0))

    def empty(self) -> bool:
        """The model answered the turn, and nothing it answered said or did anything."""
        return bool(self.exchanges) and not self.replied

    def unheard(self) -> bool:
        """The user asked the turn and has heard nothing of it: no word, no question, and they have not spoken in it, over
        it or not. Their words in it are answered instead."""
        return (
            isinstance(self.asker, UserAsked)
            and self.first_word is None
            and not any(call.speaking for call in self.tools.values())
            and not self.asked
            and not self.interrupted
            and not self.barge_ins
        )

    def owes_word(self, tools: Mapping[str, ServedTool]) -> bool:
        """The user is owed a word of what the turn did: they asked it and did not speak over it, it acted, and its latest
        reply closes it on nothing, no words and no call but stay_silent, with no readback of hands' to follow. That reply's
        words would follow every act before it, since a reply's words come ahead of its calls' runs, and a readback follows
        the turn's every word."""
        # A call to no tool of hands' own, Bash or Write, is an act; a whole reply hands says something for is not, and
        # stay_silent says it did nothing. [LAW:one-source-of-truth] each read off the tool's own `then`.
        acted = any((tool := tools.get(call.tool)) is None or tool.then == "reply" for call in self.tools.values())
        closes_on_nothing = (
            not self.readbacks
            and not has_words(self.reply)
            and all((tool := tools.get(name)) is not None and tool.then == "nothing" for name in self.calls.values())
        )
        return isinstance(self.asker, UserAsked) and not self.interrupted and acted and closes_on_nothing

    @property
    def reply_to(self) -> ReplyTo | None:
        listener = self.joined_listener or self.asker
        return listener.reply_to if isinstance(listener, UserAsked) else None

    @property
    def clip(self) -> Clip | None:
        listener = self.joined_listener or self.asker
        return listener.clip if isinstance(listener, UserAsked) else None

    def asking(self) -> Asked | None:
        """The permission the user's next words answer: the one they heard asked, while it is still open."""
        if self.question_audio is not None:
            _ = self.question_audio.played_now()
        return self.heard if self.heard is not None and self.heard.open else None


@dataclass(frozen=True)
class _BargeIn:
    """A barge-in: the reading the speaker says it cut off, once the speaker has, and the turn it stopped, if any."""

    readings: asyncio.Future[InterruptedReadings]
    stopped: _Turn | None


@dataclass(frozen=True)
class _Authorized:
    receipt: Receipt
    clip: Clip | None
    actions: SpokenActions


type _Waiting = _Authorized | tuple[str, Seconds, Seconds | None, ReplyTo, asyncio.Future[UserAsked], QuestionsAtStart]


def _destination(waiting: _Waiting) -> ReplyTo | None:
    return waiting.receipt.proposal.address.destination if isinstance(waiting, _Authorized) else waiting[3]


class BrainStage(FrameProcessor):
    """The LLM stage under the brain: the user's words in, the brain's words out as LLM text frames, and a barge-in passed on."""

    def __init__(
        self,
        brain: Asking,
        tools: Sequence[ServedTool],
        tail: Callable[[], str],
        refocus: Callable[[SessionId], Awaitable[None]],
        front: Callable[[], Awaitable[InFront]],
        modality: Callable[[], Modality],
        opened: Callable[[], Trigger],
        record: Record,
        spans: CallSpans,
        next_barge_in: Callable[[], asyncio.Future[InterruptedReadings]],
        aloud: Callable[[], Attention],
        clock: Clock,
        when_gone: Callable[[ClientCall], asyncio.Future[None]] | None = None,
        client_front: Callable[[ClientCall], InFront] | None = None,
        directed: SpokenActions | None = None,
    ) -> None:
        super().__init__()  # (untyped in Pipecat)
        self._brain = brain
        self._when_gone = when_gone
        # What is in front on the Mac's screen, read as the user's words arrive.
        self._front = front
        self._client_front = client_front
        self._directed = directed
        self._questions: WeakKeyDictionary[Clip, QuestionsAtStart] = WeakKeyDictionary()
        self._offers: WeakKeyDictionary[Clip, Proposal] = WeakKeyDictionary()
        # Whether the user can see a screen, read as their words arrive.
        self._modality = modality
        # The trigger that opened the gate's last turn.
        self._opened = opened
        # Moves the focus to a session whose telling the brain takes.
        self._refocus = refocus
        # What hands appends to each request of a turn, composed as that request leaves.
        self._tail = tail
        self._record = record
        # Each call's span, where hands' MCP server finds it as the call's run reaches it.
        self._spans = spans
        # [LAW:one-source-of-truth] what the speaker was cut off in by the barge-in it is next to reach: the player's to
        # say, which alone sees what played.
        self._next_barge_in = next_barge_in
        # [LAW:one-source-of-truth] what the user set hands to say unprompted, read as the narrator reads it (`set_to`).
        self._aloud = aloud
        self._clock = clock
        self._acknowledgements = cycle(ACKNOWLEDGEMENTS)
        self._answers = cycle(ANSWERS)
        self._tools = {wire_name(served_tool.tool): served_tool for served_tool in tools}
        # [LAW:no-ambient-temporal-coupling] the turn is the brain's, from its write to its result line, not the pipeline's:
        # it runs beside the frames passing through, a barge-in ends what is said of it but not it, and the next is written only
        # once the brain has ended it. What waits is in two queues, the user's and hands', and the user's goes first.
        # Each thing waiting is kept with when it arrived, and the user's words with when they let go of the key on them,
        # if they did, and the read of the screen begun as they arrived. Hands' queue holds what it says as written beside
        # what it hands the brain, so a session's story is heard in the order it happened.
        self._words: deque[_Waiting] = deque()
        self._serving: ReplyTo | None = None
        self._hands: deque[Announcements | tuple[Narrated | Aloud, Seconds]] = deque()
        # When the user last let go of the key on words not yet handed to the brain: what their wait is timed from. One, not
        # one per clip: a clip let go of while an earlier one is still transcribed joins that clip's turn (ClipsResolvedTurnStop), and
        # the turn's words follow the last release of the clips it took in. Kept with the trigger that opened that
        # clip, read from the gate as it is let go of, before any later clip can open.
        self._released: tuple[Seconds, Trigger] | None = None
        self.desk_turn: DeskTurn | None = None
        # [LAW:one-source-of-truth] the question the user's next words answer, read once at the interruption they open
        # with: one asked while they are still being transcribed is not what they were answering. Every turn that carries
        # words opens with one (`hands.voice.turnstart`).
        self._answering: _AskedAt | None = None
        # [LAW:no-ambient-temporal-coupling] set while hands has the floor: taken by every interruption, as it says the user started
        # speaking, and given back as the user's turn stops, which Pipecat says of every turn, words or none: the pair
        # Pipecat's turn brackets, so no interruption of any other kind holds it. Nothing of a turn is handed on while the user
        # speaks: what it says meanwhile waits for them, as what hands tells of the sessions does (`hands.voice.floor`).
        self._floor = asyncio.Event()
        self._floor.set()
        self._waiting = asyncio.Event()
        # The turn asked of the brain in flight, from its typing to its end: the one permissions are put to the user in.
        self._turn: _Turn | None = None
        # [LAW:one-source-of-truth] each turn of Claude Code's the stage has heard a request of, by the turn of the
        # brain's `ClaudeTurns` it is (`_of`), and the one whose requests leave now: Claude Code runs one at a time.
        self._turns: dict[ClaudeTurn, _Turn] = {}
        self._running: _Turn | None = None
        # The turns Claude Code opened itself, each run to its end in a task of the stage's own.
        self._unawaited_runs: set[asyncio.Task[str | None]] = set()
        # Shared observations travel with the next prompt. Private interruptions wait for the same caller.
        self._untold: list[tuple[ReplyTo | None, _BargeIn | str]] = []
        self._watching_notes: set[ClientCall] = set()

    def _remember(self, owner: ReplyTo | None, note: _BargeIn | str, *, first: bool = False) -> None:
        if not note:
            return
        if isinstance(owner, ClientCall) and self._when_gone is not None:
            gone = self._when_gone(owner)
            if gone.done():
                return
            if owner not in self._watching_notes:
                self._watching_notes.add(owner)
                gone.add_done_callback(lambda _: self._forget_notes(owner))
        if first:
            self._untold.insert(0, (owner, note))
        else:
            self._untold.append((owner, note))

    def _forget_notes(self, call: ClientCall) -> None:
        self._watching_notes.discard(call)
        self._untold = [(owner, item) for owner, item in self._untold if owner != call]

    @override
    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        match frame:
            case UserWords(words=words, reply_to=destination) if (held := self._answering) is not None and held.accepts(
                destination
            ):
                # What the user says while the brain asks them is their answer, not a turn of their own: the brain is held
                # mid-turn, and hears it as its tool's run or refusal.
                self._released, self._answering = None, None
                if self._directed is not None:
                    _ = self._directed.answer(None, destination, words)
                held.question.settle(heard(words))
            case UserWords(words=words, reply_to=reply_to):
                # [LAW:no-ambient-temporal-coupling] the screen is read from as the words arrive, not as their turn is
                # taken: the user may look elsewhere, or switch to audio-only, while it waits.
                released, self._released = self._released, None
                arrived = self._clock.now()
                first = frame.first_clip or frame.clip
                # A silent release can close a question transcribed from an earlier press.
                # It times the reply but cannot establish a question from the new recording.
                if (
                    frame.clip is not None and first != frame.clip and self.desk_turn is not None
                    and self.desk_turn.number == frame.clip.number
                ):
                    self.desk_turn = None
                offered = self._offers.pop(first, None) if first is not None else None
                questions = QuestionsAtStart()
                if first is not None:
                    questions = self._questions.pop(first, questions)
                elif self._directed is not None:
                    questions = self._directed.questions_at_start(reply_to)
                if (
                    self._directed is not None
                    and (receipt := self._directed.answer(offered, reply_to, words)) is not None
                ):
                    self._words.append(_Authorized(receipt, frame.clip, self._directed))
                    self._waiting.set()
                    return
                match released:
                    case None:
                        let_go, opened = None, self._opened()
                    case (let_go, opened):
                        pass
                front = self._read_front(self._modality(), opened, reply_to, frame.clip)
                self._words.append((words, arrived, let_go, reply_to, front, questions))
                self._waiting.set()
                match self._facing():
                    case _Turn(asker=UserAsked() | Unawaited()) as turn if not turn.interrupted:
                        # Said behind the user's turn, and heard: they hear so in its own voice.
                        turn.aside(_Aside(next(self._answers), _since(arrived, let_go), reply_to, frame.clip))
                    case _:
                        # No turn of the user's to answer in, or one spoken over, whose voice is stopped: the words are
                        # simply the next turn. A telling is not answered in, as it is not acknowledged: what it says is
                        # the session's, and its words are all heard of it.
                        pass
            case TurnOpened(clip=clip):
                if clip.opener == "push-to-talk" and clip.reply_to == "desk":
                    self.desk_turn = DeskTurn(clip.number, self._clock.now())
                # A typed phone clip can open while a desk clip is still being transcribed.
                # Each captures its own offer, even when Pipecat broadcasts just one interruption.
                turn = self._facing()
                question = turn.asking() if turn is not None and turn.reply_to in (None, clip.reply_to) else None
                if self._directed is not None and question is None:
                    if isinstance(frame, GateTurnOpened):
                        offered = self._directed.offered_on_press(clip.reply_to, frame.turn)
                    else:
                        offered = self._directed.offered(clip.reply_to)
                    if offered is not None:
                        self._offers[clip] = offered
                    physical = frame.turn if isinstance(frame, GateTurnOpened) else None
                    self._questions[clip] = self._directed.questions_at_start(clip.reply_to, physical)
                await self.push_frame(frame, direction)
            case ClipDiscarded():
                await self.push_frame(frame, direction)
            case UserStartedSpeakingFrame():
                # Broadcast only as an interruption begins, just ahead of its InterruptionFrame (`hands.voice.turnstart.interrupting`).
                self._floor.clear()
                await self.push_frame(frame, direction)
            case UserStoppedSpeakingFrame():
                self._floor.set()
                await self.push_frame(frame, direction)
            case VADUserStoppedSpeakingFrame():
                # The key let go on words to be transcribed: the end of the user's words, and the start of their wait.
                self._released = (self._clock.now(), self._opened())
                await self.push_frame(frame, direction)
            case AnnouncementsReady():
                if self._hands and isinstance(tail := self._hands[-1], Announcements):
                    tail.add(frame, self._clock.now())
                else:
                    self._hands.append(Announcements(frame, self._clock.now()))
                self._waiting.set()
            case Narrated() | Aloud():
                self._hands.append((frame, self._clock.now()))
                self._waiting.set()
            case InterruptionFrame():
                # [LAW:no-ambient-temporal-coupling] the turn stops being spoken before the pipeline is told, so no word of
                # it follows the barge-in down. The brain is told nothing: its turn runs to its own end.
                turn = self._facing()
                question = turn.asking() if turn is not None else None
                self._answering = (
                    _AskedAt(question, turn.reply_to) if turn is not None and question is not None else None
                )
                # Asked of the speaker before the barge-in goes down to it: it says how far it played once it gets there.
                self._remember(None, _BargeIn(self._next_barge_in(), self._barge_in(question)))
                await self.push_frame(frame, direction)
                if turn is not None and not turn.interrupted:
                    if turn.replying:
                        # A barge-in ends the reply under way for everything behind this stage, and the turn goes on
                        # through it: what it says next is a reply started again, written whole at its end.
                        await self.push_frame(
                            ReplyStarted(reply_to=turn.reply_to, turn_id=turn.span.traceparent, clip=turn.clip)
                        )
                    # It cut off none of what the turn is still to say of the sessions.
                    await self.push_frame(Resumed(turn.utterances))
            case LLMContextFrame():
                # [LAW:no-silent-failure] a call to run inference over a message list hands keeps none of: some Pipecat path
                # ended a turn without `UserTurns`, whose words would otherwise pass on unasked.
                raise TypeError(
                    f"{frame} reached the brain's stage: a turn ended somewhere other than UserTurns, and its words were lost"
                )
            case _:
                await self.push_frame(frame, direction)

    async def ask_each(self) -> None:
        """Asks the brain each turn the pipeline hands this stage, one at a time, for as long as it runs; returns only by
        raising what stopped it, since a stage that can no longer ask leaves every question unanswered."""
        while True:
            waiting, arrived, released = await self._upcoming()
            # Taken from its queue: how long it waited there, which reading the screen is not.
            taken = self._clock.now()
            match waiting:
                case _Authorized(receipt=receipt, clip=clip, actions=actions):
                    proposal = receipt.proposal
                    address = proposal.address
                    with unit("session.action", self._record, begun(self._clock)):
                        annotate(
                            action_id=receipt.id,
                            host=proposal.target.host if isinstance(proposal, StartProposal) else proposal.target.ref["host"],
                            session=None if isinstance(proposal, StartProposal) else proposal.target.ref["session_id"],
                            turn_id=address.turn_id,
                        )
                        outcome = await actions.apply(receipt)
                        annotate(status=outcome.status)
                        if isinstance(proposal, DraftProposal) and outcome.status == "unwritten":
                            # A changed proposal or dialog can refuse a send before
                            # there is any terminal attempt for recall to show.
                            annotate(draft=proposal.target.label, refusal=outcome.message)
                        await self._floor_open()
                        await self.push_frame(
                            line_frame(
                                hands_says(outcome.message if isinstance(proposal, DraftProposal) else f"{proposal.label}. {outcome.message}"),
                                reply_to=address.destination,
                                turn_id=address.turn_id,
                                clip=clip,
                                append_to_context=False,
                            )
                        )
                        self._remember(address.destination, f"[hands] Action receipt {receipt.id}: {outcome.message}")
                case (str() as text, reading, questions):
                    asker = await reading
                    response = SpokenAnswer(questions, text) if questions.presented else None
                    await self._ask(text, asker, (), (), arrived, released, taken, response)
                case Narrated(text=text, fallback=fallback, session=session, utterances=utterances, question=question):
                    # [LAW:no-ambient-temporal-coupling] moved as the telling is taken, with the user's last turn ended and
                    # none waiting, since they go first, and before the brain is asked, so its request reads the new focus.
                    await self._refocus(session)
                    # The turn is what says them, sent with what tells what of them was heard, and a part of the first
                    # of them, in its trace.
                    await self.push_frame(Uttering(utterances))
                    with continuing(utterances[0].begun.span if utterances else None):
                        failure = await self._ask(
                            text, HandsAsked(), (fallback,), utterances, arrived, None, taken, question
                        )
                    match failure:
                        case str():
                            for utterance in utterances:
                                # [LAW:nothing-unseen] what was heard of a telling the brain failed is that it could not be told.
                                utterance.fail(failure)
                        case None:
                            pass
                    await self.push_frame(Uttered(utterances))
                case Aloud(spoken=spoken, utterances=utterances):
                    # In hands' queue no turn of the brain's is under way.
                    for frame in uttering(utterances, (spoken,)):
                        await self.push_frame(frame)

    def _read_front(
        self, modality: Modality, opened: Trigger, reply_to: ReplyTo, clip: Clip | None
    ) -> asyncio.Future[UserAsked]:
        def asked(front: InFront, began: Seconds) -> UserAsked:
            return UserAsked(modality, opened, front, (self._clock.now() - began) * 1000, reply_to, clip)

        if reply_to == "desk":

            async def read_desk() -> UserAsked:
                began = self._clock.now()
                return asked(await self._front(), began)

            return asyncio.create_task(read_desk(), name="the desk screen as the user's words arrived")

        # Capture the call's view before yielding. The person may open a different row while this turn waits.
        began = self._clock.now()
        front = (
            self._client_front(reply_to)
            if isinstance(reply_to, ClientCall) and self._client_front is not None
            else FrontUnread("no client session observation for this turn")
        )
        ready: asyncio.Future[UserAsked] = asyncio.get_running_loop().create_future()
        ready.set_result(asked(front, began))
        return ready

    def _next_arrival(self) -> Awaitable[bool]:
        self._waiting.clear()
        return self._waiting.wait()

    async def _upcoming(
        self,
    ) -> tuple[tuple[str, asyncio.Future[UserAsked], QuestionsAtStart] | _Authorized | Narrated | Aloud, Seconds, Seconds | None]:
        """What is next: the user's words while any wait, since what they said goes ahead of what hands has to tell, all
        that waits of them asked as one turn, with when the last of them arrived and when the user let go of the key on it,
        since the user waits from the last words they said."""
        self._serving = None
        while not self._words:
            if not self._hands:
                await self._next_arrival()
                continue
            batch = self._hands[0]
            if isinstance(batch, Announcements):
                attention = await set_to(self._aloud) if batch.needs_attention() else Attention()
                # The listener may have spoken while settings were being read.
                if self._words:
                    break
                selected = batch.take(attention)
                if not batch:
                    _ = self._hands.popleft()
                if selected is None:
                    continue
                told, arrived = selected
            else:
                told, arrived = batch
                _ = self._hands.popleft()
            return told, arrived, None
        first = self._words.popleft()
        self._serving = _destination(first)
        if isinstance(first, _Authorized):
            return first, self._clock.now(), None
        text, arrived, released, destination, reading, questions = first
        words = [text]
        # [LAW:one-source-of-truth] only consecutive words from the same destination belong in one prompt.
        # The most recent screen reading from that client describes the turn.
        # Answers belong to the questions heard at onset. Never fold two decisions into one tool turn.
        while (
            not questions.presented and self._words and isinstance(next_words := self._words[0], tuple)
            and next_words[3] == destination and not next_words[5].presented
        ):
            reading.cancel()
            _ = self._words.popleft()
            text, arrived, released, _, reading, _ = next_words
            words.append(text)
        return ("\n\n".join(words), reading, questions), arrived, released

    async def _ask(
        self,
        text: str,
        asker: Asker,
        fallback: Sequence[str],
        utterances: tuple[Utterance, ...],
        arrived: Seconds,
        released: Seconds | None,
        taken: Seconds,
        dialog: SessionQuestion | SpokenAnswer | None,
    ) -> str | None:
        """One turn of the brain's, and its one event; `fallback` is what hands says as written if the brain cannot take it,
        and `utterances` what the turn says of the sessions. `released` is when the user let go of the key on the words
        the turn asks, None for a turn not asked aloud, and `taken` when the turn left its queue. Returns why the turn
        failed, None where it did not."""
        return await self._event(
            partial(self._typed, text, asker, fallback, utterances, arrived, released, taken, dialog), begun(self._clock)
        )

    async def _event(self, turn: Callable[[], Awaitable[str | None]], began: Begun) -> str | None:
        # [LAW:nothing-unseen] every turn passes through here, whoever asked it, a turn nobody did included, and however it ends.
        with unit("voice.turn", self._record, began, COUNTS):
            return await turn()

    def _begin(self, asker: Asker, utterances: tuple[Utterance, ...], span: Span, since: Seconds) -> _Turn:
        """A turn of the stage's, speaking from the start: its words, and its acknowledgement, which only a turn the user
        asked and has heard nothing of is given (`_Turn.unheard`)."""
        turn = _Turn(asyncio.Queue(), [], asker, utterances, span, since, Epoch(self._clock.wall().timestamp()))
        turn.speaking = asyncio.create_task(self._speak(turn), name="the brain's words")
        turn.acknowledging = asyncio.create_task(self._acknowledge(turn), name="the turn's acknowledgement")
        return turn

    async def _typed(
        self,
        text: str,
        asker: Asker,
        fallback: Sequence[str],
        utterances: tuple[Utterance, ...],
        arrived: Seconds,
        released: Seconds | None,
        taken: Seconds,
        dialog: SessionQuestion | SpokenAnswer | None,
    ) -> str | None:
        destination = asker.reply_to if isinstance(asker, UserAsked) else None
        pending = self._untold
        self._untold = []
        telling = self._clock.now()
        notes: list[str] = []
        retained: list[tuple[ReplyTo, str]] = []
        cuts = 0
        for owner, item in pending:
            if isinstance(item, _BargeIn):
                by_listener = await _interruption_notes(item)
                cuts += 1
            else:
                by_listener = {owner: item}
            for listener, words in by_listener.items():
                if listener is None or listener == destination:
                    notes.append(words)
                elif words:
                    retained.append((listener, words))
        # Barge-ins arriving while earlier reads settled are later than every retained note.
        for listener, words in reversed(retained):
            self._remember(listener, words, first=True)
        note = _notes(*notes)
        annotate(barge_ins_told=cuts, told_ms=_ms(self._clock.now() - telling))
        # After the words, so a turn of the user's never opens with [hands], which marks a message as hands' own.
        choices = decision_note(dialog) if isinstance(dialog, SpokenAnswer) else ""
        typed = _notes(text, _seen(asker), choices, note)
        # What is typed into the brain for the turn, as it is typed.
        annotate(asked=typed)
        turn = self._turn = self._begin(asker, utterances, here(), _since(arrived, released))
        turn.dialog = dialog
        asked = asyncio.ensure_future(self._brain.ask(typed, lambda permission: self._put(turn, permission)))
        return await self._turn_of(turn, asked, text, note, fallback, arrived, released, taken)

    def _unawaited(self, running: ClaudeTurn) -> _Turn:
        """A turn Claude Code opened that no turn of hands' waits on, from its first request: spoken as any turn is,
        through the one event every turn has, ending as its turn of `ClaudeTurns` does."""
        with continuing(None):
            began = begun(self._clock)
        now = self._clock.now()
        turn = self._begin(Unawaited(running.opener), (), began.span, now)
        run = partial(self._turn_of, turn, running.ended, "", "", (), now, None, now)

        async def event() -> str | None:
            with continuing(None):
                return await self._event(run, began)

        self._unawaited_runs.add(task := asyncio.create_task(event(), name="a turn nobody waits on"))
        task.add_done_callback(self._ran)
        return turn

    def _ran(self, task: "asyncio.Task[str | None]") -> None:
        self._unawaited_runs.discard(task)
        if not task.cancelled() and (error := task.exception()) is not None:
            # [LAW:no-silent-failure] its event says it failed; this says it where no asker waits to hear it.
            logger.opt(exception=error).error(f"a turn nobody waited on failed: {error!r}")

    def _facing(self) -> _Turn | None:
        """The turn the user is in: the one whose requests leave now, or else the one asked of the brain, not yet heard."""
        return self._running if self._running is not None else self._turn

    def desk_busy(self) -> bool:
        """Include a queued question, its screen read, and a spoken action that bypasses the model."""
        # [LAW:one-source-of-truth] read the queue and the turn being served. A tool can
        # keep the turn open long after the last text or audio reached the desk.
        if any(_destination(item) == "desk" for item in self._words):
            return True
        if self._serving != "desk":
            return False
        return self._turn is None or not self._turn.interrupted

    def desk_turn_id(self) -> str | None:
        """The same identity the speaker will see on this turn's lines."""
        turn = self._facing()
        return turn.span.traceparent if turn is not None and turn.reply_to in ("desk", None) else None

    async def _turn_of(
        self,
        turn: _Turn,
        asked: "asyncio.Future[BrainEnded] | asyncio.Future[BrainAnswered]",
        text: str,
        note: str,
        fallback: Sequence[str],
        arrived: Seconds,
        released: Seconds | None,
        taken: Seconds,
    ) -> str | None:
        asker, spoken = turn.asker, turn.spoken
        # When the brain ended the turn, or it was stopped: set before anything reads it, however the turn ends.
        ended = taken
        try:
            try:
                await asyncio.wait({asked})
            finally:
                if self._turn is turn:
                    self._turn = None
                if self._running is turn:
                    self._running = None
                if turn.running is not None and self._turns.get(turn.running) is turn:
                    del self._turns[turn.running]
                ended = self._clock.now()
                # [LAW:no-ambient-temporal-coupling] nothing acknowledges a turn once it is over.
                turn.acknowledging.cancel()
                turn.over()
            await asyncio.wait({turn.speaking})
            if (
                isinstance(turn.dialog, SessionQuestion)
                and self._directed is not None
                and not turn.interrupted
                and asked.exception() is None
                and isinstance(completed := asked.result(), BrainAnswered)
                and completed.error is None
                and (wording := turn.reply.strip())
            ):
                await self._floor.wait()
                if presentation := self._directed.question(turn.dialog, wording):
                    destination, line = presentation
                    turn.spoken.append(line.text)
                    await self.push_frame(
                        line_frame(line, reply_to=destination, turn_id=turn.span.traceparent, append_to_context=False)
                    )
            # [LAW:single-enforcer] a refusal the user heard asked is never left to silence, whatever the model did after it.
            refusals = tuple(brain_refused(permission) for permission in turn.unacknowledged)
            annotate(refusals=refusals)
            await self._say_fallback(turn, refusals)
            # Said by hands, as each call handed it to say; to nobody once the user spoke over the turn, which the barge-in
            # that stopped it tells the brain.
            for readback in () if turn.interrupted else turn.readbacks:
                await self._say(turn, line_frame(readback))
        finally:
            # [LAW:nothing-unseen] what the turn did is on its event however it ended, a turn cancelled mid-way included.
            self._account(turn, asker, arrived, released, taken, ended)
        # A brain that failed the turn itself has no answer to read.
        failure = None if asked.exception() is not None else _failed(turn, asked.result(), self._tools)
        stopped = asked.exception() is None and isinstance(asked.result(), BrainStopped)
        # [LAW:no-ambient-temporal-coupling] An older reply can finish after the next press.
        # Only the actual model exchange for this desk recording can answer the guide's check.
        if (
            isinstance(asker, UserAsked) and asker.reply_to == "desk" and asker.clip is not None
            and self.desk_turn is not None and self.desk_turn.number == asker.clip.number
        ):
            result: DeskOutcome
            if turn.interrupted or stopped:
                result = "interrupted"
            elif failure is not None and isinstance(failure.fact, ModelUnreachable):
                result = "offline"
            elif failure is not None or asked.exception() is not None or not turn.exchanges or not turn.reply.strip():
                result = "failed"
            else:
                result = "answered"
            self.desk_turn = replace(self.desk_turn, outcome=result)
        annotate(failed=None if failure is None else failure.fact, stopped=stopped, held_reply=turn.held_reply)
        if (error := asked.exception()) is not None:
            failed = f"the brain failed a turn: {error}"
            # [LAW:no-silent-failure] said as the turn's failure whatever failed it: a brain that is gone also stops the run
            # from its own watch, but one that never took the turn, or could not be typed into, is still running.
            fail(failed)
            # A turn the brain never took did not tell it what it was typed with: the turn after it does, ahead of all that
            # happened since. One it spoke in took that, and was cut where the user stopped hearing it.
            # [LAW:one-source-of-truth] what the user heard of a turn they spoke over is the speaker's to say, not the words it was handed.
            if turn.interrupted or spoken:
                self._leave(asker, FAILED_AFTER if turn.interrupted else _broken_off("".join(spoken)))
            else:
                self._remember(turn.reply_to, note, first=True)
            await self._say_fallback(turn, fallback)
            # [LAW:single-enforcer] a failure is spoken as the turn's words are (`_heard`): never for a turn nobody asked
            # under do not disturb. It is the turn's event's either way.
            if await self._heard(turn):
                await self.push_error_frame(
                    TurnFailed(error=failed, reply_to=turn.reply_to, turn_id=turn.span.traceparent, clip=turn.clip)
                )
            return failed
        elif failure is not None:
            # [LAW:no-silent-failure] said as an error from the model's stage, which the system channel words. No category:
            # Pipecat takes an invalid request or a refused login as permanent and stops the stage, and the brain goes on.
            self._leave(asker, FAILED_AFTER if turn.interrupted else failure.note)
            fail(failure.error)
            await self._say_fallback(turn, fallback)
            if await self._heard(turn):
                await self.push_error_frame(
                    TurnFailed(
                        error=failure.error,
                        exception=ModelFault(failure.fact),
                        reply_to=turn.reply_to,
                        turn_id=turn.span.traceparent,
                        clip=turn.clip,
                    )
                )
            return failure.error
        match stopped and not turn.held_reply:
            case True:
                # Stopped before Claude Code held any of its reply, the turn is gone from the brain's history, every reply
                # asked again included: what was asked in it is told it, and what the user heard of it, which the speaker
                # says where the user spoke over it. The note typed with it spoke of the turn before, which the user's stop
                # has left behind: it is not told again.
                self._leave(asker, _stopped_unkept(asker, text, "" if turn.interrupted else "".join(spoken)))
            case False:
                # The brain's history holds the replies asked again, never the broken ones: what the user heard of one is
                # told it with its next turn, unless the reply asked again opened with it.
                self._leave(
                    asker,
                    _notes(
                        *(_asked_again(broken.heard) for broken in turn.broken if broken.heard and not broken.repeated)
                    ),
                )
        return None

    def _leave(self, asker: Asker, note: str) -> None:
        """What the next turn typed tells the brain of this one. [LAW:one-source-of-truth] the note belongs to the turn
        that typed the one before it: a turn nobody waited on typed none, and leaves the note as it found it."""
        match asker:
            case UserAsked() | HandsAsked():
                self._remember(asker.reply_to if isinstance(asker, UserAsked) else None, note)
            case Unawaited():
                pass

    def _account(
        self, turn: _Turn, asker: Asker, arrived: Seconds, released: Seconds | None, taken: Seconds, ended: Seconds
    ) -> None:
        """The turn's event: how long the user waited for its first word and where the time went, what it said, and each
        call its replies made, as a part of it. Its round trips to the model are the proxy's records of its requests."""
        # [LAW:nothing-unseen] whether anyone waited on it, what opened it in Claude Code, how its end was found to be
        # its turn's, and, for hands' words filed into a turn Claude Code opened itself, which turn said them.
        running = turn.running if turn.joined is None else turn.joined.running
        annotate(
            origin="unawaited" if isinstance(asker, Unawaited) else "awaited",
            opener=None if running is None else running.opener,
            matched=None if running is None else running.matched,
            joined=None if turn.joined is None else turn.joined.span.span_id,
            withheld="".join(turn.withheld),
            asker=asker,
            exchanges=tuple(turn.exchanges),
            text="".join(turn.spoken),
            readbacks=tuple(readback.text for readback in turn.readbacks),
            broken=tuple(turn.broken),
            interrupted=turn.interrupted,
            # The wait, then where it went: transcribing what was said, waiting behind the turn before it, and the rest,
            # from the turn leaving its queue to its first word: what was left of reading the screen (the asker's read_ms
            # is the whole read, begun as the words arrived), then the model's and its tools', as its parts show.
            waited_ms=None if turn.first_word is None else _ms(turn.first_word - turn.since),
            # Each line hands said in the turn, its acknowledgement and its answers to words said behind it, and how long
            # the user had waited for it.
            asides=tuple(turn.asides),
            transcribed_ms=None if released is None else _ms(arrived - released),
            queued_ms=_ms(taken - arrived),
        )
        count(
            round_trips=len(turn.exchanges),
            tools=len(turn.tools),
            refused=turn.refused,
            barge_ins=turn.barge_ins,
            silence_refused=turn.silence_refused,
        )
        self._spans.ended(turn.tools)
        for call, ran in turn.tools.items():
            # A call whose result never left ran until the turn ended without it.
            outcome = "cancelled" if ran.answered is None else "failed" if ran.is_error else "ok"
            child(
                "tool.call",
                ran.span,
                ran.at,
                _ms((ended if ran.answered is None else ran.answered) - ran.ran),
                outcome,
                call=call,
                tool=ran.tool,
            )

    async def _say_fallback(self, turn: _Turn, fallback: Sequence[str]) -> None:
        """What hands had for the brain to tell, said as written since the brain did not: a system fact, kept out of the replies the audit log records."""
        for line in fallback:
            await self._say(turn, line_frame(hands_says(line), append_to_context=False))

    def _floor_open(self) -> Awaitable[bool]:
        return self._floor.wait()

    async def _say(self, turn: _Turn, line: LineFrame) -> None:
        """Says a line of hands' own after a turn, once hands has the floor: never over the user. An interruption after it
        is handed on flushes it with everything else on its way to the speaker."""
        await self._floor.wait()
        line.reply_to, line.turn_id, line.clip = turn.reply_to, turn.span.traceparent, turn.clip
        await self.push_frame(line)

    def _put(self, turn: _Turn, asked: Asked) -> None:
        """Puts a permission the brain holds to the user, after what the turn has said so far."""
        if turn is not self._turn:
            # The stage stopped asking this turn, so nothing would put it to the user or hear their answer.
            asked.settle(Deny(NOBODY))
            return
        # [LAW:one-source-of-truth] put by the turn that says what this one asked, the one turn speaking for it.
        turn = turn.joined if turn.joined is not None else turn
        if turn.interrupted:
            # Nothing more of the turn is said, so they would never hear it asked.
            asked.settle(Deny(BARGED_IN))
            return
        if isinstance(turn.reply_to, ClientCall) and self._when_gone is not None:
            gone = self._when_gone(turn.reply_to)

            def refuse(_gone: asyncio.Future[None]) -> None:
                asked.settle(Deny("the call that requested this permission has ended"))

            if gone.done():
                refuse(gone)
                return
            gone.add_done_callback(refuse)
            # An answer frees the departure watch while the call is still up.
            asked.replying.add_done_callback(lambda _: gone.remove_done_callback(refuse))
        turn.asked.append(asked)
        turn.point(asked)

    async def _reply(self, turn: _Turn, under_way: bool) -> None:
        """Starts or ends the turn's reply for whatever hears it."""
        # [LAW:no-ambient-temporal-coupling] noted ahead of the frame that says so, with nothing awaited between: a
        # barge-in the turn goes on through starts again only a reply that has not ended.
        turn.replying = under_way
        await self.push_frame(
            ReplyStarted(reply_to=turn.reply_to, turn_id=turn.span.traceparent, clip=turn.clip)
            if under_way
            else LLMFullResponseEndFrame()
        )

    async def _speak(self, turn: _Turn) -> None:
        words = await self._take(turn)
        # [LAW:dataflow-not-control-flow] the turn's words are taken as ever, and none is handed to the speaker until the
        # turn is heard: asked as each comes, so hands' words filed into a turn nobody waited on are answered aloud.
        while not await self._heard(turn):
            turn.withholding = True
            match words:
                case None:
                    return
                case str():
                    turn.withheld.append(words)
                case _Close() | Asked() as point:
                    # Nothing of it is played, so it is reached as it is taken: no barge-in finds it still to hear.
                    turn.reach(point)
                case _Aside(line=line, since=since):
                    # Hands' answer to the user's own words, which do not disturb holds nothing of: said, alone.
                    turn.asides.append((line, _ms(self._clock.now() - since)))
                    await self._floor.wait()
                    await self.push_frame(
                        line_frame(hands_says(line), append_to_context=False, reply_to=words.reply_to, clip=words.clip)
                    )
            turn.in_hand = None
            words = await self._take(turn)
        turn.withholding = False
        # [LAW:no-ambient-temporal-coupling] the reply starts with the first thing the turn says, not with the turn: a turn
        # typed behind one Claude Code opened itself says nothing until that one has ended, so no two replies interleave.
        await self._floor.wait()
        await self._reply(turn, True)
        while words is not None:
            turn.in_hand = None
            match words:
                case str():
                    turn.spoken.append(words)
                    # The brain's own words after a refusal are its acknowledgement of it.
                    if has_words(words):
                        turn.unacknowledged.clear()
                    await self.push_frame(ReplyText(words, clip=turn.clip))
                case _Aside(line=line, since=since):
                    turn.asides.append((line, _ms(self._clock.now() - since)))
                    # Kept out of the replies the audit log records: the brain never said it.
                    await self._aside(
                        turn,
                        line_frame(hands_says(line), append_to_context=False, reply_to=words.reply_to, clip=words.clip),
                    )
                    await self._reply(turn, True)
                case _Close() | Asked() as point:
                    await self._point(turn, point)
            words = await self._handed(turn)
        # Not on a barge-in, which cancels this: an end would have TTS say the sentence the user spoke over.
        await self._reply(turn, False)

    async def _heard(self, turn: _Turn) -> bool:
        """Whether what a turn says is spoken: always for a turn someone asked, and for one nobody asked once hands' words
        are filed into it (`ClaudeTurn.awaited`); else unless do not disturb is on, which holds everything it would say unprompted."""
        match turn.asker:
            case UserAsked() | HandsAsked():
                return True
            case Unawaited():
                if turn.running is not None and turn.running.awaited:
                    return True
                # Read once a turn: the setting as the turn began to speak holds for all it says.
                if turn.do_not_disturb is None:
                    turn.do_not_disturb = (await set_to(self._aloud)).do_not_disturb != "off"
                return not turn.do_not_disturb

    async def _take(self, turn: _Turn) -> str | _Point | _Aside | None:
        """What the turn says next, off `said` and into `in_hand` in one step: an interruption that cancels the speaker anywhere before
        the word is spoken or withheld still finds it there."""
        turn.in_hand = await turn.said.get()
        return turn.in_hand

    async def _handed(self, turn: _Turn) -> str | _Point | _Aside | None:
        """What the turn hands on next, once hands has the floor: nothing of it is said while the user speaks."""
        words = await self._take(turn)
        await self._floor.wait()
        return words

    async def _point(self, turn: _Turn, point: _Point) -> None:
        """Says a point of the brain's: the end of a text block, or the question it asks, while that is still open, then
        the point's Marker, behind which a question waits for its answer."""
        # Read once. One settled before its turn came to be said, by its hook's day ending, the turn's end, or an answer,
        # asks nothing, and its Marker plays behind what is ahead of it.
        question = point if isinstance(point, Asked) and point.open else None
        # The reply so far ends first, so what TTS holds of it is said ahead of the Marker: a text block's last sentence as
        # the block closes, never held back for words that come after a call.
        receipt = PlaybackReceipt(when_played=partial(turn.heard_question, question)) if question is not None else None
        match question:
            case Asked(permission=permission):
                line = line_frame(hands_says(brain_asks(permission)), reply_to=turn.reply_to, clip=turn.clip)
                line.receipt = turn.question_audio = receipt
                await self._aside(turn, line)
            case None:
                await self._reply(turn, False)

        # [LAW:no-ambient-temporal-coupling] The receipt makes a question answerable as its last sample plays.
        # The marker releases one whose audio never arrived.
        await self.push_frame(Marker(partial(turn.reach, point, receipt)))
        match question:
            case Asked(permission=permission) as asked:
                # One question at a time, so what the user answers is the question they heard last.
                decision = await asked.decided()
                turn.question_audio = None
                # Owed only for a question the user heard to its end: one cut off or never reached they cannot take
                # for the work done. Said once, however often the brain asked it again in silence. A refusal that ends
                # the turn, because hands stopped it or broke, is a refusal they heard asked all the same.
                if turn.heard is asked and isinstance(decision, Deny | DenyAndInterrupt):
                    turn.refused += 1
                    if permission not in turn.unacknowledged:
                        turn.unacknowledged.append(permission)
            case None:
                pass
        await self._reply(turn, True)

    async def _aside(self, turn: _Turn, line: LineFrame) -> None:
        """Says a line of hands' own in the turn, as a sentence of its own once the brain's words before it are: the response
        so far ends first, so what TTS holds of it is said ahead of the line."""
        await self._reply(turn, False)
        line.turn_id = turn.span.traceparent
        await self.push_frame(line)

    def _barge_in(self, answering: Asked | None) -> "_Turn | None":
        """Stops the turn in flight being spoken, if the user barged in while something the brain said or asked was still
        to be heard, and nothing of the brain's: its turn runs on to its own end, said to nobody. Returns the turn the barge-in
        stopped, None where it stopped none."""
        turn = self._facing()
        # A turn with nothing of the brain's still to be heard is not spoken over: the user's words follow it as the next
        # turn, as they do one none of whose requests has left. One that asks the user a permission they heard is waiting
        # on what they say: their words answer it, and stop nothing.
        if turn is None or turn.interrupted:
            return None
        if not turn.to_hear or answering is not None:
            turn.barge_ins += 1
            return None
        turn.interrupted = True
        # Cancelled before anything else runs, so no word of the turn follows the barge-in down the pipeline.
        turn.speaking.cancel()
        # None of them was heard to its end, or the user's words would have answered it: now none can be.
        for asked in turn.asked:
            asked.settle(Deny(BARGED_IN))
        # The user is speaking: what they say is the next turn, which the brain answers knowing what was refused.
        turn.unacknowledged.clear()
        return turn

    def route(self, sent: Sent) -> Route:
        """Where a request of the brain's goes, as Kept passes it on: each of a turn's own requests with hands' tail on it, and
        the next one after stay_silent held."""
        # [LAW:single-enforcer] every request Claude Code sends for the brain is final, whatever its kind and whether a turn
        # asked it: asked again, Claude Code would keep the user waiting minutes on its retries, and a spent limit it
        # would wait out to continue the task on its own at the reset, hours on, with nobody asking (hands-wire-zi2).
        # A side question's own request is hands', and Kept never routes it here.
        # A request the brain makes while a turn is asked of it, a subagent's or a fork's among them, is that turn's part.
        if not isinstance(sent.kind, MainTurn):
            facing = self._facing()
            return Send(refusal="final", span=root(self._clock) if facing is None else within(self._clock, facing.span))
        turn = self._of(self._brain.current())
        if turn is None:
            # [LAW:no-silent-failure] the brain asked the model something with no turn written to it: heard, never spoken.
            logger.warning(
                f"the brain sent a main turn (exchange {sent.exchange}) with no turn asked of it; nothing it says will be spoken"
            )
            return Send(refusal="final", span=root(self._clock))
        now = self._clock.now()
        carried = tool_answers(sent.body)
        # A call's result leaving is the end of its run, whether the request carrying it goes on or is answered by hands.
        for answer in carried:
            if (ran := turn.tools.get(answer.call)) is not None and ran.answered is None:
                ran.answered, ran.is_error = now, answer.is_error
        # Only the calls this turn's last reply opened: a request carries every result of the brain's history.
        answers = [
            (answer.call, self._tools.get(turn.calls[answer.call]), _result(answer))
            for answer in carried
            if answer.call in turn.calls
        ]
        # Said by hands once the brain's own words are, whatever the model does next: what a call of hands' own tools hands
        # it to say. What any other returns is the brain's to read, whatever its shape.
        turn.readbacks.extend(
            replace(readback, receipt=self._spans.readback_receipt(call))
            for call, tool, result in answers
            if tool is not None and result is not None and (readback := said_back(result)) is not None
        )
        held = whole([tool is not None and result is not None and silent(tool, result) for _, tool, result in answers])
        # [LAW:single-enforcer] a turn that acted is not let close on stay_silent with nothing heard after what it did: the
        # model is asked on, told to say what it did. Once: a second time, it is held, and the turn's end fails it.
        refusing = held and turn.owes_word(self._tools) and not turn.silence_refused
        # A request asked again whole, after a reply that broke before any block of it finished, repeats the one before it.
        owed = refusing or (not streams(sent.body) and turn.owing)
        if not held or owed:
            turn.silence_refused += refusing
            turn.owing = owed
            turn.exchanges.append(sent.exchange)
            # [LAW:no-ambient-temporal-coupling] the reply it asks again for is all heard by now: the proxy tells each byte
            # before Claude Code reads it, and Claude Code asks again only once it has read the break.
            if not streams(sent.body):
                # Heard by nobody once the user spoke over the turn: nothing of it is said from there on.
                turn.broken.append(Broken(sent.exchange, "" if turn.interrupted else turn.reply))
            turn.opening, turn.calls, turn.failure, turn.reply = {}, {}, None, ""
            # Refused once is the turn's failure, said at once rather than after Claude Code's retries. The proxy's
            # record of the request is the turn's round trip to the model: a span inside the turn's.
            return Send(
                (*[Tail(OWED)] * owed, Tail(self._tail())), refusal="final", span=within(self._clock, turn.span)
            )
        return Synthesize(SILENT, within(self._clock, turn.span))

    def _of(self, running: ClaudeTurn | None) -> _Turn | None:
        """The turn of the stage's whose request this is: the one already running `running`, the turn of Claude Code's
        the brain runs now, or else the one it opens, which is the turn asked of the brain where hands' words opened it,
        and one nobody waits on where Claude Code opened it itself. [LAW:one-source-of-truth] which of Claude Code's turns
        runs is the brain's `ClaudeTurns` to say, never this stage's own state."""
        if running is None:
            return None
        asked = self._turn
        turn = self._turns.get(running)
        if asked is not None and running is self._brain.answering():
            if turn is None:
                # The turn asked, heard in the turn of Claude Code's that answers it: its own words opened it, or wait
                # to run as it behind a turn told, whichever turn it was heard in before.
                if asked.running is not None and self._turns.get(asked.running) is asked:
                    del self._turns[asked.running]
                turn, asked.running, asked.joined = asked, running, None
                self._turns[running] = asked
            elif turn is not asked:
                # [LAW:nothing-unseen] filed into a turn Claude Code opened itself: that turn says what they asked.
                asked.joined = turn
                turn.dialog = asked.dialog
                if isinstance(asked.dialog, SpokenAnswer) and isinstance(asked.asker, UserAsked):
                    turn.joined_listener = asked.asker
        elif turn is None:
            turn = self._unawaited(running)
            turn.running, self._turns[running] = running, turn
        self._running = turn
        return turn

    async def _acknowledge(self, turn: _Turn) -> None:
        """Acknowledges the turn once its tool work has run its time, however many calls it took, if the user has heard
        nothing of it: they hear it was taken, rather than silence until its answer."""
        await turn.working.wait()
        await self._clock.sleep(ACKNOWLEDGE_SECONDS)
        if turn.unheard():
            turn.aside(_Aside(next(self._acknowledgements), turn.since, turn.reply_to, turn.clip))

    def work(self) -> BrainWork:
        """What the brain is doing now: the turn in flight, if any, and each call its replies made that is still running,
        as heard on the wire. [LAW:effects-at-boundaries] read from what the stage holds; nothing is asked of the brain."""
        match self._facing():
            case None:
                return Idle()
            case turn:
                running = (
                    Running(self._called(call.tool), call.input, Epoch(call.at.timestamp()))
                    for call in turn.tools.values()
                    if call.answered is None
                )
                return Working(turn.span.span_id, turn.started_at, tuple(running))

    def stop(self, turn: str) -> StopOutcome:
        """Stops the turn in flight if it is `turn`, the one whose work was shown: never another the brain went on to."""
        match self._facing():
            case None:
                return NotWorking()
            case _Turn(span=span) if span.span_id != turn:
                return AlreadyEnded()
            case facing:
                # [LAW:one-source-of-truth] the turn of Claude Code's shown is the one stopped: for the turn asked, the one
                # the brain says answers it, heard on the wire yet or not.
                running = self._brain.answering() if facing is self._turn else facing.running
                return Stopping() if self._brain.interrupt(running) else NotWorking()

    def _called(self, tool: str) -> str:
        """A tool as the user knows it: one of hands' own by its own name, any other as the model called it."""
        return self._tools[tool].tool.name if tool in self._tools else tool

    def hear(self, observed: Observed) -> None:
        turn = self._running
        if turn is None:
            return
        now = self._clock.now()
        # [LAW:dataflow-not-control-flow] any block of the turn's own reply ending, whatever block it is.
        turn.held_reply = turn.held_reply or (
            isinstance(observed, Heard)
            and isinstance(observed.event, BlockStopped)
            and observed.exchange in turn.exchanges
        )
        match observed:
            # Said as it arrives. A reply the API breaks once a block of it is finished is not asked for again; the turn
            # ends in StopFailure, with the broken reply kept out of the brain's history (hands-wire-6ic.6dz).
            # One broken before then is asked again without a stream: the reply asked again goes on from where
            # the user stopped hearing the broken one when it opens as that did, and is said whole when it does not.
            case Heard(exchange=exchange, event=BlockStarted(index=index, block={"type": "text"})) if (
                exchange in turn.exchanges
            ):
                turn.ahead = turn.between
                # Opened, or gone on with, where a retry carries on with the block a broken reply left streaming.
                turn.voicing = (exchange, index)
            case Heard(exchange=exchange, event=TextDelta(text=text)) if exchange in turn.exchanges:
                again = next(
                    (
                        at
                        for at, broken in enumerate(turn.broken)
                        if not turn.reply
                        and broken.retry == exchange
                        and broken.heard
                        and text.startswith(broken.heard)
                    ),
                    None,
                )
                # [LAW:one-source-of-truth] Keep just the current question's reply for a single
                # labelled line. An earlier notification on the same turn streams independently.
                match again:
                    case _ if isinstance(turn.dialog, SessionQuestion) and self._directed is not None:
                        pass
                    case int():
                        turn.broken[again] = replace(turn.broken[again], repeated=True)
                        turn.said.put_nowait(text.removeprefix(turn.broken[again].heard))
                    case None:
                        turn.said.put_nowait(turn.ahead + text)
                turn.reply += text
                turn.ahead, turn.between = "", "\n\n"
                turn.replied = turn.replied or has_words(text)
                # The first word the user waited for: none heard after they spoke over the turn is said to them.
                if has_words(text) and turn.first_word is None and not turn.interrupted:
                    turn.first_word = now
            case Heard(
                exchange=exchange,
                event=BlockStarted(index=index, block={"type": "tool_use", "id": str() as call, "name": str() as name}),
            ) if exchange in turn.exchanges:
                # A block that is not text ends the one streaming, which only a retry opening with a call leaves open.
                turn.close()
                turn.opening[index] = _Opening(call, name)
                turn.replied = True
            case Heard(exchange=exchange, event=JsonDelta(index=index, partial_json=partial)) if (
                exchange in turn.exchanges and index in turn.opening
            ):
                turn.opening[index].json += partial
            case Heard(exchange=exchange, event=BlockStarted(block={"type": "thinking" | "redacted_thinking"})) if (
                exchange in turn.exchanges
            ):
                # Thinking opens a reply, ahead of what it says: a retry's text after it goes on with the block left open.
                pass
            case Heard(exchange=exchange, event=BlockStarted()) if exchange in turn.exchanges:
                turn.close()
            # Claude Code runs a call once its block is whole, before the reply's last byte, and hands hears each byte
            # before Claude Code does: the call is running from here on.
            case Heard(exchange=exchange, event=BlockStopped(index=index)) if (
                exchange in turn.exchanges and index in turn.opening
            ):
                opened = turn.opening.pop(index)
                turn.calls[opened.call] = opened.tool
                ran = turn.tools[opened.call] = _Call(
                    opened.tool,
                    tool_input(opened.tool, opened.json),
                    now,
                    self._clock.wall(),
                    within(self._clock, turn.span),
                )
                response = turn.dialog if isinstance(turn.dialog, SpokenAnswer) else None
                self._spans.opened(
                    opened.call, ran.span, ReplyAddress(turn.reply_to, turn.span.traceparent, turn.clip, response, ran.on_speech)
                )
                turn.working.set()
            case Heard(exchange=exchange, event=BlockStopped(index=index)) if turn.voicing == (exchange, index):
                turn.close()
            # [LAW:one-source-of-truth] why a turn failed is the wire's wherever the wire names it (`_why`): the head of its latest answer, heard before Claude Code reads any of it, or an API the proxy could not reach,
            # told before its 502. Its own requests are held final, so Claude Code asks once; a 401 it asks again after
            # refreshing its login: the latest request's is the turn's. One that failed in Claude Code before any answer came is the
            # StopFailure's to name (`_failed`).
            case Answering(exchange=exchange, status=status, limit=limit) if exchange in turn.exchanges:
                turn.failure = limit or _cause(status)
            case Exchanged(exchange=exchange, reply=Unreached()) if exchange in turn.exchanges:
                turn.failure = ModelUnreachable()
            case _:
                pass


def _why(
    wire: ModelUnreachable | UsageLimitReached | ModelFailed | None, ended: StopFailed | LoginExpired
) -> ModelFact:
    """[LAW:single-enforcer] why a turn Claude Code ended failed: the cause the wire named, wherever it named one, but for
    a refused authentication its StopFailure says was an expired login, the 401 a refresh that failed leaves on the wire.
    The request was refused, and the expired login is why it could not be recovered, which carries hands' fix."""
    match (wire, ended):
        case (ModelFailed(category=ErrorCategory.AUTHENTICATION), LoginExpired()) | (None, _):
            return ended
        case (cause, _):
            return cause


def _cause(status: int) -> ModelFailed | None:
    """The cause an answer's status names, or None for one Pipecat has no category for: a 200 whose reply broke names no
    cause, and saying it as 'unknown' would stand in for the StopFailure that does."""
    match classify_http_status_code(status):
        case ErrorCategory.UNKNOWN:
            return None
        case category:
            return ModelFailed(category)


def _since(arrived: Seconds, released: Seconds | None) -> Seconds:
    """When the user's wait began: the end of their words where they spoke them, and when hands handed them over where not."""
    return arrived if released is None else released


def _ms(seconds: Seconds) -> float:
    return round(seconds * 1000, 3)


@dataclass(frozen=True)
class _Failure:
    """What a turn the brain finished failed of: the stage's error, the fact it is, and the note the brain's next turn carries."""

    error: str
    fact: ModelFact
    note: str


def _failed(turn: _Turn, ended: BrainEnded, tools: Mapping[str, ServedTool]) -> _Failure | None:
    """What a turn the brain finished failed of; None for one that did not, or one the user stopped, which ends as they asked."""
    match ended:
        case BrainStopped():
            return None
        case BrainAnswered(error=StopFailed() | LoginExpired() as error):
            diagnosis = error.diagnostic()
            return _Failure(
                f"the brain's turn ended in error: {diagnosis}",
                _why(turn.failure, diagnosis),
                _broken_off("".join(turn.spoken)),
            )
        case BrainAnswered():
            pass
    if turn.empty():
        # An empty reply is a whole one, kept in the brain's history: there is nothing broken off to tell it of.
        return _Failure("the brain's reply was empty", ModelReplyEmpty(), "")
    if not turn.exchanges and turn.joined is None and turn.unheard():
        # [LAW:no-silent-failure] the user's turn had no request of its own heard, and was not joined to a turn Claude Code
        # opened, which answers it and is judged on its own; nor one they spoke in, whose words are answered by the next
        # turn. Nothing answered it, so the user hears that it failed, not that the model answered with nothing. A turn Claude
        # Code closes with no request on purpose, such as a local command, is said the same way: no answer came for it.
        return _Failure("the brain ended the user's turn without a request of its own", ModelUnanswered(), "")
    if turn.owes_word(tools):
        # [LAW:no-silent-failure] a turn that acted and closed on nothing, by an empty reply or a stay_silent it was already
        # refused once, ends heard as failed rather than as silence the user takes for nothing done.
        return _Failure("the brain acted and said nothing of it", ModelActedUntold(), ACTED_UNTOLD)
    return None


def _seen(asker: Asker) -> str:
    """What the brain is told beside a turn of what the user could see as they asked it; nothing beside hands' own."""
    match asker:
        case UserAsked(front=front, modality=modality):
            return beside(front, modality)
        case HandsAsked() | Unawaited():
            return ""


def _stopped_unkept(asker: Asker, asked: str, heard: str) -> str:
    """The note that tells the brain of a turn stopped before Claude Code held any of its reply, which its history keeps
    nothing of: what was asked in it, by whom, and what the user heard of it, where anything."""
    match asker:
        case UserAsked():
            lost = f'what the user asked in it: "{asked}"'
        case HandsAsked():
            lost = f'what hands told you in it: "{asked}"'
        case Unawaited():
            lost = "what you were answering in it"
    said = f' The user heard you say "{heard}" before they stopped it.' if heard else ""
    return f"[hands] The user stopped your last turn, so your history does not hold {lost}.{said} Do not act on it unless the user asks."


def _broken_off(spoken: str) -> str:
    """The note that tells the brain what the user heard of a turn broken off before its end; none when nothing of it was said."""
    return (
        f'[hands] Your last turn was broken off. The user heard you say "{spoken}", then that it failed. Mention this only if the user asks.'
        if spoken
        else ""
    )


def _barge_in_note(bookmark: Bookmark, words: str, readbacks: Sequence[Labelled]) -> str:
    """The note that tells the brain the user spoke over its last turn, which stopped it: what they heard and did not of
    it (`_heard_of`), the turn's words the speaker was never handed and the readbacks of its calls among what they did not."""
    return f"[hands] The user spoke over you, and nothing more was said aloud.{_heard_of(bookmark, words, readbacks)}"


def _cut_note(bookmark: Bookmark) -> str:
    """The note that tells the brain of a barge-in that stopped no turn: what it cut off, if it cut anything. Nothing is
    said of what was said aloud after it, which a turn still running goes on to say."""
    return f"[hands] The user cut in.{_heard_of(bookmark, '', ())}" if bookmark.at < len(bookmark.lines) else ""


async def _interruption_notes(interruption: _BargeIn) -> dict[ReplyTo | None, str]:
    readings = await interruption.readings
    notes = {listener: _cut_note(mark) for listener, mark in readings.items() if mark.at < len(mark.lines)}
    turn = interruption.stopped
    if turn is not None:
        mark = readings.get(turn.reply_to, Bookmark((), 0))
        notes[turn.reply_to] = _barge_in_note(mark, "".join((*turn.spoken, *_left(turn))), turn.readbacks)
    return notes


def _heard_of(bookmark: Bookmark, words: str, readbacks: Sequence[Labelled]) -> str:
    """What the user heard and did not of a reading cut off: the last line they heard, if it holds one, and the rest of
    it, then `words` past what of them it holds, then `readbacks`, each told as `as_told` tells a line."""
    # [LAW:one-source-of-truth] the turn's words are all it said; the speaker only marks how far into them was heard. Each
    # sentence of them it was handed is a piece of them, in order, so one still on its way to it is unheard with the rest.
    rest_of_reading: list[Line] = []
    into = 0
    for at, line in enumerate(bookmark.lines):
        match line:
            case Own(text=text) if (found := words.find(text.strip(), into)) >= 0:
                into = found + len(text.strip())
            case _:
                pass
        if at >= bookmark.at:
            rest_of_reading.append(line)
    unheard = as_told((*rest_of_reading, Own(words[into:]), *readbacks))
    last = f" They last heard {as_told(bookmark.lines[bookmark.at - 1 : bookmark.at])}." if bookmark.at else ""
    rest = f" They did not hear: {unheard}." if unheard else ""
    return f"{last}{rest}"


def _left(turn: _Turn) -> list[str]:
    """The turn's words still waiting for a speaker that stopped taking them: the one it held for the floor, then the rest."""
    left: list[str] = []
    waiting = [turn.in_hand]
    turn.in_hand = None
    while not turn.said.empty():
        waiting.append(turn.said.get_nowait())
    for item in waiting:
        match item:
            case str() as words:
                left.append(words)
            case _:
                pass
    return left


def _notes(*notes: str) -> str:
    """What hands tells the brain with a turn, ahead of it: each note there is, a paragraph apart."""
    return "\n\n".join(note for note in notes if note)


def _asked_again(heard: str) -> str:
    """The note that tells the brain what the user heard of a reply that broke and was asked again, which its history holds
    only as the reply asked again: true however the turn went on from there."""
    return f'[hands] A reply of yours last turn broke off and was asked for again; your history holds only the reply asked again. Before it broke, the user heard you say "{heard}". Mention this only if the user asks.'


def _result(answer: ToolAnswer) -> Result | None:
    """What the tool handed back, or None for the MCP server's own failure: a line of text naming the tool and what went wrong."""
    try:
        result: object = json.loads(answer.text)
    except ValueError:
        return None
    return cast(Result, result) if isinstance(result, dict) else None
