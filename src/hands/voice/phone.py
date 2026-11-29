"""The phone: one WebRTC call from the page hands serves, carrying the phone's microphone in, hands' speech out, and
the page's talk button.

The call is where the phone is. A call arriving moves the gate there, unless the talk key is pressed or a clip is open
at the desk, which the phone's first press then takes over; the call ending moves it back to the desk, in the same step
that ends the call, so nothing is ever played to a phone that has gone. A newer call replaces the one before it: the page last opened is the one in the user's hand.

[LAW:nothing-unseen] a call is one unit of work, `phone.call`, from its page's offer to its end: refused at the page,
let go before it connected, or left after hands was at it, and why; its duration is how long it lasted.

The page sends its microphone as plain 16-bit audio over the call's data channel, in order with its button, and only
inside a turn: outside one it sends, on the same 20 ms, a `quiet` that counts the samples it held back, which hands hears as
that much silence. Hands plays to the page over an audio track. Over the same channel hands tells the page each milestone of the turn it is waiting on
(`hands.voice.milestone`): the clip each of its presses opened, by the press's number, or that it opened none and why; the clip taken, or thrown away; its words heard or none found, a stage failing, the reply begun,
and the first sound, which the page shows with how long each took; and each line of the transcript
(`hands.voice.transcript`), which the page shows when asked to. Earbuds keep hands' voice out of the phone's microphone, and the page asks the browser
for its echo cancellation as well; so the phone's audio is gated by the gate alone, with none of the desk
microphone's wait for the room to go quiet: a clip of its button holds what was said while the button was down, and a clip of
its wake begins with the second the page kept from before its detector fired.

The page also tells hands when its detector heard the wake word (`wake`), which of its two levels the phone listens at
(`level`, `off` at the start of every call), what became of its detector (`detector`: loaded, waiting on hands, hands having answered, or failed), each
word it heard that opened no turn because one was open (`ignored`), and whether the screen stays on (`screen`). A wake is a
press the page numbered, which the gate may refuse: it opens a turn made by no hand, or is answered `unopened` with the reason.

The page lets go of the turn it holds as a `release` naming the press or wake that opened it and why it let go: hands ends
that turn, if it is still open, and no other, each release one `phone.release` event. The page reports its microphone
(`microphone`) in the browser's states as the channel opens and on every change, one `phone.microphone` event each, and a
report ends nothing: only the page sees its presses, its wakes and its audio in one order, so a turn its audio stopped
under is let go of by the page.

A page whose call drops calls again on its own, and says so in its offer: it resumes the phone, where a press of its
Connect takes it. A resume is declined while another page has the call or an offer in, so two pages left open never take
the phone back and forth between them; only a press takes it from another page.
"""

import asyncio
import fractions
import json
from collections import deque
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Literal, NewType

import numpy as np
from aiortc import MediaStreamTrack, RTCConfiguration, RTCDataChannel, RTCPeerConnection, RTCSessionDescription
from aiortc.mediastreams import MediaStreamError
from av import AudioFrame, AudioResampler
from loguru import logger

from hands.clock import Clock
from hands.sessions.audit import Record
from hands.sessions.payload import Payload, Rejected
from hands.sessions.wide import Begun, Fact, begun, continuing, ended, since
from hands.voice.milestone import UNHEARD, ClipDiscarded, ClipOpened, ClipReleased, Milestone, Told, TurnUnopened
from hands.voice.ptt import Framed, PushToTalk, Refusal
from hands.voice.shortcut import Move
from hands.voice.transcript import Line
from hands.voice.trigger import PHONE_WAKE, PhoneLevel, Trigger
from hands.voice.voiceturn import TurnId
from hands.voice.wakeword import THRESHOLD


# The length of each frame sent to the phone: Opus's own 20 ms.
FRAME_SECS = 0.02
# How long the page may send nothing before its call is taken to be over. The page sends a message every 20 ms, audio or
# a `quiet`, for as long as it is open, so a channel this quiet is a page closed, a phone put to sleep, or a network gone: measured
# 2026-10-03, a browser closed outright leaves aiortc's connection "connected" for good.
QUIET_SECS = 3.0


# Why hands ends a call, but for a fault of its own: a newer call took its place, the page hung up, the connection failed,
# the page stopped sending (closed outright, or the phone asleep), or hands stopped.
Ending = Literal["replaced", "hung up", "failed", "went quiet", "stopped"]
# Why a call ended, as its event says it: an `Ending`, or `errored`, hands' own handling of the call having raised.
PhoneGone = Ending | Literal["errored"]


def failure(reason: PhoneGone) -> str | None:
    """[LAW:types-are-the-program] the words of an end of a call that is a failure, or None for one of a call's ordinary
    ends, decided for every reason in one place: a reason added to the set is a type error here until it is."""
    match reason:
        case "failed":
            return "the call's connection failed"
        case "errored":
            return "hands' own handling of the call raised"
        case "replaced" | "hung up" | "went quiet" | "stopped":
            return None

# What an offer asks of the phone: to take it from whatever page has it, as a press of the page's Connect asks, or to
# resume it, as a page whose call dropped asks on its own, which no other page's call or offer gives way to.
Claim = Literal["take", "resume"]


@dataclass(frozen=True)
class Asked:
    """Which page an offer came from, by the name it made itself as it opened, and what it asked of the phone."""

    page: str
    claim: Claim


@dataclass(frozen=True)
class CallRefused:
    """The page's offer was not taken: it came without the phone's key, or was no offer."""

    why: str


@dataclass(frozen=True)
class CallUnreached:
    """The call was answered and let go before it connected: hands never moved to it."""

    reason: PhoneGone


@dataclass(frozen=True)
class CallLeft:
    """The call was up, hands at the phone from `arrived_ms` after its offer, and it ended, its page `told` that many
    milestones of its turns and that many `lines` of the transcript. The page held back `held_back` samples of its
    microphone as `quiet` messages, and sent `rejected` messages hands could not read."""

    reason: PhoneGone
    arrived_ms: float
    told: int
    lines: int
    held_back: int
    rejected: int


@dataclass(frozen=True)
class CallDeclined:
    """A resume offered while another page had the call or an offer in: not answered, and that page keeps the phone."""


@dataclass(frozen=True)
class CallErrored:
    """A call that hands' own handling of raised in, offered or up: its end, `errored`, and what raised."""

    end: CallUnreached | CallLeft
    raised: Exception


# How a call ended; or what raised as hands answered it.
CallEnd = CallRefused | CallDeclined | CallUnreached | CallLeft | CallErrored | BaseException


def gone(end: Callable[[PhoneGone], CallUnreached | CallLeft], why: Ending | Exception) -> CallEnd:
    """The end of a call that went for `why`, as `end` writes it: `errored`, with what raised, for a raise of hands' own."""
    match why:
        case Exception():
            return CallErrored(end("errored"), why)
        case reason:
            return end(reason)


def call_ended(record: Record, began: Begun, remote: str, asked: Asked | None, end: CallEnd) -> None:
    """[LAW:single-enforcer] the one place a call's event is written, as it ends, however it ends: failed where it was
    refused, where its connection failed, or where answering or handling it raised. `asked` is None for an offer refused
    before it was read."""
    facts: dict[str, Fact] = {"remote": remote} if asked is None else {"remote": remote, "asked": asked}
    match end:
        case BaseException():
            ended("phone.call", record, began, end, **facts)
        case CallRefused(why=why):
            ended("phone.call", record, began, None, why, **facts, ended=end)
        case CallDeclined():
            ended("phone.call", record, began, None, **facts, ended=end)
        case CallErrored(end=errored, raised=raised):
            ended("phone.call", record, began, raised, **facts, ended=errored)
        case CallUnreached(reason=reason) | CallLeft(reason=reason):
            ended("phone.call", record, began, None, failure(reason), **facts, ended=end)


def kind(line: type[Line]) -> str:
    """The word the page knows a line of the transcript by: its class's name."""
    return line.__name__.lower()


@dataclass(frozen=True)
class Opened:
    """The clip a press of the page's opened: the page's number for the press, counted in the call, and hands' for the
    clip."""

    press: int
    clip: int


# Why a press or a wake of the page's opened no clip: where hands is, that the phone is not listening, that a turn is open, that
# the wake could not be read, or that the turn was over before hands heard any of it.
UnopenedReason = Refusal | Literal["unreadable", "unheard"]

@dataclass(frozen=True)
class Why:
    """What a reason says: hands' words for it, which the page is told beside the reason itself, and whether the page should
    not have asked, for hands being at the desk and the turn being over before it was heard are things the page cannot know."""

    words: str
    mistake: bool


def _why(reason: UnopenedReason) -> Why:
    """[LAW:one-source-of-truth] each reason's words and whether it is the page's mistake, decided for every reason in one
    place: a reason added to the set is a type error here until it is."""
    match reason:
        case "elsewhere":
            return Why("hands is at the desk", False)
        case "deaf":
            return Why("the phone is not listening for the wake word", True)
        case "busy":
            return Why("a turn is open", True)
        case "unreadable":
            return Why("the page's wake could not be read", True)
        case "unheard":
            return Why(UNHEARD, False)


@dataclass(frozen=True)
class Unopened:
    """A press of the page's that opened no clip, and why: the page's number for it, which hands answers once, here or as
    `Opened`."""

    press: int
    reason: UnopenedReason


def answer(press: int, told: ClipOpened | TurnUnopened) -> Opened | Unopened:
    """What the page is told of its press `press`, from what hands told of the turn the press opened."""
    match told:
        case ClipOpened(clip=clip):
            return Opened(press, clip.number)
        case TurnUnopened():
            return Unopened(press, "unheard")


def wire(told: Opened | Unopened | ClipReleased | ClipDiscarded | Milestone | Line) -> str:
    """[LAW:single-enforcer] what the page is told, as it reads it: one JSON object, its `kind` saying which."""
    match told:
        case Opened(press=press, clip=clip):
            return json.dumps({"kind": "opened", "press": press, "clip": clip})
        case Unopened(press=press, reason=reason):
            return json.dumps({"kind": "unopened", "press": press, "reason": reason, "why": _why(reason).words})
        case ClipReleased(clip=clip):
            return json.dumps({"kind": "milestone", "milestone": "released", "clip": clip.number})
        case ClipDiscarded(clip=clip):
            return json.dumps({"kind": "milestone", "milestone": "discarded", "clip": clip.number})
        case str():
            return json.dumps({"kind": "milestone", "milestone": told})
        case line:
            return json.dumps({"kind": kind(type(line)), **asdict(line)})


class Outbound(MediaStreamTrack):
    """Hands' speech as the phone hears it: what was given, in order, in real time, and silence between.

    Each piece given is a future resolved once it has been sent, so the speaker that gives it waits as long as the
    audio lasts, as it waits on a device's write; a call that ends resolves every future it still holds.
    """

    kind = "audio"

    def __init__(self, clock: Clock, sample_rate: int) -> None:
        super().__init__()
        self._clock = clock
        self._sample_rate = sample_rate
        self._samples = round(sample_rate * FRAME_SECS)
        self._pending: deque[tuple[bytes, asyncio.Future[None] | None]] = deque()
        self._sent = 0
        self._start: float | None = None

    def give(self, audio: bytes) -> asyncio.Future[None]:
        """Queue 16-bit mono audio to be sent; the future resolves when its last frame has gone."""
        done: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        size = self._samples * 2
        # The last frame is padded with silence: the phone hears a frame's worth at a time.
        padded = audio + bytes(-len(audio) % size)
        frames = [padded[i : i + size] for i in range(0, len(padded), size)]
        match self.readyState:
            case "ended":
                done.set_result(None)
            case _:
                for index, frame in enumerate(frames):
                    self._pending.append((frame, done if index == len(frames) - 1 else None))
                if not frames:
                    done.set_result(None)
        return done

    async def recv(self) -> AudioFrame:
        if self.readyState != "live":
            raise MediaStreamError
        # [LAW:no-ambient-temporal-coupling] frames are dated by the count sent, against the clock at the first: a
        # late frame is followed at once by the next, so the call never drifts behind real time.
        now = self._clock.now()
        start = self._start = now if self._start is None else self._start
        await self._clock.sleep(max(0.0, start + self._sent * FRAME_SECS - now))
        frame, done = self._pending.popleft() if self._pending else (bytes(self._samples * 2), None)
        if done is not None and not done.done():
            done.set_result(None)
        out = AudioFrame.from_ndarray(np.frombuffer(frame, dtype=np.int16)[None, :], format="s16", layout="mono")
        out.sample_rate = self._sample_rate
        out.pts = self._sent * self._samples
        out.time_base = fractions.Fraction(1, self._sample_rate)
        self._sent += 1
        return out

    def stop(self) -> None:
        super().stop()
        while self._pending:
            _, done = self._pending.popleft()
            if done is not None and not done.done():
                done.set_result(None)


@dataclass(frozen=True)
class Offer:
    """A page's session description, as its browser made it, every candidate gathered; the rate its microphone's audio
    comes at, which is the browser's own; and which page it is, asking what."""

    sdp: str
    type: Literal["offer"]
    rate: int
    asked: Asked


# The sample rates hands answers a page at: the range Chrome runs an AudioContext within. The top of it bounds what a
# bad offer can make hands build from one message, by `largest_message`.
PAGE_RATES = range(3000, 768001)
# The longest one message of the page's may be, audio or count: five of the 20 ms it sends. hands' own limit, wide
# enough that a page cutting its messages another way is still read, and the one place a message that holds or claims
# more is refused before hands builds anything from it.
MESSAGE_MS = 100


def largest_message(rate: int) -> int:
    """The most samples one message of the page's may hold, or count in a `quiet`, at `rate`."""
    return rate * MESSAGE_MS // 1000


# The page's microphone as the pipeline is fed it: 16-bit mono samples at the call's rate, whole, and no more than one
# message may hold. Made only by `parse_said`, or for the silence a `Quiet` counts.
Pcm = NewType("Pcm", bytes)


@dataclass(frozen=True)
class Quiet:
    """The samples of its microphone, at the call's rate, that the page held back because no turn was open: heard as that
    much silence, so the page's messages stay the pipeline's clock. At least one, and no more than one message may hold,
    which `parse_said` has checked against the call's rate."""

    samples: int

    def __post_init__(self) -> None:
        if self.samples < 1:
            raise Rejected(f"the phone's page held back {self.samples} samples, which is not a count of at least 1")


def quiet_message(samples: int) -> str:
    """A `quiet` as the Python players of the page write it, the smoke and the tests. The page writes its own in call.js;
    `parse_said` decides whether either is read, and the Chrome test in tests/test_pages.py holds the page's to it."""
    return json.dumps({"kind": "quiet", "samples": samples})


# The page's button pressed, which opens a turn: a press, which the page and hands number alike.
Press = Literal["start"]


# The browser's words for the page's audio not running: `suspended`, and `interrupted`, which only WebKit on iOS says, as a
# call, Siri or an alarm takes the phone's audio.
Asleep = Literal["suspended", "interrupted"]
# Why the page let go of a turn: its button lifted (`button`), the browser cancelling the press under it (`cancelled`), the
# page put away mid-press (`hidden`), or its audio stopped running under it, in the browser's word.
ReleaseCause = Literal["button", "cancelled", "hidden"] | Asleep


@dataclass(frozen=True)
class Release:
    """The page letting go of the turn its press `press` opened, numbered as the page numbers its presses and wakes, for
    `cause`. Only `parse_said` reads one from the page, against the presses hands has heard."""

    press: int
    cause: ReleaseCause


def release_message(press: int, cause: ReleaseCause) -> str:
    """A release as the Python players of the page write it, the smoke and the tests. The page writes its own in call.js;
    `parse_said` decides whether either is read."""
    return json.dumps({"kind": "release", "press": press, "cause": cause})


@dataclass(frozen=True)
class Wake:
    """The page's detector heard the wake word, at `score`: a probability."""

    score: float


@dataclass(frozen=True)
class Unreadable:
    """A wake the page numbered whose score hands cannot read, and why. It is counted as the page counts it, so the page's
    later presses keep their numbers, and answered `unopened`."""

    why: str


@dataclass(frozen=True)
class Level:
    """The level the page has the phone listening at: it is deaf at `off` alone."""

    level: PhoneLevel


@dataclass(frozen=True)
class DetectorLoaded:
    """The page's detector loaded, in the browser the page said it is in."""

    browser: str


@dataclass(frozen=True)
class DetectorWaiting:
    """The page's detector has had no answer from hands for what it asks, `why`, and asks again until it has one: said as the
    wait begins. Neither loaded nor failed, so a detector that waits is told apart from one that never ran."""

    browser: str
    why: str


@dataclass(frozen=True)
class DetectorAnswered:
    """hands answered the page's detector after a wait: it is loading its models, which is no longer a wait on hands."""

    browser: str


@dataclass(frozen=True)
class DetectorFailed:
    """The page's detector could not load, and why, in the browser the page said it is in."""

    browser: str
    why: str


@dataclass(frozen=True)
class Ignored:
    """The page's detector heard the word, at `score`, and the page opened no turn for it, for a turn of its own was open or
    its edge was on the way: a hearing is a fact whether or not it came to a wake."""

    score: float


@dataclass(frozen=True)
class ScreenKept:
    """The page holds a screen wake lock, so the phone's screen stays on while it listens."""


@dataclass(frozen=True)
class ScreenUnkept:
    """The page could not get a screen wake lock, and why: the screen may sleep, and a page that sleeps hears nothing."""

    why: str


@dataclass(frozen=True)
class MicrophoneRunning:
    """The page's microphone runs, as the browser has it."""


@dataclass(frozen=True)
class MicrophoneAsleep:
    """The page's microphone sleeps, in the browser's own word for it, and why its last resume failed, or None while none has
    since the state changed. A record: what a sleeping microphone ends is the page's to end, by a release."""

    state: Asleep
    why: str | None


# What the page sends over the call's data channel: its microphone and what the browser says of it, the samples it held
# back, its button, and what its detector heard and is set to, and whether its screen stays on.
Said = Pcm | Quiet | Press | Release | MicrophoneRunning | MicrophoneAsleep | Wake | Unreadable | Level | DetectorLoaded | DetectorWaiting | DetectorAnswered | DetectorFailed | Ignored | ScreenKept | ScreenUnkept


def parse_said(message: object, rate: int, presses: int) -> Said:
    """One message of the page's: 16-bit mono audio at the offer's rate `rate`, a `quiet`, a press, a release naming one of
    the `presses` hands has heard, a report of its microphone, a `wake`, an `ignored` hearing, a `level`, a `detector`, or the
    `screen`; raises Rejected for anything else, and for audio or a count of more than one message may hold. A `wake` whose
    score is not a probability is still a wake, returned as `Unreadable`."""
    most = largest_message(rate)
    match message:
        case bytes():
            if not message or len(message) % 2 or len(message) > 2 * most:
                raise Rejected(f"the phone's page sent audio of {len(message)} bytes, which is not from 1 to {most} whole 16-bit samples")
            return Pcm(message)
        case "press":
            return "start"
        case str():
            try:
                said = Payload.parse(message.encode())
                match said.text("kind"):
                    case "quiet":
                        samples = said.integer("samples")
                        if samples > most:
                            raise Rejected(f"it counts {samples} samples, and one message may count {most} at most")
                        return Quiet(samples)
                    case "release":
                        # [LAW:single-enforcer] a release names a press the page made, or the page and hands disagree about
                        # its presses: refused here, as every message hands cannot read is.
                        match said.integer("press"), said.text("cause"):
                            case press, _ if not 1 <= press <= presses:
                                raise Rejected(f"it lets go of its press {press}, and hands has heard {presses}")
                            case press, ("button" | "cancelled" | "hidden" | "suspended" | "interrupted") as cause:
                                return Release(press, cause)
                            case _, other:
                                raise Rejected(f"it lets go for {other!r}, which is none of button, cancelled, hidden, suspended or interrupted")
                    case "microphone":
                        match said.text("state"), said.optional_text("why"):
                            case "running", None:
                                return MicrophoneRunning()
                            case "running", why:
                                raise Rejected(f"its microphone runs, and it says the microphone's waking failed: {why!r}")
                            case ("suspended" | "interrupted") as state, why:
                                return MicrophoneAsleep(state, why)
                            case other, _:
                                raise Rejected(f"its microphone's state is {other!r}, which is none of running, suspended or interrupted")
                    case "wake":
                        return _wake(said)
                    case "level":
                        match said.text("level"):
                            case "off" | "wake word" as level:
                                return Level(level)
                            case other:
                                raise Rejected(f"its level is {other!r}, which is neither off nor wake word")
                    case "ignored":
                        return Ignored(_probability(said.number("score")))
                    case "detector":
                        browser = said.text("browser")
                        match said.text("state"):
                            case "loaded":
                                return DetectorLoaded(browser)
                            case "waiting":
                                return DetectorWaiting(browser, said.text("why"))
                            case "answered":
                                return DetectorAnswered(browser)
                            case "failed":
                                return DetectorFailed(browser, said.text("why"))
                            case other:
                                raise Rejected(f"its detector's state is {other!r}, which is none of loaded, waiting, answered or failed")
                    case "screen":
                        match said.text("state"):
                            case "kept":
                                return ScreenKept()
                            case "unkept":
                                return ScreenUnkept(said.text("why"))
                            case other:
                                raise Rejected(f"its screen's state is {other!r}, which is neither kept nor unkept")
                    case other:
                        raise Rejected(f"its kind is {other!r}, which is not one hands reads")
            except Rejected as error:
                raise Rejected(f"the phone's page sent {message[:80]!r}, which hands cannot read: {error}") from error
        case _:
            raise Rejected(f"the phone's page sent {message!r}, which is neither audio, a quiet, nor a message hands reads")


def _probability(score: float) -> float:
    """`score`, or Rejected if it is no probability: NaN is none either, and compares false to both ends."""
    if not 0.0 <= score <= 1.0:
        raise Rejected(f"its score {score} is not a probability")
    return score


def _wake(said: Payload) -> Wake | Unreadable:
    """A wake, with its score if the score is a probability, else as one hands counts and cannot read."""
    try:
        return Wake(_probability(said.number("score")))
    except Rejected as error:
        return Unreadable(str(error))


@dataclass
class Call:
    """One call, from its offer: the connection, what plays to it and what resamples from it, and the page's counts."""

    peer: RTCPeerConnection
    outbound: Outbound
    resampler: AudioResampler
    rate: int
    remote: str
    asked: Asked
    began: Begun
    # Set by every message the page sends that hands reads; the watch hangs up a call that goes QUIET_SECS without one.
    heard: asyncio.Event
    # Set as it arrives: its channel, its watch, and how long after its offer it came.
    channel: RTCDataChannel | None = None
    watch: asyncio.Task[None] | None = None
    arrived_ms: float = 0.0
    # How many presses and wakes the page has sent, as it numbers them.
    # [LAW:one-source-of-truth] the channel is ordered and reliable, so the call counts every press the page counts.
    presses: int = 0
    # The gate's turn each press opened, by its number, and the trigger it opened it for, for as long as the call is up: hands
    # answers a press with what became of the turn it opened, and a release names its press however long after that. A press
    # that opened no turn has none.
    opened: dict[int, tuple[TurnId, Trigger]] = field(default_factory=dict[int, tuple[TurnId, Trigger]])
    # The presses hands has answered with what became of the turn each opened.
    answered: set[int] = field(default_factory=set[int])
    # How many milestones of its turns, and lines of the transcript, the page has been told.
    told: int = 0
    lines: int = 0
    # The samples its page has held back as `quiet` messages, and the messages it sent that hands could not read.
    held_back: int = 0
    rejected: int = 0


class Phone:
    """The one call to the phone, and what it hears, plays, and presses.

    A call is offered once its page's offer is answered, and takes hands once its channel opens, the page's first
    word, unless a press or a clip at the desk keeps it there for the phone's first press: hands never moves to a call
    that cannot yet hear it, and an offer that never connects leaves the call
    that is up as it was. The newest offer is the page in the user's hand, so it lets go of any older one not yet up;
    but a resume is a page calling again on its own, not the user's hand, so it gives way to any other page's call or
    offer.

    [LAW:no-ambient-temporal-coupling] the microphone and the button come over one ordered channel, and each message is
    acted on as it arrives: a press moves the gate before the audio sent after it is keyed, and a release after the
    audio sent before it, so a turn holds exactly what was said while the button was down, whatever the network did.
    Every handler acts only for the call it was made for while that call is still the one it was: a word from a call
    already gone moves nothing.
    """

    def __init__(self, clock: Clock, key: PushToTalk, heard_rate: int, played_rate: int, record: Record, speaking: Callable[[], bool]) -> None:
        self._clock = clock
        self._key = key
        # Whether hands is speaking now, as a wake's event says it was.
        self._speaking = speaking
        # The subscribers to each frame of the phone's audio the pipeline receives, with the gate it was captured under:
        # the phone's driver, which runs end-of-turn detection on a wake's turn.
        self._followers: list[Callable[[Framed], None]] = []
        self._heard_rate = heard_rate
        self._played_rate = played_rate
        self._record = record
        # The call hands is at, and the newest offer answered and not yet up.
        self._call: Call | None = None
        self._offered: Call | None = None
        # Every close of a call's peer still under way, each begun as its call ended (`_close`).
        self._closing: set[asyncio.Task[None]] = set()
        # The moves the page's button has made, as the gate took them, for what follows a move: its tone and its words.
        self.moves: asyncio.Queue[Move] = asyncio.Queue()

    def follow(self, heard: Callable[[Framed], None]) -> None:
        """Call `heard` with each frame of the phone's audio the pipeline receives, and the gate it was captured under, as
        it is delivered, in order."""
        self._followers.append(heard)

    @property
    def heard_rate(self) -> int:
        """The rate the phone's audio is heard at: the pipeline's."""
        return self._heard_rate

    async def answer(self, offer: Offer, remote: str, began: Begun) -> RTCSessionDescription | CallDeclined:
        """Answer the call a page offers, `began` as it was offered, with every candidate hands has; it is taken once it
        connects. A resume while another page has the call or an offer in is declined, and nothing changes."""
        # [LAW:one-source-of-truth] no ICE server: the phone reaches hands at an address it already has, on the LAN or
        # the tailnet, so hands' own addresses are every candidate there is.
        peer = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        outbound = Outbound(self._clock, self._played_rate)
        resampler = AudioResampler(format="s16", layout="mono", rate=self._heard_rate)
        call = Call(peer, outbound, resampler, offer.rate, remote, offer.asked, began, asyncio.Event())
        peer.addTrack(outbound)

        # [LAW:no-silent-failure] what raises in a handler of the call's, its peer's or its channel's, is hands' own fault: it
        # ends the call, said with its traceback, and its event carries what raised. Unheard, pyee would raise it into aiortc,
        # which closes the call's transport with a warning of its own and leaves hands half way through what the handler was
        # doing. [LAW:no-ambient-temporal-coupling] heard in the step it raised in, so nothing aiortc delivers after it in that
        # step is heard for a call hands has ended.
        def broke(error: Exception) -> None:
            logger.opt(exception=error).error("hands' own handling of the phone's call raised")
            self._end(call, error)

        peer.on("error", broke)

        @peer.on("datachannel")
        def opened(channel: RTCDataChannel) -> None:  # pyright: ignore[reportUnusedFunction]
            # [LAW:no-ambient-temporal-coupling] run in the step aiortc announces the channel, not a turn of the loop after
            # it: aiortc's ordered reassembly can release the channel's OPEN and what the page sent behind it in one step,
            # and that message has to find the channel heard and its call arrived.
            channel.on("error", broke)

            # The page closes its channel as it goes: the plainest word that the user hung up.
            @channel.on("close")
            def closed() -> None:  # pyright: ignore[reportUnusedFunction]
                self._end(call, "hung up")

            @channel.on("message")
            def said(message: object) -> None:  # pyright: ignore[reportUnusedFunction]
                if self._call is not call:
                    # Queued before its call was let go: the call it spoke for is gone, and hands is elsewhere.
                    return
                try:
                    said = parse_said(message, call.rate, call.presses)
                except Rejected as error:
                    # [LAW:no-silent-failure] the page and hands disagree about what it sends: said, not guessed at. It is
                    # no sign the page is alive: a page that sends only what hands cannot read is hung up as one that
                    # sends nothing.
                    call.rejected += 1
                    logger.error(str(error))
                    return
                call.heard.set()
                self.hear(call, said)

            if self._offered is call:
                self._arrive(call, channel)

        @peer.on("connectionstatechange")
        def changed() -> None:  # pyright: ignore[reportUnusedFunction]
            if peer.connectionState == "failed":
                self._end(call, "failed")

        try:
            await peer.setRemoteDescription(RTCSessionDescription(offer.sdp, offer.type))
            await peer.setLocalDescription(await peer.createAnswer())
        except BaseException as error:
            # Never offered, so nothing else ends its call: its event is written here, and its peer closed.
            call_ended(self._record, began, remote, offer.asked, error)
            self._close(call)
            raise
        # [LAW:single-enforcer] checked where the offer is put in, after every await of its answering: a press put in
        # while a resume was being answered is the page in the user's hand.
        if offer.asked.claim == "resume" and any(held.asked.page != offer.asked.page for held in (self._call, self._offered) if held is not None):
            call_ended(self._record, began, remote, offer.asked, CallDeclined())
            self._close(call)
            return CallDeclined()
        if self._offered is not None:
            self._end(self._offered, "replaced")
        self._offered = call
        return peer.localDescription

    def _arrive(self, call: Call, channel: RTCDataChannel) -> None:
        """Make `call` the call hands is at, over `channel`, ending the call it replaced."""
        # [LAW:no-ambient-temporal-coupling] the call that was up goes, and this one comes, in one step: a speaker reading
        # the gate between them never finds the phone without a call.
        self._offered = None
        if self._call is not None:
            self._end(self._call, "replaced")
        self._call, call.channel, call.arrived_ms = call, channel, since(call.began.clock, call.began.began)
        # [LAW:nothing-unseen] the move a call makes is part of that call, in its trace, wherever the call's end is noticed.
        with continuing(call.began.span):
            self._key.go("phone")
        # Watched from the channel's opening: the page sends nothing before it.
        call.watch = asyncio.create_task(self._watch(call), name="the phone's call watch")

    def _end(self, call: Call, why: Ending | Exception) -> None:
        """[LAW:single-enforcer] the one end of a call, in the step its end is heard, for `why`: the call hands is at is left
        for the desk, an offer is let go of, and either's event is written; then its peer is closed. So no other handler of it
        acts again: each asks whether its call is still the one up or offered. A call already ended, or one whose arrival
        raised half way, is only closed again, which aiortc does at once."""
        if self._call is call:
            self._leave(call, why)
        elif self._offered is call:
            self._offered = None
            call_ended(self._record, call.began, call.remote, call.asked, gone(CallUnreached, why))
        self._close(call)

    def _close(self, call: Call) -> None:
        """[LAW:single-enforcer] the one close of a call's peer: a task hands holds, begun from a step that cannot wait for
        it, which `stop` waits for, and whose failure is said as it fails."""
        closing = asyncio.create_task(call.peer.close(), name="a phone call's close")
        self._closing.add(closing)
        closing.add_done_callback(self._closed)

    def _closed(self, closing: "asyncio.Task[None]") -> None:
        self._closing.discard(closing)
        # [LAW:no-silent-failure] nothing awaits a close to raise to, so what one raised is said here.
        if not closing.cancelled() and (error := closing.exception()) is not None:
            logger.opt(exception=error).error("closing a phone call's connection raised")

    async def _watch(self, call: Call) -> None:
        while True:
            try:
                async with self._clock.timeout(QUIET_SECS):
                    await call.heard.wait()
            except TimeoutError:
                self._end(call, "went quiet")
                return
            call.heard.clear()

    def hear(self, call: Call, said: Said) -> None:
        """Act on one message `call`'s page sent, as the channel brings it, in order."""
        # [LAW:nothing-unseen] what a message makes of the gate is part of its call, in its trace.
        with continuing(call.began.span):
            match said:
                case bytes():
                    self._heard(call, said)
                case Quiet(samples=samples):
                    call.held_back += samples
                    # [LAW:dataflow-not-control-flow] silence is the audio it stands for: it takes the path audio takes.
                    self._heard(call, Pcm(bytes(2 * samples)))
                case "start":
                    self._open(call, self._press(call), "phone button")
                case Release():
                    self._release(call, said)
                # [LAW:nothing-unseen] each report of the page's microphone is its own event, so a call that starts to carry
                # nothing is seen as it starts to; a waking that failed is the failure of a sleeping microphone's.
                case MicrophoneRunning():
                    ended("phone.microphone", self._record, begun(self._clock), None, state="running")
                case MicrophoneAsleep(state=state, why=why):
                    ended("phone.microphone", self._record, begun(self._clock), None, why, state=state)
                case Wake() | Unreadable():
                    self._wake(call, said)
                case Level(level=level):
                    self._level(level)
                # [LAW:nothing-unseen] each fact the page tells of its detector is its own event, so a detector that never ran, one
                # that waits on hands, one that failed and one that ran and heard nothing are four different records.
                case DetectorLoaded(browser=browser):
                    ended("phone.detector", self._record, begun(self._clock), None, browser=browser, state="loaded")
                case DetectorWaiting(browser=browser, why=why):
                    ended("phone.detector", self._record, begun(self._clock), None, browser=browser, state="waiting", why=why)
                case DetectorAnswered(browser=browser):
                    ended("phone.detector", self._record, begun(self._clock), None, browser=browser, state="answered")
                case DetectorFailed(browser=browser, why=why):
                    ended("phone.detector", self._record, begun(self._clock), None, why, browser=browser, state="failed")
                case Ignored(score=score):
                    ended("phone.ignored", self._record, begun(self._clock), None, score=score, threshold=THRESHOLD)
                case ScreenKept():
                    ended("phone.screen", self._record, begun(self._clock), None, state="kept")
                case ScreenUnkept(why=why):
                    ended("phone.screen", self._record, begun(self._clock), None, why, state="unkept")

    def _wake(self, call: Call, wake: Wake | Unreadable) -> None:
        """The page's detector heard the word: a press the page numbered, which the gate takes or refuses, and either is told to
        the page at once, a refusal as `unopened` with its reason. A wake the page should not have sent is the page's mistake,
        the failure of its event; one that hands being at the desk refused is no mistake, for the page cannot know."""
        press = self._press(call)
        reason: UnopenedReason | None
        match wake:
            case Wake():
                reason = self._key.gate.refusal(PHONE_WAKE)
            case Unreadable():
                reason = "unreadable"
        match reason:
            case None:
                self.took(self._key.move("arm", PHONE_WAKE))
                self._open(call, press, PHONE_WAKE)
            case _:
                self._unopened(call, press, reason)
        score = wake.score if isinstance(wake, Wake) else None
        mistake = None
        if reason is not None and (why := _why(reason)).mistake:
            # An unreadable wake says what could not be read of it, which is more than the page is told.
            mistake = f"the page's wake opened nothing: {wake.why if isinstance(wake, Unreadable) else why.words}"
        ended("phone.wake", self._record, begun(self._clock), None, mistake, score=score, threshold=THRESHOLD, while_speaking=self._speaking(), opened=reason is None, press=press)

    def _unopened(self, call: Call, press: int, reason: UnopenedReason) -> None:
        """A press of the page's that hands answers at once, for it opened no clip."""
        match call.channel:
            case RTCDataChannel(readyState="open") as channel:
                channel.send(wire(Unopened(press, reason)))
                call.told += 1
            case _:
                pass

    def _level(self, level: PhoneLevel) -> None:
        """The level the page has the phone listening at, which is the gate's for the phone, and the gate says each change."""
        match level:
            case "wake word":
                self.took(self._key.move("listen", PHONE_WAKE))
            case "off":
                self.took(self._key.move("deafen", PHONE_WAKE))

    def took(self, taken: tuple[Move, ...]) -> None:
        """What the gate made of a move, once the phone made it or its driver did, goes to the tone and the words that
        follow each move it made."""
        for move in taken:
            self.moves.put_nowait(move)

    def _press(self, call: Call) -> int:
        """The page's next press or wake, numbered as the page numbers them: the channel is ordered and reliable, so the
        call counts every one the page counts."""
        call.presses += 1
        return call.presses

    def _release(self, call: Call, release: Release) -> None:
        """The page let go of the turn its press opened: ended by the trigger that opened it, if it is still open, and no
        other. A press that opened no turn ends nothing."""
        match call.opened.get(release.press):
            case None:
                turn = "none"
            case (opened, by):
                taken = self._key.end(opened, "stop", by)
                self.took(taken)
                turn = "ended" if "stop" in taken else "over"
        # [LAW:nothing-unseen] each release is its own event, with why the page let go: one that ended its turn, one that came
        # after its turn was over, and one whose press opened no turn are three different records.
        ended("phone.release", self._record, begun(self._clock), None, press=release.press, cause=release.cause, turn=turn)

    def _open(self, call: Call, press: int, by: Trigger) -> None:
        """`press` asks the gate for a clip at the phone, for `by`. The gate says whether it opened one: the turn it opened is
        the press's, and a press over its own trigger's open clip opens none and is answered so at once."""
        taken = self._key.move("start", by)
        if "start" in taken:
            # [LAW:no-ambient-temporal-coupling] the press is bound to the turn it opened as it opens it, so the page learns its
            # clip exactly, and its release ends that turn exactly, however late any of them reaches the other.
            call.opened[press] = (self._key.gate.turn, by)
        else:
            self._unopened(call, press, "busy")
        self.took(taken)

    def _heard(self, call: Call, audio: Pcm) -> None:
        frame = AudioFrame.from_ndarray(np.frombuffer(audio, dtype=np.int16)[None, :], format="s16", layout="mono")
        frame.sample_rate = call.rate
        for out in call.resampler.resample(frame):
            heard = out.to_ndarray().astype(np.int16).tobytes()
            # The phone's microphone as the pipeline's input, in order with the gate writes, while hands is at the phone.
            match self._key.captured("phone", heard, heard, None, self._heard_rate, 1):
                case Framed() as framed:
                    for follower in self._followers:
                        follower(framed)
                case None:
                    pass

    def _leave(self, call: Call, why: Ending | Exception) -> None:
        """hands leaves `call`, the call it is at, for the desk, and writes its event."""
        # [LAW:no-ambient-temporal-coupling] the place moves in the same step the call goes, before any await: a
        # speaker reading the gate after this never finds the phone without a call.
        self._call = None
        with continuing(call.began.span):
            self._key.go("desk")
        call.outbound.stop()
        if call.watch is not None and call.watch is not asyncio.current_task():
            call.watch.cancel()
        call_ended(self._record, call.began, call.remote, call.asked, gone(lambda reason: CallLeft(reason, call.arrived_ms, call.told, call.lines, call.held_back, call.rejected), why))

    def hang_up(self, reason: Ending) -> None:
        """End the call, if there is one, and be at the desk again."""
        if self._call is not None:
            self._end(self._call, reason)

    async def stop(self) -> None:
        """End the call and let go of any offer, as hands stops, and wait out every close of a call's peer hands began."""
        for call in (self._offered, self._call):
            if call is not None:
                self._end(call, "stopped")
        # A peer closing closes its channel, whose handler closes it again: waited out until no close is left. What any
        # close raised is said as it raised (`_closed`), so it is not raised again here.
        while self._closing:
            await asyncio.gather(*self._closing, return_exceptions=True)

    def tell(self, told: Told | Line) -> None:
        """Tell the page a milestone of the turn it is waiting on, or a line of the transcript, over the call's channel, as the
        page sends its button. With no call up, or its channel on its way shut, there is no page to tell."""
        match self._call:
            case Call(channel=RTCDataChannel(readyState="open") as channel) as call:
                match told:
                    case ClipOpened(turn=turn) | TurnUnopened(turn=turn):
                        # [LAW:single-enforcer] a press is answered once, under its own number, with what became of the turn it
                        # opened. A turn no press of the page's opened, the desk's, is nothing of the page's.
                        match next((press for press, (opened, _) in call.opened.items() if opened == turn and press not in call.answered), None):
                            case None:
                                pass
                            case press:
                                call.answered.add(press)
                                channel.send(wire(answer(press, told)))
                                call.told += 1
                    case ClipReleased() | ClipDiscarded() | str():
                        channel.send(wire(told))
                        call.told += 1
                    case line:
                        channel.send(wire(line))
                        call.lines += 1
            case _:
                pass

    def play(self, audio: bytes) -> asyncio.Future[None]:
        """Send 16-bit mono audio at the played rate to the phone; resolved once it has gone, or the call has ended."""
        match self._call:
            case None:
                raise RuntimeError("hands was told to play to the phone with no call up")
            case call:
                return call.outbound.give(audio)
