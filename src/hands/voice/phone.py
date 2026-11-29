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
(`hands.voice.milestone`): the clip each of its presses opened, by the press's number, or that it opened none and why; the clip taken, and what sent it, or thrown away; its words heard or none found, a stage failing, the reply begun,
and the first sound, which the page shows with how long each took; and each line of the transcript
(`hands.voice.transcript`), which the page shows when asked to. Earbuds keep hands' voice out of the phone's microphone, and the page asks the browser
for its echo cancellation as well; so the phone's audio is gated by the gate alone, with none of the desk
microphone's wait for the room to go quiet: a clip of its button holds what was said while the button was down, and a clip of
its wake begins with the second the page kept from before its detector fired.

The page also tells hands when its detector heard the wake word (`wake`), which of its two levels the phone listens at
(`level`, `off` at the start of every call), what became of its detector (`detector`: loaded, waiting on hands, hands having answered, or failed), each
word it heard that opened no turn because one was open (`ignored`), whether the screen stays on (`screen`), and whether its
microphone runs (`microphone`), one falling asleep sending a turn open at the phone as it stands. A wake is a
press the page numbered, which the gate may refuse: it opens a turn made by no hand, or is answered `unopened` with the reason.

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
from functools import partial
from typing import Literal, NewType

import numpy as np
from aiortc import MediaStreamTrack, RTCConfiguration, RTCDataChannel, RTCDtlsTransport, RTCIceTransport, RTCPeerConnection, RTCSctpTransport, RTCSessionDescription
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
from hands.voice.trigger import PHONE_WAKE, PhoneLevel, Trigger, place_of
from hands.voice.turnstop import Sender
from hands.voice.wakeword import THRESHOLD


# The length of each frame sent to the phone: Opus's own 20 ms.
FRAME_SECS = 0.02


# Why a call ended: a newer call took its place, the page hung up, the connection failed, or hands stopped.
# [LAW:no-ambient-temporal-coupling] hands times no silence of its own: a page gone without a word (closed outright, the
# phone asleep, the network gone) is ended by ICE consent freshness (RFC 7675), the connection's owner of whether the
# other end is there, which aioice runs: about every 5 s a check, and the sixth unanswered in a row fails the connection.
# What the page sends, or does not, ends nothing.
PhoneGone = Literal["replaced", "hung up", "failed", "stopped"]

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
    """The page's offer was not taken: it came without the phone's key, was no offer, or offered no data channel."""

    why: str


@dataclass(frozen=True)
class CallUnreached:
    """The call was answered and let go before it connected: hands never moved to it."""

    reason: PhoneGone


@dataclass(frozen=True)
class CallLeft:
    """The call was up, hands at the phone from `arrived_ms` after its offer, and it ended, its page `told` that many
    milestones of its turns and that many `lines` of the transcript. The page held back `held_back` samples of its
    microphone as `quiet` messages, and sent `rejected` messages hands could not read. `heard_ms` after its offer hands
    last read a message from the page, None if it read none: a page sends one every 20 ms while its microphone runs, so the
    span from there to the end is how long it had sent nothing."""

    reason: PhoneGone
    arrived_ms: float
    heard_ms: float | None
    told: int
    lines: int
    held_back: int
    rejected: int


@dataclass(frozen=True)
class CallDeclined:
    """A resume offered while another page had the call or an offer in: not answered, and that page keeps the phone."""


# How a call ended; or what raised as hands answered it.
CallEnd = CallRefused | CallDeclined | CallUnreached | CallLeft | BaseException


def call_ended(record: Record, began: Begun, remote: str, asked: Asked | None, end: CallEnd) -> None:
    """[LAW:single-enforcer] the one place a call's event is written, as it ends, however it ends: failed where it was
    refused, where its connection failed, or where answering it raised. `asked` is None for an offer refused before it
    was read."""
    facts: dict[str, Fact] = {"remote": remote} if asked is None else {"remote": remote, "asked": asked}
    match end:
        case BaseException():
            ended("phone.call", record, began, end, **facts)
        case CallRefused(why=why):
            ended("phone.call", record, began, None, why, **facts, ended=end)
        case CallDeclined():
            ended("phone.call", record, began, None, **facts, ended=end)
        case CallUnreached(reason=reason) | CallLeft(reason=reason):
            failure = "the call's connection failed" if reason == "failed" else None
            ended("phone.call", record, began, None, failure, **facts, ended=end)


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


# What sent a clip, as the page tells its user: the user, letting go or done speaking; hands, going to the desk, which it
# hears from then on; or hands, as the phone's microphone fell asleep under it.
ReleasedBy = Literal["user", "desk", "microphone"]


def released_by(by: Sender) -> ReleasedBy:
    """What sent a clip, in the page's words."""
    match by:
        case "microphone":
            return "microphone"
        case "call":
            # A call that goes takes hands to the desk; one that comes sends no clip.
            return "desk"
        case "level" | "typed":
            return "user"
        case trigger:
            return "desk" if place_of(trigger) == "desk" else "user"


def wire(told: Opened | Unopened | ClipReleased | ClipDiscarded | Milestone | Line) -> str:
    """[LAW:single-enforcer] what the page is told, as it reads it: one JSON object, its `kind` saying which."""
    match told:
        case Opened(press=press, clip=clip):
            return json.dumps({"kind": "opened", "press": press, "clip": clip})
        case Unopened(press=press, reason=reason):
            return json.dumps({"kind": "unopened", "press": press, "reason": reason, "why": _why(reason).words})
        case ClipReleased(clip=clip, by=by):
            return json.dumps({"kind": "milestone", "milestone": "released", "clip": clip.number, "by": released_by(by)})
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


# The page's button: pressed, which opens a turn, or released, which ends it.
Button = Literal["start", "stop"]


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


# The states of the audio a sleeping microphone runs on, as the page's browser names them (AudioContext.state): suspended
# by the browser, or interrupted by the phone (a call, Siri, an alarm).
Asleep = Literal["suspended", "interrupted"]


@dataclass(frozen=True)
class MicrophoneRunning:
    """The page's microphone runs: the call carries what it hears."""


@dataclass(frozen=True)
class MicrophoneAsleep:
    """The page's microphone sleeps, in the browser's `state`, and `why` its last waking failed, None while none has. One
    asleep sends nothing, which hands could not tell from a user saying nothing."""

    state: Asleep
    why: str | None


# [LAW:types-are-the-program] the page's one report of its microphone, told as each call opens and on every change: a
# running microphone has no waking that failed, and a failed waking is why one sleeps, no state of the browser's.
Microphone = MicrophoneRunning | MicrophoneAsleep


# What the page sends over the call's data channel: its microphone, the samples it held back, its button, what its
# detector heard and is set to, whether its screen stays on, and whether its microphone runs.
Said = Pcm | Quiet | Button | Wake | Unreadable | Level | DetectorLoaded | DetectorWaiting | DetectorAnswered | DetectorFailed | Ignored | ScreenKept | ScreenUnkept | Microphone


def parse_said(message: object, rate: int) -> Said:
    """One message of the page's: 16-bit mono audio at the offer's rate `rate`, a `quiet`, the button pressed or released,
    a `wake`, an `ignored` hearing, a `level`, a `detector`, the `screen`, or the `microphone`; raises Rejected for anything else, and for
    audio or a count of more than one message may hold. A `wake` whose score is not a probability is still a wake, returned
    as `Unreadable`."""
    most = largest_message(rate)
    match message:
        case bytes():
            if not message or len(message) % 2 or len(message) > 2 * most:
                raise Rejected(f"the phone's page sent audio of {len(message)} bytes, which is not from 1 to {most} whole 16-bit samples")
            return Pcm(message)
        case "press":
            return "start"
        case "release":
            return "stop"
        case str():
            try:
                said = Payload.parse(message.encode())
                match said.text("kind"):
                    case "quiet":
                        samples = said.integer("samples")
                        if samples > most:
                            raise Rejected(f"it counts {samples} samples, and one message may count {most} at most")
                        return Quiet(samples)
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
                    case "microphone":
                        match said.text("state"):
                            case "running" if "why" in said.fields:
                                raise Rejected("its microphone runs, and says why a waking failed, which a running one has none of")
                            case "running":
                                return MicrophoneRunning()
                            case "suspended" | "interrupted" as state:
                                return MicrophoneAsleep(state, said.optional_text("why"))
                            case other:
                                raise Rejected(f"its microphone's state is {other!r}, which is none of running, suspended or interrupted")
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
    # Set as it arrives: its channel, and how long after its offer it came.
    channel: RTCDataChannel | None = None
    arrived_ms: float = 0.0
    # How many presses the page has sent, as it numbers them, and the gate's turn each opened, until hands answers the press:
    # with the clip it opened, or that it opened none.
    # [LAW:one-source-of-truth] the channel is ordered and reliable, so the call counts every press the page counts.
    presses: int = 0
    pressing: dict[int, int] = field(default_factory=dict[int, int])
    # How many milestones of its turns, and lines of the transcript, the page has been told.
    told: int = 0
    lines: int = 0
    # The samples its page has held back as `quiet` messages, and the messages it sent that hands could not read.
    held_back: int = 0
    rejected: int = 0
    # How long after its offer hands last read a message from the page, until it reads one.
    heard_ms: float | None = None
    # The page's last report of its microphone, None until its first.
    microphone: Microphone | None = None


def carried(peer: RTCPeerConnection, sctp: RTCSctpTransport) -> set[RTCDtlsTransport]:
    """Every DTLS transport a call runs over, once its offer is read: its audio's and its channel's `sctp`'s, one and the
    same where the page bundles them, as every browser does."""
    return {each.receiver.transport for each in peer.getTransceivers()} | {sctp.transport}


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

    async def answer(self, offer: Offer, remote: str, began: Begun) -> RTCSessionDescription | CallDeclined | CallRefused:
        """Answer the call a page offers, `began` as it was offered, with every candidate hands has; it is taken once it
        connects. A resume while another page has the call or an offer in is declined, and nothing changes; an offer with
        no data channel is refused."""
        # [LAW:one-source-of-truth] no ICE server: the phone reaches hands at an address it already has, on the LAN or
        # the tailnet, so hands' own addresses are every candidate there is.
        peer = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        outbound = Outbound(self._clock, self._played_rate)
        resampler = AudioResampler(format="s16", layout="mono", rate=self._heard_rate)
        call = Call(peer, outbound, resampler, offer.rate, remote, offer.asked, began)
        peer.addTrack(outbound)

        async def gone(reason: PhoneGone) -> None:
            # Every end of this call that hands does not make itself, up or still offered. A peer is closed once however
            # often it is asked (aiortc), so one already let go of, and closed by whatever let it go, closes nothing again.
            self._end(call, reason)
            await peer.close()

        @peer.on("datachannel")
        async def opened(channel: RTCDataChannel) -> None:  # pyright: ignore[reportUnusedFunction]
            # The page closes its channel as it goes: the plainest word that the user hung up.
            @channel.on("close")
            async def closed() -> None:  # pyright: ignore[reportUnusedFunction]
                await gone("hung up")

            @channel.on("message")
            def said(message: object) -> None:  # pyright: ignore[reportUnusedFunction]
                if self._call is not call:
                    # Queued before its call was let go: the call it spoke for is gone, and hands is elsewhere.
                    return
                try:
                    said = parse_said(message, call.rate)
                except Rejected as error:
                    # [LAW:no-silent-failure] the page and hands disagree about what it sends: said, not guessed at.
                    call.rejected += 1
                    logger.error(str(error))
                    return
                call.heard_ms = since(call.began.clock, call.began.began)
                self.hear(call, said)

            if self._offered is call:
                await self._arrive(call, channel)

        try:
            await peer.setRemoteDescription(RTCSessionDescription(offer.sdp, offer.type))
            await peer.setLocalDescription(await peer.createAnswer())
        except BaseException as error:
            # Never offered, so nothing else ends its call or holds the peer to close it.
            call_ended(self._record, began, remote, offer.asked, error)
            await peer.close()
            raise
        match peer.sctp:
            case None:
                # [LAW:parse-dont-validate] a call is carried on its data channel, so an offer with none is no call: refused as
                # aiortc reads it, rather than held as an offer that can never arrive.
                refused = CallRefused("its offer has no data channel to carry the call")
                call_ended(self._record, began, remote, offer.asked, refused)
                await peer.close()
                return refused
            case sctp:
                transports = carried(peer, sctp)

        # [LAW:single-enforcer] the connection's end is heard from the transports the call runs over, DTLS and the ICE under
        # it, and from nothing else: ICE failing its checks or DTLS its handshake as the call is set up, or DTLS closing under a
        # call once up, its consent expired. aiortc then closes the peer by itself, from connected to closed and never to
        # failed, so its connectionState would tell a lost call from a hung-up one by nothing. A page that hangs up closes its
        # channel while DTLS is still up.
        # [LAW:no-ambient-temporal-coupling] the order is aiortc's: a lost connection's DTLS closes before aiortc closes the
        # channel over it, and asyncio starts each handler's task in the order its event came, so the end heard first is
        # how the call ended (test_phone proves both against aiortc). A page whose hang-up reaches hands only as DTLS's own
        # close, its channel's close lost on the way, is recorded as failed: aiortc closes DTLS alike for the page's
        # close_notify and for a connection lost, so nothing tells the two apart.
        async def lost(transport: RTCDtlsTransport | RTCIceTransport) -> None:
            if transport.state in ("failed", "closed"):
                await gone("failed")

        for each in {each for dtls in transports for each in (dtls, dtls.transport)}:
            each.on("statechange", partial(lost, each))

        # [LAW:single-enforcer] checked where the offer is put in, after every await of its answering: a press put in
        # while a resume was being answered is the page in the user's hand.
        if offer.asked.claim == "resume" and any(held.asked.page != offer.asked.page for held in (self._call, self._offered) if held is not None):
            call_ended(self._record, began, remote, offer.asked, CallDeclined())
            await peer.close()
            return CallDeclined()
        older = self._offered
        if older is not None:
            self._end(older, "replaced")
        self._offered = call
        if older is not None:
            await older.peer.close()
        return peer.localDescription

    async def _arrive(self, call: Call, channel: RTCDataChannel) -> None:
        # [LAW:no-ambient-temporal-coupling] the call that was up goes, and this one comes, in one step before any
        # await: a speaker reading the gate between them never finds the phone without a call.
        older = self._call
        if older is not None:
            self._end(older, "replaced")
        self._offered = None
        self._call, call.channel, call.arrived_ms = call, channel, since(call.began.clock, call.began.began)
        # [LAW:nothing-unseen] the move a call makes is part of that call, in its trace, wherever the call's end is noticed.
        with continuing(call.began.span):
            self._key.go("phone")
        if older is not None:
            await older.peer.close()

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
                case "stop":
                    # The button ends only the clip it opened: the gate refuses a release over any other trigger's.
                    self.took(self._key.end(self._key.gate.turn, "stop", "phone button"))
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
                case MicrophoneRunning() | MicrophoneAsleep():
                    self._microphone(call, said)

    def _microphone(self, call: Call, microphone: Microphone) -> None:
        """The page's report of its microphone: as it falls asleep, what the gate holds at the phone is sent as it stands
        or let go, and each report is one event, with what the gate made of it."""
        # [LAW:no-ambient-temporal-coupling] the turn ends on the event, a running microphone reported asleep in the call's
        # ordered reports, and on no timer: a report that one asleep sleeps on, its waking failed, ends nothing.
        was, call.microphone = call.microphone, microphone
        match was, microphone:
            case MicrophoneRunning(), MicrophoneAsleep():
                taken = self._key.asleep("phone")
            case _:
                taken = ()
        self.took(taken)
        # [LAW:nothing-unseen] a call whose microphone sleeps is seen as it falls asleep, not when the call ends, with the
        # turn it sent or the press it let go; a waking that failed is the event's failure.
        match microphone:
            case MicrophoneRunning():
                state, why = "running", None
            case MicrophoneAsleep(state=state, why=why):
                pass
        ended("phone.microphone", self._record, begun(self._clock), None, why, state=state, moves=taken)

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
        failure = None
        if reason is not None and (why := _why(reason)).mistake:
            # An unreadable wake says what could not be read of it, which is more than the page is told.
            failure = f"the page's wake opened nothing: {wake.why if isinstance(wake, Unreadable) else why.words}"
        ended("phone.wake", self._record, begun(self._clock), None, failure, score=score, threshold=THRESHOLD, while_speaking=self._speaking(), opened=reason is None, press=press)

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

    def _open(self, call: Call, press: int, by: Trigger) -> None:
        """`press` asks the gate for a clip at the phone, for `by`. The gate says whether it opened one: the turn it opened is
        the press's, and a press over its own trigger's open clip opens none and is answered so at once."""
        taken = self._key.move("start", by)
        if "start" in taken:
            # [LAW:no-ambient-temporal-coupling] the press is bound to the turn it opened as it opens it, so the page learns its
            # clip exactly, however late either reaches it.
            call.pressing[self._key.gate.turn] = press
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

    def _end(self, call: Call, reason: PhoneGone) -> None:
        """End `call`, up or still offered: one hands has let go of was ended as it was let go, and is nothing to end again.
        Its peer is the caller's to close."""
        # [LAW:single-enforcer] [LAW:no-ambient-temporal-coupling] the call's place is checked and emptied in the step that
        # ends it, before any await: no other handler of it ends it again, and the place moves with it, so a speaker reading
        # the gate after this never finds the phone without a call.
        if self._call is call:
            self._call = None
            with continuing(call.began.span):
                self._key.go("desk")
            call.outbound.stop()
            call_ended(self._record, call.began, call.remote, call.asked, CallLeft(reason, call.arrived_ms, call.heard_ms, call.told, call.lines, call.held_back, call.rejected))
        elif self._offered is call:
            self._offered = None
            call_ended(self._record, call.began, call.remote, call.asked, CallUnreached(reason))

    async def stop(self) -> None:
        """End the call and let go of any offer, as hands stops."""
        ending = [each for each in (self._offered, self._call) if each is not None]
        for each in ending:
            self._end(each, "stopped")
        for each in ending:
            await each.peer.close()

    def tell(self, told: Told | Line) -> None:
        """Tell the page a milestone of the turn it is waiting on, or a line of the transcript, over the call's channel, as the
        page sends its button. With no call up, or its channel on its way shut, there is no page to tell."""
        match self._call:
            case Call(channel=RTCDataChannel(readyState="open") as channel) as call:
                match told:
                    case ClipOpened(turn=turn) | TurnUnopened(turn=turn):
                        # [LAW:single-enforcer] a press leaves `pressing` as it is answered, so it is answered once. A turn no
                        # press of the page's made, the desk's, is nothing of the page's.
                        match call.pressing.pop(turn, None):
                            case None:
                                pass
                            case press:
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
