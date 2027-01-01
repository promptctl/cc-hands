"""The phone: one WebRTC call from the page hands serves, carrying the phone's microphone in, hands' speech out, and
the page's talk button.

The call is where the phone is. A call arriving moves the gate there, unless push-to-talk is pressed or a clip is open
at the desk, which the phone's first press then takes over; the call ending moves it back to the desk, in the same step
that ends the call, so nothing is ever played to a phone that has gone. A newer call replaces the one before it: the page last opened is the one in the user's hand.

[LAW:nothing-unseen] a call is one unit of work, `phone.call`, from its page's offer to its end: refused at the page,
let go before it connected, or left after hands was at it, and why; its duration is how long it lasted.

The page sends its microphone as plain 16-bit audio over the call's data channel, in order with its button, and only
inside a turn: outside one it sends, on the same 20 ms, a `silence` that counts the samples it held back, which hands hears as
that much silence. Hands plays to the page over an audio track. Over the same channel hands tells the page each milestone of the turn it is waiting on
(`hands.voice.milestone`): the clip each of its presses opened, by the press's number, or that it opened none and why; the clip taken, or thrown away; its words heard or none found, a stage failing, the reply begun,
and the first sound, which the page shows with how long each took; and each line of the transcript
(`hands.voice.transcript`), which the page shows when asked to. Earbuds keep hands' voice out of the phone's microphone, and the page asks the browser
for its echo cancellation as well; so the phone's audio is gated by the gate alone, with none of the desk
microphone's wait for the room to go quiet: a clip of its button holds what was said while the button was down, and a clip of
its wake begins with the second the page kept from before its detector fired.

The page also tells hands when its detector heard the wake word (`wake`), which of its two listening modes the phone is in
(`mode`, `off` at the start of every call), what became of its detector (`detector`: loaded, waiting on hands, hands having answered, or failed), each
word it heard that opened no turn because one was open (`ignored`), and whether the screen stays on (`screen`). A wake is a
press the page numbered, which the gate may refuse: it opens a turn made by no hand, or is answered `unopened` with the reason.

A page whose call drops calls again on its own, and says so in its offer: it resumes the phone, where a press of its
Connect takes it. A resume is declined while another page has the call or an offer in, so two pages left open never take
the phone back and forth between them; only a press takes it from another page.
"""

import asyncio
import base64
import fractions
import json
import math
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass, field
from functools import partial
from typing import Literal, NewType, Protocol, override

import numpy as np
from aiortc import MediaStreamTrack, RTCConfiguration, RTCDataChannel, RTCPeerConnection, RTCSessionDescription
from aiortc.mediastreams import MediaStreamError
from av import AudioFrame, AudioResampler
from loguru import logger

from hands.clock import Clock, Scheduled
from hands.core.place import ClientCall, ClientPlayback, ClientSpeech, Place, ReplyTo
from hands.sessions.audit import Record
from hands.sessions.overview import SessionRef, session_ref
from hands.sessions.payload import Payload, Rejected
from hands.sessions.wide import Begun, Fact, begun, continuing, ended, since
from hands.voice.callprotocol import FRAME_SECS, Claim
from hands.voice.clientrecognition import ClientRecognition
from hands.voice.clips import Clip, Sound, Transcriber
from hands.voice.floorcontrol import FloorControl, Framed, GateEnded, GateOpened, Move, Refusal
from hands.voice.milestone import UNHEARD, ClipDiscarded, ClipMilestone, ClipOpened, ClipReleased, Told, TurnUnopened
from hands.voice.pairing import Grant
from hands.voice.pushtotalk import MAX_SPEECH_SECONDS
from hands.voice.transcript import Line
from hands.voice.trigger import PHONE_WAKE, PhoneListeningMode, Trigger
from hands.voice.voiceturn import TurnId
from hands.voice.wakeword import THRESHOLD

# Two one-second, 24 kHz mono readbacks fit, including their base64, JSON, and retire messages.
READBACK_BACKLOG_BYTES = 128 * 1024
# Time for the playback receipt once the offered PCM duration has elapsed.
READBACK_RECEIPT_GRACE_SECONDS = 3.0


PhoneGone = Literal["replaced", "hung up", "failed", "stopped", "disconnected"]
TransportEnd = Literal["channel closed", "ICE failed", "peer failed", "peer closed"]

# What an offer asks of the phone: to take it from whatever page has it, as a press of the page's Connect asks, or to
# resume it, as a page whose call dropped asks on its own, which no other page's call or offer gives way to.


class Peer(Protocol):
    def createAnswer(self) -> Awaitable[RTCSessionDescription]: ...

    def close(self) -> Awaitable[None]: ...


class ReadbackPlayer(Protocol):
    def play_readback(self, destination: ClientCall, pcm: bytes, rate: int) -> Awaitable[bool]: ...


class Playback(Protocol):
    def await_playback(
        self, destination: ClientCall, turn_id: str | None, began: Begun,
        request: Callable[[RTCDataChannel, str], bool], wait_seconds: float,
    ) -> Awaitable[ClientPlayback]: ...


def _retire_message(utterance: str) -> str:
    return json.dumps({"kind": "retire", "utterance": utterance})


@dataclass(frozen=True)
class Asked:
    """Which page an offer came from, by the name it made itself as it opened, and what it asked of the phone."""

    page: str
    claim: Claim
    device: str | None = None
    synthesizes: bool = False
    recognizes: bool = False
    retires: bool = False
    arms: bool = False
    drains: bool = False

    def on_call(self, began: Begun) -> ClientCall:
        """Older clients identify only their loaded page. Every offer has its own hub-issued span."""
        return ClientCall(self.device or self.page, began.span.traceparent)


@dataclass(frozen=True)
class CallRefused:
    """The page's offer was not taken: it came without the phone's token, or was no offer."""

    why: str


class _ClientTranscript(Protocol):
    def words(self, clip: int) -> Awaitable[str | None]: ...


@dataclass(frozen=True)
class CallUnreached:
    """The offer ended before its channel opened, so it never took the floor."""

    reason: PhoneGone
    transport: TransportEnd | None = None


@dataclass(frozen=True)
class CallLeft:
    """The call was up, hands at the phone from `arrived_ms` after its offer, and it ended, its page `told` that many
    milestones of its turns and that many `lines` of the transcript. The page held back `held_back` samples of its
    microphone as `silence` messages, and sent `rejected` messages hands could not read."""

    reason: PhoneGone
    arrived_ms: float
    told: int
    lines: int
    held_back: int
    rejected: int
    last_message_after_ms: float | None = None
    transport: TransportEnd | None = None


@dataclass(frozen=True)
class CallDeclined:
    """A page cannot take over or resume the call it lost."""

    reason: Literal["occupied", "replaced", "unavailable"] = "occupied"


# How a call ended; or what raised as hands answered it.
CallEnd = CallRefused | CallDeclined | CallUnreached | CallLeft | BaseException


def call_ended(record: Record, began: Begun, remote: str, asked: Asked | None, end: CallEnd) -> None:
    """[LAW:single-enforcer] the one place a call's event is written, as it ends, however it ends: failed where it was
    refused, where its connection failed, or where answering it raised. `asked` is None for an offer refused before it
    was read."""
    facts: dict[str, Fact] = {"remote": remote} if asked is None else {"remote": remote, "asked": asked}
    if asked is not None:
        facts["client"] = asked.on_call(began)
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


@dataclass(frozen=True)
class Released:
    """The clip hands took and where hands hears the user now, even if the phone's button is still held."""

    clip: int
    place: Place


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


def wire(told: Opened | Unopened | Released | ClipDiscarded | ClipMilestone | Line) -> str:
    """[LAW:single-enforcer] what the page is told, as it reads it: one JSON object, its `kind` saying which."""
    match told:
        case Opened(press=press, clip=clip):
            return json.dumps({"kind": "opened", "press": press, "clip": clip})
        case Unopened(press=press, reason=reason):
            return json.dumps({"kind": "unopened", "press": press, "reason": reason, "why": _why(reason).words})
        case Released(clip=clip, place=place):
            return json.dumps({"kind": "milestone", "milestone": "released", "clip": clip, "place": place})
        case ClipDiscarded(clip=clip):
            return json.dumps({"kind": "milestone", "milestone": "discarded", "clip": clip.number})
        case ClipMilestone(clip=clip, milestone=milestone):
            return json.dumps({"kind": "milestone", "milestone": milestone, "clip": clip.number})
        case line:
            return json.dumps({"kind": kind(type(line)), **asdict(line)})


# Three seconds of 20 ms frames, at the outgoing sample rate.
OUTBOUND_BACKLOG_SECONDS = 3.0


class Outbound(MediaStreamTrack):
    """Hands' speech as the phone hears it: what was given, in order, in real time, and silence between.

    Each piece given is a future resolved once it has been sent, so the speaker that gives it waits as long as the
    audio lasts, as it waits on a device's write. Cancelling the future releases frames the track has yet to send.
    A full track or an ended call refuses delivery.
    """

    kind = "audio"

    def __init__(self, clock: Clock, sample_rate: int) -> None:
        super().__init__()
        self._clock = clock
        self._sample_rate = sample_rate
        self._samples = round(sample_rate * FRAME_SECS)
        self._frame_bytes = self._samples * 2
        self._capacity = round(OUTBOUND_BACKLOG_SECONDS / FRAME_SECS)
        self._pending: dict[asyncio.Future[bool], deque[bytes]] = {}
        self._queued_frames = 0
        self._sent = 0
        self._start: float | None = None

    def give(self, audio: bytes) -> asyncio.Future[bool]:
        """Resolve true after the last frame is sent, or false if the track refused it or stopped before sending it."""
        done: asyncio.Future[bool] = asyncio.get_running_loop().create_future()
        size = self._frame_bytes
        frames = (len(audio) + size - 1) // size
        if self.readyState != "live" or self._queued_frames + frames > self._capacity:
            done.set_result(False)
        elif frames == 0:
            done.set_result(True)
        else:
            # Check capacity before copying. Only the last frame can need silence padding.
            self._pending[done] = deque(audio[at : at + size].ljust(size, b"\x00") for at in range(0, len(audio), size))
            self._queued_frames += frames
            done.add_done_callback(self._retire)
        return done

    def _retire(self, done: asyncio.Future[bool]) -> None:
        if (frames := self._pending.pop(done, None)) is not None:
            self._queued_frames -= len(frames)

    def _next(self) -> bytes:
        while self._pending:
            done = next(iter(self._pending))
            # A transport read may wake before the cancellation callback runs.
            if done.cancelled():
                self._retire(done)
                continue
            frames = self._pending[done]
            frame = frames.popleft()
            self._queued_frames -= 1
            if not frames:
                del self._pending[done]
                done.set_result(True)
            return frame
        return bytes(self._frame_bytes)

    async def recv(self) -> AudioFrame:
        if self.readyState != "live":
            raise MediaStreamError
        # [LAW:no-ambient-temporal-coupling] frames are dated by the count sent, against the clock at the first: a
        # late frame is followed at once by the next, so the call never drifts behind real time.
        now = self._clock.now()
        start = self._start = now if self._start is None else self._start
        await self._clock.sleep(max(0.0, start + self._sent * FRAME_SECS - now))
        frame = self._next()
        out = AudioFrame.from_ndarray(np.frombuffer(frame, dtype=np.int16)[None, :], format="s16", layout="mono")
        out.sample_rate = self._sample_rate
        out.pts = self._sent * self._samples
        out.time_base = fractions.Fraction(1, self._sample_rate)
        self._sent += 1
        return out

    @override
    def stop(self) -> None:
        super().stop()
        for done in tuple(self._pending):
            self._retire(done)
            if not done.done():
                done.set_result(False)


@dataclass(frozen=True)
class Offer:
    """A page's session description, as its browser made it, every candidate gathered; the rate its microphone's audio
    comes at, which is the browser's own; and which page it is, asking what."""

    sdp: str
    type: Literal["offer"]
    rate: int
    asked: Asked
    resume_from: str | None = None


# The sample rates hands answers a page at: the range Chrome runs an AudioContext within. The top of it bounds what a
# bad offer can make hands build from one message, by `largest_message`.
PAGE_RATES = range(3000, 768001)
# The longest one message of the page's may be, audio or count: five of the 20 ms it sends. hands' own limit, wide
# enough that a page cutting its messages another way is still read, and the one place a message that holds or claims
# more is refused before hands builds anything from it.
MESSAGE_MS = 100


def largest_message(rate: int) -> int:
    """The most samples one message of the page's may hold, or count in a `silence`, at `rate`."""
    return rate * MESSAGE_MS // 1000


# The page's microphone as the pipeline is fed it: 16-bit mono samples at the call's rate, whole, and no more than one
# message may hold. Made only by `parse_said`, or for the silence a `Silence` counts.
Pcm = NewType("Pcm", bytes)


@dataclass(frozen=True)
class Silence:
    """The samples of its microphone, at the call's rate, that the page held back because no turn was open: heard as that
    much silence, so the page's messages stay the pipeline's clock. At least one, and no more than one message may hold,
    which `parse_said` has checked against the call's rate."""

    samples: int

    def __post_init__(self) -> None:
        if self.samples < 1:
            raise Rejected(f"the phone's page held back {self.samples} samples, which is not a count of at least 1")


# The page's button: pressed, which opens a turn, or released, which ends it.
Button = Literal["start", "stop", "arm", "disarm", "cancel"]


@dataclass(frozen=True)
class Wake:
    """The page's detector heard the wake word, at `score`: a probability."""

    score: float
    overlapped: bool = False


@dataclass(frozen=True)
class Unreadable:
    """A wake the page numbered whose score hands cannot read, and why. It is counted as the page counts it, so the page's
    later presses keep their numbers, and answered `unopened`."""

    why: str


@dataclass(frozen=True)
class ModeSet:
    """The listening mode the page set the phone to: it is deaf in `off` alone."""

    mode: PhoneListeningMode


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
class SessionOpened:
    ref: SessionRef
    membership: str


@dataclass(frozen=True)
class ClientPlayed:
    utterance: str
    seconds: float


@dataclass(frozen=True)
class ClientWords:
    press: int
    clip: int
    text: str | None


# What the page sends over the call's data channel: its microphone, the samples it held back, its button, and what its
# detector heard and is set to, and whether its screen stays on.
Said = (
    Pcm
    | Silence
    | Button
    | Wake
    | Unreadable
    | ModeSet
    | DetectorLoaded
    | DetectorWaiting
    | DetectorAnswered
    | DetectorFailed
    | Ignored
    | ScreenKept
    | ScreenUnkept
    | ClientPlayed
    | ClientWords
    | SessionOpened
)


def parse_said(message: object, rate: int) -> Said:
    """One message of the page's: 16-bit mono audio at the offer's rate `rate`, a `silence`, the button pressed or released,
    a `wake`, an `ignored` hearing, a `mode`, a `detector`, or the `screen`; raises Rejected for anything else, and for
    audio or a count of more than one message may hold. A `wake` whose score is not a probability is still a wake, returned
    as `Unreadable`."""
    most = largest_message(rate)
    match message:
        case bytes():
            if not message or len(message) % 2 or len(message) > 2 * most:
                raise Rejected(
                    f"the phone's page sent audio of {len(message)} bytes, which is not from 1 to {most} whole 16-bit samples"
                )
            return Pcm(message)
        case "arm" | "disarm" | "cancel" as gesture:
            return gesture
        case "press":
            return "start"
        case "release":
            return "stop"
        case str():
            try:
                said = Payload.parse(message.encode())
                match said.text("kind"):
                    case "silence":
                        samples = said.integer("samples")
                        if samples > most:
                            raise Rejected(f"it counts {samples} samples, and one message may count {most} at most")
                        return Silence(samples)
                    case "session_opened":
                        return SessionOpened(
                            session_ref(said.text("host"), said.text("session_id")), said.text("membership")
                        )
                    case "words":
                        press, clip = said.integer("press"), said.integer("clip")
                        text = said.optional_text("text")
                        if min(press, clip) < 1 or (text is not None and (not text.strip() or len(text) > 16384)):
                            raise Rejected("words needs a press, a clip and at most 16384 characters")
                        return ClientWords(press, clip, text)
                    case "played":
                        utterance, seconds = said.text("utterance"), said.number("seconds")
                        if not utterance or not math.isfinite(seconds) or seconds < 0:
                            raise Rejected("played needs an utterance and finite nonnegative seconds")
                        return ClientPlayed(utterance, seconds)
                    case "wake":
                        return _wake(said)
                    case "mode":
                        match said.text("mode"):
                            case "off" | "wake word" as mode:
                                return ModeSet(mode)
                            case other:
                                raise Rejected(f"its listening mode is {other!r}, which is neither off nor wake word")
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
                                raise Rejected(
                                    f"its detector's state is {other!r}, which is none of loaded, waiting, answered or failed"
                                )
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
            raise Rejected(
                f"the phone's page sent {message!r}, which is neither audio, a silence, nor a message hands reads"
            )


def _probability(score: float) -> float:
    """`score`, or Rejected if it is no probability: NaN is none either, and compares false to both ends."""
    if not 0.0 <= score <= 1.0:
        raise Rejected(f"its score {score} is not a probability")
    return score


def _wake(said: Payload) -> Wake | Unreadable:
    """A wake, with its score if the score is a probability, else as one hands counts and cannot read."""
    try:
        return Wake(_probability(said.number("score")), said.optional_flag("overlapped"))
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
    grant: Grant | None = None
    negotiating: bool = False
    retired: PhoneGone | None = None
    # Set when the channel opens and when it delivers a page message.
    channel: RTCDataChannel | None = None
    arrived_ms: float = 0.0
    last_message_after_ms: float | None = None
    # How many presses the page has sent, as it numbers them, and the gate's turn each opened, until hands answers the press:
    # with the clip it opened, or that it opened none.
    # [LAW:one-source-of-truth] the channel is ordered and reliable, so the call counts every press the page counts.
    playback: dict[str, asyncio.Future[float | None]] = field(default_factory=dict)
    recognition: ClientRecognition = field(default_factory=ClientRecognition)
    # A second button can go down before the first microphone mark arrives.
    armed: deque[Callable[[int], None]] = field(default_factory=deque)
    presses: int = 0
    pressing: dict[int, int] = field(default_factory=dict[int, int])
    # How many milestones of its turns, and lines of the transcript, the page has been told.
    told: int = 0
    lines: int = 0
    # The samples its page has held back as `silence` messages, and the messages it sent that hands could not read.
    held_back: int = 0
    rejected: int = 0

    def stop_playback(self) -> None:
        for pending in self.playback.values():
            if not pending.done():
                pending.set_result(None)


class Phone:
    """The one call to the phone, and what it hears, plays, and presses.

    An eligible offer belongs to the newest page request even while negotiation is under way. It takes the floor
    when its channel opens. A resume gives way to another page's active or offered call and cannot reclaim a call
    after another page took it.

    [LAW:no-ambient-temporal-coupling] the microphone and the button come over one ordered channel, and each message is
    acted on as it arrives: a press moves the gate before the audio sent after it is gated, and a release after the
    audio sent before it, so a turn holds exactly what was said while the button was down, whatever the network did.
    Every handler acts only for the call it was made for while that call is still the one it was: a word from a call
    already gone moves nothing.
    """

    def __init__(
        self,
        clock: Clock,
        floor_control: FloorControl,
        audio_in_sample_rate: int,
        audio_out_sample_rate: int,
        record: Record,
        speaking: Callable[[], bool],
        session_opened: Callable[[ClientCall, SessionRef, str], None] | None = None,
    ) -> None:
        self._clock = clock
        self._floor_control = floor_control
        # Whether hands is speaking now, as a wake's event says it was.
        self._speaking = speaking
        self._session_opened = session_opened
        # The subscribers to each frame of the phone's audio the pipeline receives, with the gate it was captured under:
        # the phone's driver, which runs end-of-turn detection on a wake's turn.
        self._followers: list[Callable[[Framed], None]] = []
        self._audio_in_sample_rate = audio_in_sample_rate
        self._audio_out_sample_rate = audio_out_sample_rate
        self._record = record
        # [LAW:single-enforcer] A candidate owns the offer from admission through channel OPEN.
        self._call: Call | None = None
        self._offered: Call | None = None
        # Keep the last connected call after it leaves so a browser can prove which call it is trying to resume.
        self._last_connected: tuple[str, str] | None = None
        # The moves the page's button has made, as the gate took them, for what follows a move: its tone and its words.
        self.moves: asyncio.Queue[Move] = asyncio.Queue()
        self._capture: Callable[[ClientCall], Callable[[int], None]] | None = None
        self._press_deadline: Scheduled | None = None
        floor_control.watch(self._gate_event)

    def on_physical_press(self, capture: Callable[[ClientCall], Callable[[int], None]]) -> None:
        self._capture = capture

    def _gate_event(self, event: GateOpened | GateEnded) -> None:
        call = self._call
        if isinstance(event, GateEnded):
            if self._press_deadline is not None:
                self._press_deadline.cancel()
                self._press_deadline = None
            if call is not None and call.asked.recognizes:
                call.recognition.ended(event.turn)
        elif call is not None:
            if event.by == "phone push-to-talk":
                # [LAW:no-ambient-temporal-coupling] Bound this turn from its opening, as the desk does,
                # even if the phone's button stays down.
                self._press_deadline = self._clock.call_at(
                    event.at + MAX_SPEECH_SECONDS, partial(self._press_timed_out, event.turn)
                )
            elif call.asked.recognizes:
                call.recognition.clear()

    def _press_timed_out(self, turn: TurnId) -> None:
        if (call := self._call) is not None:
            with continuing(call.began.span):
                self._release_press(call, turn, "timeout")

    def _release_press(self, call: Call, turn: TurnId, how: Literal["stop", "timeout"]) -> None:
        # A client can return its words after the timeout sends its clip.
        call.recognition.released(turn)
        self.took(self._floor_control.end(turn, how, "phone push-to-talk"))

    def recognizer(self, hub: Transcriber) -> Transcriber:
        phone = self

        class CallTranscriber:
            async def transcribed(self, clip: Clip, sound: Sound) -> str | None:
                if clip.client_recognizes:
                    call = phone._call
                    if call is None or clip.call != call.asked.on_call(call.began):
                        return None
                    transcript: _ClientTranscript = call.recognition
                    return await transcript.words(clip.number)
                decode: Callable[[Clip, Sound], Awaitable[str | None]] = hub.transcribed
                return await decode(clip, sound)

        return CallTranscriber()

    def follow(self, heard: Callable[[Framed], None]) -> None:
        """Call `heard` with each frame of the phone's audio the pipeline receives, and the gate it was captured under, as
        it is delivered, in order."""
        self._followers.append(heard)

    @property
    def audio_in_sample_rate(self) -> int:
        """The rate the phone's audio is heard at: the pipeline's."""
        return self._audio_in_sample_rate

    async def answer(
        self, offer: Offer, remote: str, began: Begun, *, grant: Grant | None = None,
    ) -> RTCSessionDescription | CallDeclined:
        """Admit a page before negotiating its transport. Only a current offer can open its call."""
        owner = (offer.asked.page, grant)
        keep_other = grant is not None or offer.asked.claim == "resume"
        previous = self._last_connected
        replaced = (
            offer.asked.claim == "resume" and offer.resume_from is not None and previous is not None
            and previous[0] != offer.asked.page and previous[1] != offer.resume_from
        )
        if replaced or (grant is not None and not grant.active) or (keep_other and any(
            (held.asked.page, held.grant) != owner for held in (self._call, self._offered) if held is not None
        )):
            declined = CallDeclined("replaced" if replaced else "occupied")
            call_ended(self._record, began, remote, offer.asked, declined)
            return declined

        # [LAW:one-source-of-truth] The phone reaches the app on the LAN or tailnet, so local ICE candidates suffice.
        peer = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        connection: Peer = peer
        outbound = Outbound(self._clock, self._audio_out_sample_rate)
        resampler = AudioResampler(format="s16", layout="mono", rate=self._audio_in_sample_rate)
        call = Call(peer, outbound, resampler, offer.rate, remote, offer.asked, began, grant, negotiating=True)
        peer.addTrack(outbound)
        older = self._retire(self._offered, "replaced")
        self._offered = call

        @peer.on("datachannel")
        def arrived(channel: RTCDataChannel) -> Awaitable[None] | None:
            @channel.on("close")
            def closed() -> Awaitable[None] | None:
                if peer.iceConnectionState == "failed":
                    return self._transport_ended(call, "failed", "ICE failed")
                if peer.connectionState == "failed":
                    return self._transport_ended(call, "failed", "peer failed")
                # When DTLS is still up, the close came from the data channel or its SCTP association.
                # A close after DTLS went away does not establish that the page hung up.
                if channel.transport.transport.state == "connected":
                    return self._transport_ended(call, "hung up", "channel closed")
                return self._transport_ended(call, "failed", "peer closed")

            @channel.on("message")
            def said(message: object) -> None:
                if self._call is not call:
                    return
                call.last_message_after_ms = since(call.began.clock, call.began.began)
                try:
                    parsed = parse_said(message, call.rate)
                except Rejected as error:
                    call.rejected += 1
                    logger.error(str(error))
                    return
                self.hear(call, parsed)

            @channel.on("open")
            def opened() -> Awaitable[None] | None:
                return self._arrive(call, channel)

            if channel.readyState == "closed":
                return closed()
            if channel.readyState == "open":
                return opened()
            return None

        @peer.on("iceconnectionstatechange")
        @peer.on("connectionstatechange")
        def changed() -> Awaitable[None] | None:
            if peer.iceConnectionState == "failed":
                return self._transport_ended(call, "failed", "ICE failed")
            if peer.connectionState == "failed":
                return self._transport_ended(call, "failed", "peer failed")
            if peer.connectionState == "closed":
                return self._transport_ended(call, "failed", "peer closed")
            return None

        try:
            if older is not None:
                await older.close()
            if call.retired is None:
                await peer.setRemoteDescription(RTCSessionDescription(offer.sdp, offer.type))
            if call.retired is None:
                description = await connection.createAnswer()
                if call.retired is None:
                    await peer.setLocalDescription(description)
        except BaseException as error:
            if self._offered is call:
                self._offered = None
                outbound.stop()
                call_ended(self._record, began, remote, offer.asked, error)
            await connection.close()
            raise
        finally:
            call.negotiating = False
        if call.retired is None and grant is not None and not grant.active:
            _ = self._retire(call, "disconnected")
        if call.retired is not None:
            await connection.close()
            return CallDeclined("replaced" if call.retired == "replaced" else "unavailable")
        return peer.localDescription

    def _arrive(self, call: Call, channel: RTCDataChannel) -> Awaitable[None] | None:
        if self._offered is not call:
            return None
        if call.grant is not None and not call.grant.active:
            refused = self._retire(call, "disconnected")
            return refused.close() if refused is not None else None
        # [LAW:no-ambient-temporal-coupling] The old call leaves and the new one takes the floor before either peer closes.
        self._offered = None
        gone = self._retire(self._call, "replaced")
        self._call, call.channel, call.arrived_ms = call, channel, since(call.began.clock, call.began.began)
        self._last_connected = (call.asked.page, call.asked.on_call(call.began).call)
        with continuing(call.began.span):
            self._floor_control.go("phone", call.asked.on_call(call.began), client_recognizes=call.asked.recognizes)
        return gone.close() if gone is not None else None

    def _transport_ended(self, call: Call, reason: PhoneGone, transport: TransportEnd) -> Awaitable[None] | None:
        # Take the first terminal event synchronously. Closing the peer can emit more events.
        peer = self._retire(call, reason, transport)
        return peer.close() if peer is not None else None

    def hear(self, call: Call, said: Said) -> None:
        """Act on one message `call`'s page sent, as the channel brings it, in order."""
        # [LAW:nothing-unseen] what a message makes of the gate is part of its call, in its trace.
        with continuing(call.began.span):
            match said:
                case SessionOpened(ref=ref, membership=membership):
                    if self._session_opened is not None:
                        self._session_opened(call.asked.on_call(call.began), ref, membership)
                case ClientWords(press=press, clip=clip, text=text):
                    if call is self._call and call.asked.recognizes:
                        call.recognition.completed(press, clip, text)
                case ClientPlayed(utterance=utterance, seconds=seconds):
                    pending = call.playback.get(utterance)
                    if pending is not None and not pending.done():
                        pending.set_result(seconds)
                case bytes():
                    self._heard(call, said)
                case Silence(samples=samples):
                    call.held_back += samples
                    # [LAW:dataflow-not-control-flow] silence is the audio it stands for: it takes the path audio takes.
                    self._heard(call, Pcm(bytes(2 * samples)))
                case "arm":
                    if call.asked.arms and self._capture is not None:
                        call.armed.append(self._capture(call.asked.on_call(call.began)))
                case "disarm":
                    if call.armed:
                        _ = call.armed.popleft()
                case "cancel":
                    if call.asked.arms:
                        self.took(self._floor_control.end(self._floor_control.gate.turn, "drop", "phone push-to-talk"))
                case "start":
                    self._open(call, self._press(call), "phone push-to-talk")
                case "stop":
                    # The button ends only the clip it opened: the gate refuses a release over any other trigger's.
                    self._release_press(call, self._floor_control.gate.turn, "stop")
                case Wake() | Unreadable():
                    self._wake(call, said)
                case ModeSet(mode=mode):
                    self._set_mode(mode)
                # [LAW:nothing-unseen] each fact the page tells of its detector is its own event, so a detector that never ran, one
                # that waits on hands, one that failed and one that ran and heard nothing are four different records.
                case DetectorLoaded(browser=browser):
                    ended("phone.detector", self._record, begun(self._clock), None, browser=browser, state="loaded")
                case DetectorWaiting(browser=browser, why=why):
                    ended(
                        "phone.detector",
                        self._record,
                        begun(self._clock),
                        None,
                        browser=browser,
                        state="waiting",
                        why=why,
                    )
                case DetectorAnswered(browser=browser):
                    ended("phone.detector", self._record, begun(self._clock), None, browser=browser, state="answered")
                case DetectorFailed(browser=browser, why=why):
                    ended(
                        "phone.detector", self._record, begun(self._clock), None, why, browser=browser, state="failed"
                    )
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
                reason = self._floor_control.gate.refusal(PHONE_WAKE)
            case Unreadable():
                reason = "unreadable"
        match reason:
            case None:
                self.took(self._floor_control.move("arm", PHONE_WAKE))
                self._open(call, press, PHONE_WAKE, overlapped=isinstance(wake, Wake) and wake.overlapped)
            case _:
                self._unopened(call, press, reason)
        score = wake.score if isinstance(wake, Wake) else None
        failure = None
        if reason is not None and (why := _why(reason)).mistake:
            # An unreadable wake says what could not be read of it, which is more than the page is told.
            failure = f"the page's wake opened nothing: {wake.why if isinstance(wake, Unreadable) else why.words}"
        ended(
            "phone.wake",
            self._record,
            begun(self._clock),
            None,
            failure,
            score=score,
            threshold=THRESHOLD,
            while_speaking=self._speaking(),
            opened=reason is None,
            press=press,
        )

    def _unopened(self, call: Call, press: int, reason: UnopenedReason) -> None:
        """A press of the page's that hands answers at once, for it opened no clip."""
        match call.channel:
            case RTCDataChannel(readyState="open") as channel:
                channel.send(wire(Unopened(press, reason)))
                call.told += 1
            case _:
                pass

    def _set_mode(self, mode: PhoneListeningMode) -> None:
        """The listening mode the page set the phone to, which is the gate's for the phone, and the gate says each change."""
        match mode:
            case "wake word":
                self.took(self._floor_control.move("listen", PHONE_WAKE))
            case "off":
                self.took(self._floor_control.move("deafen", PHONE_WAKE))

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

    def _open(self, call: Call, press: int, by: Trigger, *, overlapped: bool = False) -> None:
        """`press` asks the gate for a clip at the phone, for `by`. The gate says whether it opened one: the turn it opened is
        the press's, and a press over its own trigger's open clip opens none and is answered so at once."""
        captured = None
        if by == "phone push-to-talk" and call.asked.arms:
            captured = call.armed.popleft() if call.armed else None
        elif self._capture is not None and not overlapped:
            # A delayed wake still opens a turn. It cannot claim a reading
            # the phone finished playing after the detector heard the word.
            captured = self._capture(call.asked.on_call(call.began))
        taken = self._floor_control.move("start", by)
        if "start" in taken:
            # [LAW:no-ambient-temporal-coupling] the press is bound to the turn it opened as it opens it, so the page learns its
            # clip exactly, however late either reaches it.
            turn = self._floor_control.gate.turn
            call.pressing[turn] = press
            if captured is not None:
                captured(turn)
            if call.asked.recognizes and by == "phone push-to-talk":
                call.recognition.pressed(turn, press)
                self._heard(call, Pcm(bytes(2 * round(call.rate * FRAME_SECS))))
        else:
            self._unopened(call, press, "busy")
        self.took(taken)

    def _heard(self, call: Call, audio: Pcm) -> None:
        frame = AudioFrame.from_ndarray(np.frombuffer(audio, dtype=np.int16)[None, :], format="s16", layout="mono")
        frame.sample_rate = call.rate
        for out in call.resampler.resample(frame):
            heard = out.to_ndarray().astype(np.int16).tobytes()
            # The phone's microphone as the pipeline's input, in order with the gate writes, while hands is at the phone.
            match self._floor_control.captured("phone", heard, heard, None, self._audio_in_sample_rate, 1):
                case Framed() as framed:
                    for follower in self._followers:
                        follower(framed)
                case None:
                    pass

    def _retire(
        self, call: Call | None, reason: PhoneGone, transport: TransportEnd | None = None,
    ) -> Peer | None:
        """Detach and settle an owned call once. A negotiation closes its own peer once its operation settles."""
        if call is None:
            return None
        if self._offered is call:
            self._offered = None
            outcome = CallUnreached(reason, transport)
        elif self._call is call:
            self._call = None
            with continuing(call.began.span):
                self._floor_control.go("desk")
            call.recognition.clear()
            call.stop_playback()
            # Paired access ends on revoke or listener shutdown. Tell the current page while its channel is open.
            if (
                reason in ("stopped", "disconnected") and call.grant is not None
                and call.channel is not None and call.channel.readyState == "open"
            ):
                call.channel.send('{"kind":"disconnected"}')
            outcome = CallLeft(
                reason, call.arrived_ms, call.told, call.lines, call.held_back, call.rejected,
                call.last_message_after_ms, transport,
            )
        else:
            return None
        call.retired = reason
        call.outbound.stop()
        call_ended(self._record, call.began, call.remote, call.asked, outcome)
        return None if call.negotiating else call.peer

    async def disconnect(self, grant: Grant) -> None:
        # [LAW:no-ambient-temporal-coupling] Detach both peers before either close gives another offer a chance to run.
        offered = self._offered
        call = self._call
        offer_peer = self._retire(offered, "disconnected") if offered is not None and offered.grant is grant else None
        call_peer = self._retire(call, "disconnected") if call is not None and call.grant is grant else None
        if call_peer is not None:
            await call_peer.close()
        if offer_peer is not None:
            await offer_peer.close()

    async def stop(self) -> None:
        """End the active call and any incomplete offer as the phone listener stops."""
        offered = self._retire(self._offered, "stopped")
        call = self._retire(self._call, "stopped")
        if call is not None:
            await call.close()
        if offered is not None:
            await offered.close()

    def tell(self, told: Told | Line, reply_to: ReplyTo | None = None) -> None:
        """Tell the page a milestone of the turn it is waiting on, or a line of the transcript, over the call's channel, as the
        page sends its button. With no call up, or its channel on its way shut, there is no page to tell."""
        match self._call:
            case Call(channel=RTCDataChannel(readyState="open") as channel) as call:
                if reply_to == "desk" or (
                    isinstance(reply_to, ClientCall) and reply_to != call.asked.on_call(call.began)
                ):
                    return
                match told:
                    case ClipOpened(turn=turn) | TurnUnopened(turn=turn):
                        # [LAW:single-enforcer] a press leaves `pressing` as it is answered, so it is answered once. A turn no
                        # press of the page's made, the desk's, is nothing of the page's.
                        match call.pressing.pop(turn, None):
                            case None:
                                pass
                            case press:
                                if isinstance(told, ClipOpened):
                                    call.recognition.opened(turn, told.clip.number)
                                else:
                                    call.recognition.discard(turn)
                                channel.send(wire(answer(press, told)))
                                call.told += 1
                    case ClipReleased(clip=clip):
                        channel.send(wire(Released(clip.number, self._floor_control.gate.place)))
                        call.told += 1
                    case ClipDiscarded() | ClipMilestone():
                        channel.send(wire(told))
                        call.told += 1
                    case line:
                        channel.send(wire(line))
                        call.lines += 1
            case _:
                pass

    def speech_on_client(self, destination: ClientCall, text: str, turn_id: str | None) -> ClientSpeech | None:
        """Prepare text playback for its original call. A browser call needs hub audio."""
        call = self._call
        if call is not None and call.asked.on_call(call.began) == destination and not call.asked.synthesizes:
            return None

        def request(channel: RTCDataChannel, utterance: str) -> bool:
            channel.send(json.dumps({"kind": "speak", "text": text, "utterance": utterance, "turn": turn_id}))
            return True

        async def play() -> ClientPlayback:
            playback: Playback = self
            return await playback.await_playback(destination, turn_id, begun(self._clock), request,
                                                 max(15.0, len(text) / 4.0))

        return play

    def stop_playback(self, destination: ClientCall) -> None:
        if self._call is not None and self._call.asked.on_call(self._call.began) == destination:
            self._call.stop_playback()

    def drains_readback(self, destination: ClientCall) -> bool:
        call = self._call
        return call is not None and call.asked.on_call(call.began) == destination and call.asked.drains

    async def play_readback(self, destination: ClientCall, pcm: bytes, rate: int) -> bool:
        # Ordered, bounded SCTP messages carry the exact samples whose device drain is acknowledged.
        def request(channel: RTCDataChannel, utterance: str) -> bool:
            messages = []
            for start in range(0, len(pcm), 8192):
                samples = base64.b64encode(pcm[start:start + 8192]).decode("ascii")
                messages.append(json.dumps({"kind": "pcm", "utterance": utterance, "samples": samples}))
            messages.append(json.dumps({"kind": "play", "utterance": utterance, "bytes": len(pcm), "rate": rate}))
            # [LAW:single-enforcer] A playback timeout leaves these bytes queued in SCTP. Admit the entire ASCII
            # request and reserve its retire together, before sending the first message.
            size = sum(map(len, messages)) + len(_retire_message(utterance))
            if channel.bufferedAmount + size > READBACK_BACKLOG_BYTES:
                return False
            for message in messages:
                channel.send(message)
            return True

        playback: Playback = self
        # [LAW:no-ambient-temporal-coupling] A segment takes at most one second to play.
        # Give its acknowledgement the call's usual idle allowance so a lost response
        # fails this sentence before Pipecat's ten-second timeout disables the whole output.
        wait = len(pcm) / (2 * rate) + READBACK_RECEIPT_GRACE_SECONDS
        played = playback.await_playback(destination, None, begun(self._clock), request, wait)
        return await played == "played"

    async def await_playback(
        self, destination: ClientCall, turn_id: str | None, began: Begun,
        request: Callable[[RTCDataChannel, str], bool], wait_seconds: float,
    ) -> ClientPlayback:
        call = self._call
        current = call is not None and call.asked.on_call(call.began) == destination
        utterance = began.span.traceparent
        seconds, failure = None, "the originating call has ended"
        try:
            if current and call is not None and call.channel is not None and call.channel.readyState == "open":
                played: asyncio.Future[float | None] = asyncio.get_running_loop().create_future()
                call.playback[utterance] = played
                submitted = False
                try:
                    submitted = request(call.channel, utterance)
                    if submitted:
                        # Includes time to queue and play the sentence.
                        async with self._clock.timeout(wait_seconds):
                            seconds = await played
                        if seconds is not None:
                            failure = None if seconds > 0 else "the client played no audio"
                    else:
                        failure = "the phone's readback channel is still sending previous audio"
                except TimeoutError:
                    failure = "the client did not acknowledge playback"
                except Exception as error:
                    failure = f"client playback failed: {error}"
                finally:
                    call.playback.pop(utterance, None)
                    if submitted and seconds is None and (call.asked.retires or call.asked.drains) and (
                        call.channel.readyState == "open"
                    ):
                        call.channel.send(_retire_message(utterance))
        except BaseException as error:
            ended("client.playback", self._record, began, error, client=destination, turn=turn_id)
            raise
        ended("client.playback", self._record, began, None, failure, client=destination, turn=turn_id, played_s=seconds)
        return "played" if failure is None else "undelivered"

    def call_for(self, call_id: str) -> ClientCall | None:
        if self._call is None:
            return None
        destination = self._call.asked.on_call(self._call.began)
        return destination if destination.call == call_id else None

    def play_for(self, destination: ClientCall, audio: bytes) -> asyncio.Future[bool]:
        """True once the original call's transport took the audio, false if it was lost before that."""
        call = self._call
        if call is not None and call.asked.on_call(call.began) == destination:
            return call.outbound.give(audio)
        lost: asyncio.Future[bool] = asyncio.get_running_loop().create_future()
        lost.set_result(False)
        return lost

    def play(self, audio: bytes) -> asyncio.Future[bool]:
        """Send 16-bit mono audio at the played rate to the phone; resolved once it has gone, or the call has ended."""
        match self._call:
            case None:
                raise RuntimeError("hands was told to play to the phone with no call up")
            case call:
                return call.outbound.give(audio)
