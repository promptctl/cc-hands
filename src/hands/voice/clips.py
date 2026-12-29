"""What a clip is, and the two ways a model hears one; nothing here loads Pipecat.

A clip is one span of audio the gate opened and closed: push-to-talk's press to its release, conversation mode's
detector from speech to the end of the turn, a phone's button, the wake word; or words the user typed, a clip with no
audio. The clip owner (`hands.voice.clipowner`) cuts and numbers every clip and gives each model the same samples of it,
in the order they were captured. A model is one of two things to it:

- a `Listener`, which hears every clip the gate opens as it is spoken and says what it heard, tagged by the owner with the
  clip it heard it in, and who: what cuts hands off as a person speaks over it;
- the `Transcriber`, which is given each clip the gate sent, whole, once it ends, and says what was said in it: the words
  the turn sends to the brain.

[LAW:locality-or-seam] a model added or replaced is one more listener, or another transcriber, and nothing about the
clip changes for it.
"""

import math
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Literal, Protocol

import numpy as np
import numpy.typing as npt

from hands.core.permissions import SpokenAnswer
from hands.core.place import ClientCall, ReplyTo
from hands.core.playback import Line
from hands.sessions.audit import Levels
from hands.sessions.wide import Begun

# What every clip is said in.
LANGUAGE = "en"

# The sample rate every clip is heard at: each model is given mono 16-bit samples at this rate.
RATE = 16_000

# Bytes to a second of a clip's audio.
SECOND = RATE * 2

# [LAW:one-source-of-truth] the pre-roll: how much of what was heard the clip owner keeps from before a turn opens, as
# the seconds it is and the bytes of it: the seconds are what the phone's page is told to keep (`hands.voice.phonewake`'s
# settings).
PRE_ROLL_SECONDS = 1.0
PRE_ROLL = int(PRE_ROLL_SECONDS * SECOND)


def slot(rate: int) -> int:
    """A 10 ms slot of a clip, in samples at `rate`."""
    return rate // 100


# A 10 ms slot of a clip, in samples at RATE: the unit the speaker's reference, and so what hands played, comes in.
SLOT = slot(RATE)


def buffer(rate: int) -> int:
    """The microphone's buffer, in samples at the `rate` its stream is opened at: two 10 ms slots, 20 ms, as Pipecat opens
    it, and so what each listener is given of a clip at a time."""
    return 2 * slot(rate)


# [LAW:domain-language] a trigger is what moves the gate (docs/architecture.md, "The gate has one owner and several
# triggers"). The desk has four (`hands.voice.desk`): Right Shift held alone, in every listening mode
# (`hands.voice.pushtotalk`); speech, in conversation mode (`hands.voice.deskdriver`); the wake word said, in wake word mode
# (`hands.voice.wake`); and speech in the follow-up window after hands spoke, in the other two. The phone's are its page's
# talk button, there for every call, and the wake word its page's detector heard, in its wake word mode
# (`hands.voice.phone`).
Trigger = Literal[
    "push-to-talk", "conversation mode", "wake word", "follow-up window", "phone push-to-talk", "phone wake word"
]
# What opens a clip: a trigger of the gate, or words the user typed into the conversation page
# (`hands.voice.conversationpage`), which move no gate and are heard nowhere, so they are a clip of their own.
Opener = Trigger | Literal["typed"]


@dataclass(frozen=True)
class Clip:
    """One clip, by the number the clip owner gave it as it opened, and what opened it."""

    number: int
    opener: Opener
    call: ClientCall | None = None

    @property
    def reply_to(self) -> ReplyTo:
        if self.call is not None:
            return self.call
        return "conversation" if self.opener == "typed" else "desk"


@dataclass(frozen=True)
class ReplyAddress:
    """The destination and brain turn whose tool invocation is producing speech."""

    destination: ReplyTo | None = None
    turn_id: str | None = None
    clip: Clip | None = None
    answer: SpokenAnswer | None = field(default=None, compare=False, repr=False)
    on_speech: Callable[[], None] | None = field(default=None, compare=False, repr=False)


# What the gate did with a clip of its own as it ended: sent it to be transcribed, or threw it away.
Fate = Literal["sent", "dropped"]


def dbfs(audio: bytes) -> float | None:
    """The mean power of 16-bit audio in dB below full scale, to a tenth; None where no sample of it sounds."""
    samples = np.frombuffer(audio, dtype=np.int16).astype(np.float64) / 32768
    power = float(np.dot(samples, samples))
    # [LAW:types-are-the-program] digital silence has no level in dB: it is said as an absence, not as a floor.
    return round(10 * math.log10(power / samples.size), 1) if power else None


# A clip's audio as a model hears it: mono samples in [-1, 1) at RATE.
type Samples = npt.NDArray[np.float32]


def decoded(audio: bytes) -> Samples:
    """Mono 16-bit `audio` as the samples in [-1, 1) a model hears: the one decoding of a clip, for every model alike."""
    return np.frombuffer(audio, dtype=np.int16).astype(np.float32) / np.float32(32768)


@dataclass(frozen=True, eq=False)
class Synthesis:
    """One sentence hands' TTS made into speech: its `text` as the TTS was handed it, in `voice`, `begun` as it was
    handed it, and the `line` it is a sentence of, whose it is, as written. Each making is one of its own, so a sentence
    said twice is two."""

    voice: str
    text: str
    begun: Begun
    reply_to: ReplyTo | None = None
    turn_id: str | None = None
    clip: Clip | None = None
    line: Line = field(kw_only=True)


@dataclass(frozen=True)
class Playhead:
    """Where the desk's speaker was in a synthesis as it played it: `into` it by the seconds of it played before, which
    a sentence begun before a clip opened is past its start by."""

    synthesis: Synthesis
    into: float


@dataclass(frozen=True)
class Reference:
    """10 ms of hands' own TTS as the desk's speaker played it, as the echo canceller was given it: 16-bit at the
    speaker's own rate and channels, which are not a clip's; each synthesis of the TTS in it, where in it; and whether it
    may have reached the microphone: false only where the canceller, as it was matched, had read no echo path from the
    speaker to the microphone (`hands.voice.echo.EchoPath`), in headphones, or with the speaker muted."""

    audio: bytes
    rate: int
    channels: int
    playheads: tuple[Playhead, ...]
    reached: bool

    @property
    def voices(self) -> tuple[str, ...]:
        """Each voice of the TTS in it, as the TTS made it."""
        return tuple(dict.fromkeys(playhead.synthesis.voice for playhead in self.playheads))


# What the desk's speaker played over each 10 ms of a sound: hands' TTS, or None where it played no TTS, silence or a
# cue; and None for the whole at the phone, whose own canceller is told what it plays, and hands is not.
type ReferenceFrames = tuple[Reference | None, ...] | None


@dataclass(frozen=True)
class Sound:
    """Audio of a clip, mono 16-bit at RATE: as the pipeline hears it, after the echo canceller, and as the microphone
    captured it, before; the two the same length, and the same at the phone, which is heard through no canceller. And
    what the desk's speaker was playing as it was captured, the canceller's reference, one for each 10 ms of it."""

    cancelled: bytes
    capture: bytes
    reference: ReferenceFrames

    @property
    def seconds(self) -> float:
        return len(self.cancelled) / SECOND

    @property
    def levels(self) -> Levels:
        """How loud it was on both sides of the echo canceller."""
        return Levels(dbfs(self.capture), dbfs(self.cancelled))


def voices(sound: Sound) -> tuple[str, ...]:
    """Every voice of hands' TTS that may be in `sound`, in the order first played: none where it played none, none where
    nothing it played reached the microphone, as in headphones, and none known at the phone."""
    # [LAW:one-source-of-truth] whether hands' voice can be in a sound is the canceller's reading of the echo path.
    return tuple(
        dict.fromkeys(
            voice
            for reference in sound.reference or ()
            if reference is not None and reference.reached
            for voice in reference.voices
        )
    )


@dataclass(frozen=True)
class Play:
    """One synthesis of hands' as the desk's speaker played it over a sound: from the 10 ms slot it began in, `into` it
    by as many seconds as the speaker had played of it before, to the one after the last it played in."""

    synthesis: Synthesis
    start: int
    into: float
    stop: int


def plays(sound: Sound) -> tuple[Play, ...]:
    """Each synthesis hands played over `sound`, in the order it began; none at the phone, where none is known."""
    # Read on the event loop as a clip closes, once for each 10 ms of it: where each began is kept once, and where it
    # stopped is moved on, and nothing more is made per slot.
    began: dict[Synthesis, tuple[int, float]] = {}
    last: dict[Synthesis, int] = {}
    for at, reference in enumerate(sound.reference or ()):
        for playhead in () if reference is None else reference.playheads:
            began.setdefault(playhead.synthesis, (at, playhead.into))
            last[playhead.synthesis] = at
    return tuple(Play(synthesis, start, into, last[synthesis] + 1) for synthesis, (start, into) in began.items())


class Recording:
    """The audio of the clip being gathered, as the pipeline hears it, as the microphone captured it, before the echo
    canceller, and what the speaker played over it: appended and trimmed together, so a clip is measured on both sides
    of the canceller over the very audio it is made of, and lines up with what hands was saying."""

    def __init__(self) -> None:
        self._cancelled = bytearray()
        self._capture = bytearray()
        # None once a frame with no reference is added: a recording is of one place, cleared as the place moves.
        self._reference: list[Reference | None] | None = []

    def add(self, sound: Sound, gathering: bool) -> None:
        """A frame more; while nothing is `gathering` it, only the last second is kept, the second a clip the desk was
        listening for opens with."""
        self._cancelled += sound.cancelled
        self._capture += sound.capture
        match self._reference, sound.reference:
            case list() as references, tuple() as more:
                references += more
            case _:
                self._reference = None
        # [LAW:dataflow-not-control-flow] every frame trims; gathering, it trims nothing.
        cut = 0 if gathering else max(0, len(self._cancelled) - PRE_ROLL)
        del self._cancelled[:cut]
        del self._capture[:cut]
        match self._reference:
            case list() as references:
                # One reference for each 10 ms cut.
                del references[: cut // (SLOT * 2)]
            case None:
                pass

    def clear(self) -> None:
        self._cancelled.clear()
        self._capture.clear()
        self._reference = []

    @property
    def sound(self) -> Sound:
        return Sound(
            bytes(self._cancelled), bytes(self._capture), None if self._reference is None else tuple(self._reference)
        )


@dataclass(frozen=True)
class Heard:
    """What a listener heard of the clip open: the words said in it, None where it heard none; and, where a speaker said
    some, when the first of them was first heard, in seconds after the clip opened (negative for one heard in what it
    kept from before), None where nobody did. Speech left in the sound after the echo canceller is a person's, so words
    are what cut hands off."""

    words: str | None
    barge_in_at: float | None


# A hearing: a listener's slow work on a clip, while it is open or after it closed, which the owner runs off the audio
# path, one at a time behind the listener's own hearings returned before it, bounds, and tells as one event. What the
# model made of the audio it puts on that event itself, from inside.
type Hearing = Callable[[], Awaitable[Heard]]

# What a listener has to hear of a clip after it was given more of it, or told it ended: nothing, often.
type Hearings = tuple[Hearing, ...]


# A listener's hearing has this long from when it is returned, including time it spends behind earlier hearings.
HEARING_SECONDS = 60.0


class Listener(Protocol):
    """A model hearing every clip the gate opens as it is captured, in capture order.

    [LAW:no-ambient-temporal-coupling] each call returns at once: work that takes longer runs in the hearings it returns,
    so no listener holds up the audio, another listener, or the clip, and the owner bounds and tells every piece of it.
    Whatever moves a model's own stream on (a clip's samples given, its end marked) is done in the call, before it
    returns, and a hearing only awaits a result: a lane backed up behind a slow hearing would otherwise let the next
    clip's samples reach the stream ahead of this one's end, and two clips would be heard as one.
    """

    @property
    def name(self) -> str:
        """The listener, as its hearings' events name it."""
        ...

    def opened(self, clip: Clip, before: Sound) -> Hearings:
        """`clip` opens, `before` the audio it keeps from before it opened: what was heard while the press was arming,
        or the second the desk heard while it listened."""
        ...

    def heard(self, sound: Sound) -> Hearings:
        """More of the clip open, as it was captured."""
        ...

    def ended(self, clip: Clip, fate: Fate, sound: Sound) -> Hearings:
        """The clip open ends, sent or thrown away, `sound` all of it: what the listener still has to hear of it, such as
        the last words the streaming recognizer decodes from the silence after it."""
        ...


class Transcriber(Protocol):
    """The model whose words a turn sends: given each clip the gate sent, whole, as it was heard and what hands played
    over it."""

    def transcribed(self, clip: Clip, sound: Sound) -> Awaitable[str | None]:
        """The words a person said in `clip`, None where nobody did: none of hands' own, which it knows by the text of
        what hands played over it. It raises where it cannot say."""
        ...
