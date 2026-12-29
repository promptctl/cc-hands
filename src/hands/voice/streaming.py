"""Streaming speech recognition with diarization, on NVIDIA's Nemotron Speech Streaming paired with Nemotron 3
Diarization, in hands' own process: the words of a clip heard as they are spoken, while it is still open, each with the
speaker who said it; nothing here loads Pipecat.

The pair is mlx-audio's speaker streaming session. The diarizer scores up to eight speakers in every 10 ms frame, its
speakers numbered by when each was first heard; the session masks each speaker's log-mel frames by those decisions and
runs one cache-aware FastConformer-RNNT stream per speaker, so a word comes out of exactly one speaker's stream, and never
taken back. hands keeps one session for the run and feeds it only the clips, so a speaker keeps its number from the first
clip to the last: a new session, or the session's own end, numbers everyone from 0 again (promptctl-voice-i15t.99s.gaq).

It is one listener on the clip owner (`hands.voice.clipowner`), which cuts hands off on the first words a speaker says in a
clip still open: the sound it hears has hands' voice taken out of it (`hands.voice.echo`), so speech left in it is a
person's, and a turn the voice opened barges in while the user is still speaking over hands, not once they stop.
Its words are never sent: the model is weak on conversational speech (about 20% WER on AMI, against 6 to 8% for the
batch models measured beside it), so the transcriber (`hands.voice.whisper`) says what each clip held.
"""

import math
import threading
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, cast

import numpy as np
from loguru import logger

from hands.clock import Clock
from hands.sessions.audit import Record
from hands.sessions.wide import annotate
from hands.threads import SerialThread
from hands.voice import loads, mlxthread
from hands.voice.clips import RATE, Clip, Fate, Heard, Hearings, Samples, Sound, buffer, decoded
from hands.voice.mlxthread import OnMLX
from hands.voice.speechfiles import DIARIZER, STREAMING

# The models, fetched from the Hugging Face hub into its cache on the first load, at the revisions measured for them.
MODEL = STREAMING.repo
REVISION = STREAMING.revision
DIARIZATION = DIARIZER.repo
DIARIZATION_REVISION = DIARIZER.revision

# How the pair cuts the run, which `load` reads off the models and refuses to differ: a mel frame every MEL_HOP samples,
# each needing N_FFT // 2 samples past its centre, and an encoder frame every SUBSAMPLING mel frames.
MEL_HOP = 160
N_FFT = 512
SUBSAMPLING = 8
# The recognizer's 160 ms mode, one encoder frame of look-ahead: a chunk of CHUNK mel frames.
LOOKAHEAD = 1
CHUNK = SUBSAMPLING * (1 + LOOKAHEAD)
# The diarizer's NVIDIA preset, its step committing STEP mel frames once it has heard AHEAD past them: 0.24 s, looking
# 0.08 s ahead. Measured on two speakers (AMI), the run started at five phases of the grid: every word given the speaker
# the transformers path gave it at its 1.04 s preset, where the 0.64 s preset missed two in three of the five; and a
# clip's first words 0.17 to 0.4 s after they are said, where the 1.04 s preset's took up to 1.8 s.
PRESET = "ultra_low"
STEP = 3 * SUBSAMPLING
AHEAD = 1 * SUBSAMPLING
# The hangover, in chunks: how many chunks after the last one the diarizer heard a speaker in their stream is still
# stepped. Those chunks are their log-mel frames masked to zero, which the model does not hear as silence, so the hangover
# decides how a clip's last words come out. It does not decide whether they stay in the clip: the clip's end closes every
# stream (`Session.closed`). 0 steps a stream only where its speaker is heard. Measured by scripts/measure-hangover.py on
# 578 AMI turns with known words that end in silence, on push-to-talk and in conversation mode, against 1 and 3: 0
# ends the most turns on their last word and invents the fewest words past it, in both shapes, and gives as few to
# another speaker as 1, within one. What it costs: a chunk the diarizer misses its speaker in is one their stream never
# hears, and one LibriVox reader came out 37 words short of the 12851 heard at 3 (docs/features.md).
HANGOVER_CHUNKS = 0
# The diarizer's decisions, as the session thresholds them: one for each encoder frame, every SUBSAMPLING mel frames.
FRAME = SUBSAMPLING * MEL_HOP
# The clip owner stops waiting for a live hearing after a minute. Bound pending work to that much audio, charging each
# job at least one microphone buffer.
BACKLOG_SAMPLES = 60 * RATE
BACKLOG_EXCEEDED = "the live speech recognition backlog exceeded its limit"


def steps(samples: int) -> int:
    """How many steps the diarizer has committed once the run has been fed `samples`. The session decodes a chunk only
    once the diarizer has committed its frames, and every chunk they complete in the feed that commits them, so a
    hearing on that feed finds its words, and one before it finds none."""
    first = (STEP + AHEAD - 1) * MEL_HOP + N_FFT // 2
    return 0 if samples < first else 1 + (samples - first) // (STEP * MEL_HOP)


def through(samples: int) -> int:
    """How far the run is fed, silence after a clip that ended at `samples`: until the diarizer has committed the chunk
    holding the clip's last sample, which the step committing it waits for, so the session decodes it before the clip
    closes. Silence fed past it is heard as nobody: it reaches a stream only as the HANGOVER_CHUNKS masked chunks after its
    speaker's last, and otherwise only puts the close off."""
    last = (samples - 1 + N_FFT // 2) // MEL_HOP
    committed = (last // CHUNK + 1) * CHUNK
    step = -(-committed // STEP)
    return (STEP * step + AHEAD - 1) * MEL_HOP + N_FFT // 2


@dataclass
class Fed:
    """How far a run's stream has been given samples, the silence after each clip included, kept by whoever gives them, as
    each is given, so the giver need not ask the MLX thread: the diarizer steps a feed completes are where the stream's
    words change, so a hearing is asked at each, and a clip's close is given the silence `through` its last sample.

    [LAW:no-ambient-temporal-coupling] it counts the run the session counts as it is fed (`Paired.decoded`), from the same
    start, as a Fed begins with its session: the listener makes both as it starts, and whatever feeds the pair as the
    listener does begins one on a session as a run begins it."""

    samples: int = 0

    def given(self, more: int) -> int:
        """How many of the diarizer's steps `more` samples complete, given now."""
        completed = steps(self.samples + more) - steps(self.samples)
        self.samples += more
        return completed

    def closing(self) -> int:
        """The silence that takes the clip open through its last sample, given now."""
        silence = through(self.samples) - self.samples
        self.samples += silence
        return silence


@dataclass(frozen=True)
class Said:
    """Text one speaker's stream decoded: the speaker, by when the run first heard them, 0 the first."""

    speaker: int
    text: str


# Words by speaker: a feed's in the order the session decoded them, a clip's each speaker's together, in the order they
# were first heard in it.
type Spoken = tuple[Said, ...]


@dataclass(frozen=True)
class Closed:
    """A clip's close: the speakers whose streams it closed, and the last words they decoded. A speaker can be closed
    with no word, as one the diarizer marked only for a moment is."""

    speakers: frozenset[int]
    words: Spoken


@dataclass(frozen=True)
class Active:
    """The diarizer marked `speaker` in the run's encoder frame `frame`, the FRAME samples from frame * FRAME: in the
    session's own threshold, the one its streams are masked by, so where a speaker is active is where their words are."""

    speaker: int
    frame: int


@dataclass(frozen=True)
class Decoded:
    """What a feed decoded: the text each speaker's stream added, and every frame the diarizer committed in it, by each
    speaker active in it, two in one frame where they overlap."""

    words: Spoken
    active: tuple[Active, ...]


class Session(Protocol):
    """The pair's one session for the run: fed samples, it says what each speaker's stream decoded in the chunks they
    complete, and where the diarizer heard each speaker; closed, it decodes every stream's last words and ends them, so
    none comes out in the next clip. Both run the pair on the MLX thread."""

    def decoded(self, on: OnMLX, samples: Samples) -> Decoded: ...

    def closed(self, on: OnMLX) -> Closed: ...


def words(text: str) -> str | None:
    """The words in text the model decoded, from its first word on; None where it holds no word. A sentence's full stop
    comes out only once the model hears what follows it, so a clip's text can open with the punctuation that ends the
    last."""
    first = next((at for at, character in enumerate(text) if character.isalnum()), None)
    return None if first is None else text[first:].strip()


def joined(texts: Iterable[str | None]) -> str | None:
    """Every speaker's words, as one say: None where nobody said any."""
    return " ".join(text for text in texts if text) or None


class _Extent:
    """Where the clip open falls in the run: `start` samples into it, the first `kept` of the clip what it kept from before
    it opened, `length` samples in all."""

    def __init__(self, start: int, kept: int) -> None:
        self.start = start
        self.kept = kept
        self.length = 0

    def grew(self, samples: int) -> None:
        """`samples` more of the clip open: the only way its length grows, and the silence after it is not."""
        self.length += samples

    def frame(self, frame: int) -> float | None:
        """How many seconds after the clip opened the run's encoder frame `frame` begins, None for a frame with none of the
        clip's samples in it, before the clip opened or in the silence after it."""
        start = min(max(frame * FRAME - self.start, 0), self.length)
        end = min(max((frame + 1) * FRAME - self.start, 0), self.length)
        return (start - self.kept) / RATE if end > start else None


@dataclass
class _OpenClip:
    """The clip open, as the stream heard it: each speaker's text decoded since it opened, in the order they were first
    heard in it, how much of each speaker's words hearings have said, where it falls in the run, how many seconds after
    it opened each speaker was first heard, and its close, which closes no stream until the silence after it is heard."""

    extent: _Extent
    text: dict[int, str] = field(default_factory=dict[int, str])
    said: dict[int, int] = field(default_factory=dict[int, int])
    first_heard: dict[int, float] = field(default_factory=dict[int, float])
    closed: Closed = Closed(frozenset(), ())


@dataclass(frozen=True)
class Since:
    """What a hearing of the clip open found since the last: the words each speaker added, and when the first speaker who
    added words was first heard, None for none."""

    added: Spoken
    barge_in_at: float | None


@dataclass(frozen=True)
class Ended:
    """A clip, once the stream heard the silence after it: every word each speaker said in it, how many seconds of it
    were heard, and its close."""

    words: Spoken
    seconds: float
    closed: Closed


class Stream:
    """The run's streaming recognition: one session of the pair for the whole run, fed only clips.

    [LAW:one-source-of-truth] a clip's words are what the session decoded from its opening to the silence after it, so a
    word belongs to one clip and one speaker, and a speaker keeps its number from the first clip to the last. When a
    speaker was first heard is where the session's own diarizer first marked them, so their words and the time they cut
    hands off at are the same frames.
    """

    def __init__(self, session: Session) -> None:
        self._session = session
        self._open = _OpenClip(_Extent(0, 0))

    def opened(self, on: OnMLX, samples: Samples, start: int) -> None:
        """A clip opens, `start` samples into the run, with `samples`, what it kept from before it opened: its words start
        with what they decode to."""
        self._open = _OpenClip(_Extent(start, len(samples)))
        self.heard(on, samples)

    def heard(self, on: OnMLX, samples: Samples) -> None:
        """More of the clip open."""
        self._open.extent.grew(len(samples))
        self._decoded(on, samples)

    def silence(self, on: OnMLX, samples: int) -> None:
        """`samples` of silence after the clip open, and its close, so every word in it is decoded before the next clip
        opens."""
        self._decoded(on, np.zeros(samples, np.float32))
        self._open.closed = self._session.closed(on)
        self._added(self._open.closed.words)

    def _decoded(self, on: OnMLX, samples: Samples) -> None:
        decoded = self._session.decoded(on, samples)
        self._added(decoded.words)
        for active in decoded.active:
            self._heard(active)

    def _added(self, spoken: Spoken) -> None:
        for said in spoken:
            self._open.text[said.speaker] = self._open.text.get(said.speaker, "") + said.text

    def _heard(self, active: Active) -> None:
        """A speaker heard in a frame, where it falls in the clip: a frame with none of the clip's samples in it, before the
        clip or in the silence after it, is none of anyone's voice."""
        at = self._open.extent.frame(active.frame)
        if at is not None:
            self._open.first_heard.setdefault(active.speaker, at)

    def said(self) -> Since:
        """The words each speaker added to the clip open since this was last asked, and when the first speaker who added
        words was first heard."""
        clip, added = self._open, list[Said]()
        for speaker, text in clip.text.items():
            known = words(text) or ""
            new, clip.said[speaker] = words(known[clip.said.get(speaker, 0) :]), len(known)
            added += [Said(speaker, new)] if new else []
        # [LAW:single-enforcer] the one rule of who cuts hands off: a speaker who says words. A sound the diarizer took for
        # a speaker with no words in it, a cough, cuts nothing off.
        barge_in_at = min(
            (clip.first_heard[said.speaker] for said in added if said.speaker in clip.first_heard), default=None
        )
        return Since(tuple(added), barge_in_at)

    def ended(self) -> Ended:
        """The clip open, heard to the silence after it."""
        clip = self._open
        spoken = tuple(Said(speaker, said) for speaker, text in clip.text.items() if (said := words(text)))
        return Ended(spoken, round(clip.extent.length / RATE, 3), clip.closed)


@dataclass(frozen=True)
class Broken:
    """The run's streaming recognition when it can no longer hear clips. Each clip ends failed with why."""

    error: str

    def said(self) -> Since:
        """No word, which the clip's end says why of."""
        return Since((), None)

    def ended(self) -> Ended:
        raise RuntimeError(self.error)


class StreamingRecognizer:
    """The run's stream on a line of its own: a listener on the clip owner, given each clip's audio as it is spoken and told
    when it ends, which the owner waits on only in the hearings it returns. The line fetches the pair, then runs its load
    and every decode on the MLX thread, waiting for each: a download holds up only the stream, and the MLX thread holds one
    piece of the stream's at a time, so other models' work waits behind no more than that.

    [LAW:no-ambient-temporal-coupling] what moves the stream is queued on the line inside the call that brings it, so a
    clip's end lands behind its last audio and ahead of the next clip's first; a hearing only waits on what the stream
    says at its place in that line.
    """

    name = "streaming"

    # The run's stream, set by the line's first work and read only by the work queued behind it, on the same thread.
    _stream: Stream | Broken

    def __init__(self, clock: Clock, model: Callable[[int], Callable[[OnMLX], Session]], record: Record) -> None:
        self._clock = clock
        self._record = record
        # The capture path reserves and the streaming line releases sample charges. None marks a run that fell behind.
        self._budget = threading.Lock()
        self._available: int | None = BACKLOG_SAMPLES
        # The models are fetched and load on the line first, so clips spoken meanwhile wait behind them, and nothing else does.
        self._line = SerialThread("Streaming")
        self._line.give(lambda: self._load(model))
        # Kept by the thread that gives the line its work and never read on the line: what a piece needs of it is taken as
        # it is given.
        self._fed = Fed()

    def _load(self, model: Callable[[int], Callable[[OnMLX], Session]]) -> None:
        """The run's stream, on the pair made with HANGOVER_CHUNKS; or, where it fails to load, one that fails each clip with why.
        [LAW:nothing-unseen] the load is a unit of its own, as the transcriber's is."""
        try:
            with loads.loading(self._clock, "streaming.loaded", self._record):
                annotate(
                    model=MODEL,
                    revision=REVISION,
                    transcription_delay_ms=CHUNK * MEL_HOP * 1000 // RATE,
                    diarization=DIARIZATION,
                    diarization_revision=DIARIZATION_REVISION,
                    preset=PRESET,
                    hangover_chunks=HANGOVER_CHUNKS,
                )
                # [LAW:one-source-of-truth] the hangover the event says is the one the session is made with: fetched here, on
                # the line, and made on the MLX thread.
                self._stream = Stream(mlxthread.call(model(HANGOVER_CHUNKS)))
        except Exception as error:
            self._stream = Broken(f"the models did not load: {type(error).__name__}: {error}")

    def opened(self, clip: Clip, before: Sound) -> Hearings:
        """`clip` opens: what it kept from before it opened is the start of its words."""
        start = self._fed.samples
        return self._feeding(before.cancelled, lambda on, stream, samples: stream.opened(on, samples, start))

    def heard(self, sound: Sound) -> Hearings:
        """More of the clip open, decoded behind everything given before it."""
        return self._feeding(sound.cancelled, lambda on, stream, samples: stream.heard(on, samples))

    def _reserve(self, samples: int) -> int | None:
        charge = max(buffer(RATE), samples)
        with self._budget:
            if self._available is None:
                return None
            if charge <= self._available:
                self._available -= charge
                return charge
            self._available = None
        logger.error(BACKLOG_EXCEEDED)
        return None

    def _release(self, charge: int) -> None:
        with self._budget:
            if self._available is not None:
                self._available += charge

    def _overflowed(self) -> bool:
        with self._budget:
            return self._available is None

    def _working[T](self, charge: int, work: Callable[[], T]) -> T:
        try:
            return work()
        finally:
            self._release(charge)

    def _feeding(self, audio: bytes, move: Callable[[OnMLX, Stream, Samples], None]) -> Hearings:
        charge = self._reserve(len(audio) // 2)
        if charge is None:
            return ()
        try:
            pending = [decoded(audio)]
        except BaseException:
            self._release(charge)
            raise
        completed = self._fed.given(len(pending[0]))

        def feed() -> None:
            # The serial lines may still hold the last callable while they wait for another job.
            try:
                self._moved(lambda on, stream: move(on, stream, pending.pop()))
            finally:
                pending.clear()

        if not completed:
            self._line.give(lambda: self._working(charge, feed))
            return ()

        def read() -> Since:
            feed()
            return self._stream.said()

        # [LAW:no-ambient-temporal-coupling] read on this feed's line item, before any later feed can add its words.
        said = self._line.settles(lambda: self._working(charge, read))

        async def hear() -> Heard:
            since = await said
            if self._overflowed():
                since = Since((), None)
            # [LAW:nothing-unseen] the words each speaker added in this hearing: the clip's whole is on its end's.
            annotate(added=since.added)
            return Heard(joined(each.text for each in since.added), since.barge_in_at)

        return (hear,)

    def _moved(self, move: Callable[[OnMLX, Stream], None]) -> None:
        """Move the run's stream on the MLX thread, waited for on the line. [LAW:no-silent-failure] decoding that raises
        leaves the models' caches, and the grid hearings are timed on, in a state nothing vouches for: the stream is broken
        from there, and the clip it broke in and every one after it end failed with why."""
        if self._overflowed():
            self._stream = Broken(BACKLOG_EXCEEDED)
            return
        stream = self._stream
        if isinstance(stream, Broken):
            return

        def decode(on: OnMLX) -> None:
            # A feed already waiting for the MLX thread may also have outlived the backlog.
            if not self._overflowed():
                move(on, stream)

        try:
            mlxthread.call(decode)
        except Exception as error:
            # Each clip from here fails saying why; where in the pair it broke is said once, here.
            logger.opt(exception=error).error("the streaming session's decoding broke; no clip is heard live from here")
            self._stream = Broken(f"decoding failed: {type(error).__name__}: {error}")

    def _ended(self, silence: int) -> Ended:
        """The clip open, heard through the silence after it, on the line."""
        self._moved(lambda on, stream: stream.silence(on, silence))
        if self._overflowed():
            raise RuntimeError(BACKLOG_EXCEEDED)
        return self._stream.ended()

    def ended(self, clip: Clip, fate: Fate, sound: Sound) -> Hearings:
        """The clip open ends, sent or dropped: every word each speaker said in it, the last of them after it closed,
        which cut nothing; told so what hands heard live can be read beside what the transcriber heard of the same clip."""
        silence = self._fed.closing()
        charge = self._reserve(silence)
        ended = (
            None if charge is None else self._line.settles(lambda: self._working(charge, lambda: self._ended(silence)))
        )

        async def close() -> Heard:
            # [LAW:nothing-unseen] the silence after a clip differs with where on the grid it ended, and costs decode.
            annotate(fate=fate, silence=round(silence / RATE, 3))
            # [LAW:single-enforcer] a clip the broken stream did not hear raises, and the owner fails this hearing with why.
            if ended is None:
                raise RuntimeError(BACKLOG_EXCEEDED)
            heard = await ended
            # [LAW:nothing-unseen] the close's words are among the clip's, told apart: what the floor decoded, not the feed.
            annotate(words=heard.words, seconds=heard.seconds, closed=heard.closed.speakers, closing=heard.closed.words)
            return Heard(joined(said.text for said in heard.words), None)

        return (close,)


def speaker(label: str) -> int:
    """[LAW:parse-dont-validate] the session's `speaker_<n>`, as the number it is."""
    match label.split("_"):
        case ["speaker", number] if number.isdigit():
            return int(number)
        case _:
            raise ValueError(f"the session named a speaker {label!r}, not speaker_<n>")


class DiarizerState(Protocol):
    """Nemotron 3 Diarization's streaming state, as hands reads it: how many encoder frames it has committed."""

    @property
    def frames_processed(self) -> int: ...


class Diarizer(Protocol):
    """Nemotron 3 Diarization at PRESET, as hands holds it beside the recognizer: its streaming state begun, and fed a
    run's samples with it. [LAW:types-are-the-program] what hands reads of mlx-audio's untyped model, and no more."""

    def init_streaming_state(self) -> DiarizerState: ...

    def feed(self, samples: Samples, state: DiarizerState, /) -> tuple[object, DiarizerState]: ...


@dataclass
class Paired:
    """The run's session of the pair, mlx-audio's own: given any partition of the run, it holds the samples back until
    they complete a diarizer step, decodes every chunk the diarizer has committed, and says where the diarizer heard each
    speaker in it."""

    session: Any
    # The diarizer the session was made with (`load`), as hands reads it, typed.
    diarizer: Diarizer
    # The frames the diarizer marked a speaker in, since the last feed returned.
    _active: list[Active] = field(default_factory=list[Active])
    # What the session has not been fed yet, all of it short of a step.
    _pending: list[Samples] = field(default_factory=list[Samples])

    def __post_init__(self) -> None:
        """Hear each chunk's speakers as the session takes it.

        [LAW:locality-or-seam] exception: mlx-audio thresholds the diarizer's probabilities as it masks each chunk and
        keeps the decision nowhere: in 0.6.2, speaker_streaming.py line 176, `activity = speaker_activity(...)` is a
        local of `_push_features`, handed on only to `mask_features` and the gate history's `mx.any`, module functions
        every session in the process shares, so it cannot be taken as it is computed without replacing those for all
        of them (promptctl-voice-i15t.qg8.35b proposes the session say it upstream). So this wraps the session's own step
        that takes the chunks, here alone, on the version pyproject pins exactly, and thresholds the same probabilities
        with the session's own function, factor and threshold. Thresholding every chunk taken at once is the same as one
        by one: a chunk is a whole number of factor frames (line 104, `chunk_mel = (...) * self.factor`), so no average
        spans two chunks, and the frames a speaker is active in are those their stream heard."""
        session = self.session
        push = session._push_features

        def pushed(mel: Any, probs: Any, *, final: bool = False) -> Any:
            # Imported where a chunk is taken, not where this is built: mlx-audio's import costs ~1.8 s, which a `Paired`
            # that takes no chunk (the unit tests') need not pay.
            import mlx.core as mx
            from mlx_audio.stt.models.nemotron_asr.speaker_streaming import speaker_activity

            first, pending = session._mel_offset, session._probs
            updates = push(mel, probs, final=final)
            taken = session._mel_offset - first
            match taken:
                case 0:
                    # A feed that completes no chunk: nothing to threshold.
                    return updates
                case _:
                    heard = mx.concatenate([pending, probs], axis=0)[:taken]
                    frames, speakers = np.nonzero(np.array(speaker_activity(heard, session.factor, session.threshold)))
                    self._active += [
                        Active(int(each), first // session.factor + int(frame))
                        for frame, each in zip(frames, speakers, strict=True)
                    ]
                    return updates

        session._push_features = pushed

    def decoded(self, on: OnMLX, samples: Samples) -> Decoded:
        self._pending.append(samples)
        # [LAW:one-source-of-truth] the run's position is the count the session keeps.
        # [LAW:locality-or-seam] exception: mlx-audio keeps that count only on its private frontend, read here alone, on
        # the version pyproject pins exactly. Every feed of the session reads the GPU synchronously for each diarizer
        # speaker (mlx-audio's sortformer.py), and one short of a step can decode nothing, so it is put off: over a
        # paravirtual GPU those reads were a third of the decoding.
        fed = self.session._frontend.total_samples
        match steps(fed + sum(map(len, self._pending))) - steps(fed):
            case 0:
                return Decoded((), ())
            case _:
                whole, self._pending = np.concatenate(self._pending), []
                words = tuple(Said(speaker(delta.speaker), delta.text) for delta in self.session.feed(whole))
                active, self._active = tuple(self._active), []
                return Decoded(words, active)

    def reset(self, on: OnMLX) -> None:
        """A new session, as a run begins one, with nothing kept of a run that stopped part way through a step."""
        self.session.reset()
        self._active, self._pending = [], []

    def closed(self, on: OnMLX) -> Closed:
        """Every speaker's stream given a chunk of silence as its last and ended, its last token decoded, and the gate
        history emptied, so a stream is made again only for a speaker the diarizer marks in a later clip; the diarizer is
        left as it is, so speakers keep their numbers.

        [LAW:locality-or-seam] exception: mlx-audio closes only the whole session (`feed(final=True)`, the diarizer
        with it), so this reaches its per-speaker state, here alone, on the version pyproject pins exactly;
        promptctl-voice-i15t.qg8.35b proposes the close upstream."""
        import mlx.core as mx

        assert not self._pending, "`through` ends every clip on a step: samples left over would land in the next clip"
        session, last = self.session, list[Said]()
        speakers, config = frozenset[int](session._encoders), session.model.preprocessor_config
        # [LAW:one-source-of-truth] silence as the model's frontend hears it, the log of zero power plus its guard (the
        # chunked frontend takes only unnormalized models): one chunk, the one frame of right context a stream needs past
        # its speaker's last chunk. More invents words: on AMI's fifth clip at a hangover of 3 chunks, two chunks gave its second
        # speaker "Wall.", four "Walk.", where one gives them none.
        floor = mx.full((1, session.chunk_mel, config.features), math.log(config.log_zero_guard_value))
        for number in sorted(speakers):
            encoder, decoder, start, text = (
                session._encoders.pop(number),
                session._decoders.pop(number),
                session._mel_offset // session.factor,
                "",
            )
            for encoded in encoder.push(floor, final=True):
                prompted = session.model.apply_prompt(encoded, session.language)
                encoder.materialize(prompted)
                text += "".join(token.text for token in decoder.decode(prompted, start))
                start += prompted.shape[1]
            last += [Said(number, text)] if text else []
        session._history.clear()
        return Closed(speakers, tuple(last))


def diarizer(on: OnMLX, weights: Path) -> Diarizer:
    """Nemotron 3 Diarization at PRESET, from `weights`, the directory `fetched` fetched it into.

    [LAW:parse-dont-validate] a diarizer that cuts the run other than `steps` says is refused here, so no hearing is timed
    on a grid it does not commit on."""
    # mlx-audio ships no types.
    from mlx_audio.utils import get_model_name_parts
    from mlx_audio.vad import load as loaded

    # [LAW:one-source-of-truth] the model's class is told by its repository's name, as a load by that name tells it.
    model = cast(Any, loaded(weights, model_name_parts=get_model_name_parts(DIARIZATION)))
    model.set_streaming_config(PRESET)
    modules, processor, factor = (
        model.config.modules_config,
        model.config.processor_config,
        model.config.encoder_config.subsampling_factor,
    )
    cut = (
        processor.sampling_rate,
        processor.hop_length,
        processor.n_fft,
        modules.chunk_len * factor,
        modules.chunk_right_context * factor,
    )
    if cut != (RATE, MEL_HOP, N_FFT, STEP, AHEAD):
        raise ValueError(
            f"{DIARIZATION} at {PRESET} cuts the run as (rate, mel hop, FFT, step, look-ahead) {cut}; hands times its hearings on {(RATE, MEL_HOP, N_FFT, STEP, AHEAD)}"
        )
    # [LAW:types-are-the-program] mlx-audio's model, typed as what hands reads of it from here on.
    return cast(Diarizer, model)


def fetched(hangover_chunks: int) -> Callable[[OnMLX], Paired]:
    """The pair, fetched into the hub's cache now unless it is there already: what makes the run's session of it at
    `hangover_chunks` (`load`) from the directories fetched, on the MLX thread, which a download never holds up."""
    recognizer = STREAMING.mlx_path()
    diarization = DIARIZER.mlx_path()
    return lambda on: load(on, recognizer, diarization, hangover_chunks)


def load(on: OnMLX, recognizer: Path, diarization: Path, hangover_chunks: int) -> Paired:
    """The run's session of the pair, from the directories each model was fetched into, each speaker's stream stepped
    `hangover_chunks` chunks past the last the diarizer heard them in: a few seconds on this Mac, on MLX's default device, which is
    the CPU where there is no Metal. [LAW:types-are-the-program] a load given a directory reads it alone, so a load never
    asks the hub."""
    from mlx_audio.stt import load as loaded
    from mlx_audio.utils import get_model_name_parts

    model = cast(Any, loaded(recognizer, model_name_parts=get_model_name_parts(MODEL)))
    # [LAW:parse-dont-validate] the session checks the two models hear the same rate and hop, and `diarizer` that they
    # are hands'; this, the recognizer's own FFT, which places a clip's last mel frame for `through`, and the chunk
    # the hangover counts in.
    if model.preprocessor_config.n_fft != N_FFT:
        raise ValueError(
            f"{MODEL} frames the run with an FFT of {model.preprocessor_config.n_fft}; hands places a clip's last mel frame on {N_FFT}"
        )
    stepped = diarizer(on, diarization)
    session = model.create_speaker_streaming_session(
        stepped,
        att_context_size=[model.default_att_context_size[0], LOOKAHEAD],
        # mlx-audio's gating buffer counts the last chunk the speaker was heard in as well as the hangover.
        cache_gating_buffer_size=hangover_chunks + 1,
    )
    if session.chunk_mel != CHUNK:
        raise ValueError(
            f"{MODEL}'s session takes chunks of {session.chunk_mel} mel frames; hands gates speakers in chunks of {CHUNK}"
        )
    return Paired(session, stepped)
