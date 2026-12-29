"""The work around the models for a turn the voice opened, for whoever owns the turn: the rules of how it ends are
`hands.voice.voiceturn`.

Two models listen to a microphone, heard through the echo canceller as every buffer is: Silero's voice activity detector
says where speech starts and stops, and at each stop Smart Turn says whether it is the end of the turn or a pause inside
it, from how the speech ended. `Life` is what is done with them for a turn the voice opened: resetting them at a wake,
feeding Smart Turn what it is fed, judging, clearing as a turn ends, and setting the deadlines a turn asks for. It holds
no turn: which turn is open is its owner's, the desk's phase or the gate's, and each thing it is asked names the turn it is
for. What it makes names the turn too, so its owner applies it only to that turn.
"""

import asyncio
from collections import deque
from collections.abc import AsyncGenerator, Awaitable, Callable, Generator
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from functools import partial
from typing import Protocol

from pipecat.audio.vad.vad_analyzer import VADState

from hands.clock import Clock
from hands.sessions import wide
from hands.sessions.wide import WideEvent, annotate, unit
from hands.voice import voiceturn
from hands.voice.clips import RATE
from hands.voice.voiceturn import Speaking, SpeechStarted, SpeechStarting, SpeechStopped, Told, Turn, TurnEnded

MODEL_SECONDS = 60.0
# About a minute of 50 Hz capture. Audio and control events share one FIFO budget.
MAX_PENDING_TURN_EVENTS = 3_000


@asynccontextmanager
async def model_deadline(clock: Clock, failure: str) -> AsyncGenerator[None]:
    """Bound a turn driver's wait on a model while capture can keep delivering audio."""
    # [LAW:no-silent-failure] A native call can outlive its await. Fail the driver so the supervisor stops the run
    # before a later turn can reuse those models.
    bound = clock.timeout(MODEL_SECONDS)
    try:
        async with bound:
            yield
    except TimeoutError as error:
        if bound.expired():
            raise TimeoutError(f"{failure} within {MODEL_SECONDS:g} s") from error
        raise


class TurnEvents[Event]:
    """A turn driver's pending events. Capture callbacks and deadlines can outlive the driver that takes them."""

    def __init__(self, name: str) -> None:
        self._name = name
        self._queue: deque[Event] | None = deque()
        self._waiting: asyncio.Future[None] | None = None
        self._overrun = False

    def put_nowait(self, event: Event) -> None:
        if self._queue is None:
            return
        if len(self._queue) == MAX_PENDING_TURN_EVENTS:
            # [LAW:no-silent-failure] The driver fails as it resumes. The caller may be delivering capture or
            # writing the gate, so release the backlog here and let the caller finish its work.
            self._overrun = True
            self.close()
            return
        self._queue.append(event)
        self._wake()

    def check(self) -> None:
        """Raise before the driver steps work it received before the overrun."""
        if self._overrun:
            raise RuntimeError(f"{self._name} turn driver exceeded {MAX_PENDING_TURN_EVENTS:,} pending events")

    async def get(self) -> Event:
        # The one reader waits on the signal without taking ownership of the queue.
        if self._queue is not None and not self._queue:
            self._waiting = asyncio.get_running_loop().create_future()
            try:
                await self._waiting
            finally:
                self._waiting = None
        self.check()
        if self._queue is None:
            raise RuntimeError("the turn driver stopped taking events")
        return self._queue.popleft()

    def close(self) -> None:
        # [LAW:no-ambient-temporal-coupling] Even a callback or failure traceback that outlives the driver keeps no PCM.
        self._queue = None
        self._wake()

    def _wake(self) -> None:
        if self._waiting is not None and not self._waiting.done():
            self._waiting.set_result(None)

    @asynccontextmanager
    async def receiving(self) -> AsyncGenerator[None]:
        try:
            yield
        finally:
            self.close()


@dataclass(frozen=True, kw_only=True)
class TurnMetrics:
    """Pipecat's turn metrics, the two hands reads: how sure Smart Turn was that the turn is complete, and how long its
    inference took (Pipecat's `e2e_processing_time_ms`, timed around the model's prediction alone). [LAW:one-source-of-truth]
    not Pipecat's `TurnMetricsData`, whose `is_complete` would be a second copy of the verdict's."""

    probability: float
    inference_ms: float


@dataclass(frozen=True, kw_only=True)
class Verdict:
    """Smart Turn's verdict on a pause: whether it ends the turn; its metrics, none for a segment with no audio in it; and
    of the silence that had run since the speech when Smart Turn was asked, how much the model judged."""

    complete: bool
    metrics: TurnMetrics | None
    trailing_silence_secs: float
    judged_silence_secs: float


class TurnDetector(Protocol):
    """What a turn's life asks of the models that listen: Silero's detector and Smart Turn, in one."""

    @property
    def pending_samples(self) -> int: ...
    def detect(self, audio: bytes) -> Awaitable[VADState]: ...
    def finish_detection(self) -> Awaitable[VADState | None]: ...
    def heard(self, audio: bytes, speech: bool) -> bool: ...
    def judge(self) -> Awaitable[Verdict]: ...
    def clear(self) -> None: ...
    def reset(self, *, after_wake: bool = False) -> None: ...


@dataclass(frozen=True)
class Detected:
    """What one buffer of audio said: where the detector's state moved, and whether Smart Turn's silence ran out in a turn
    that was open."""

    changes: tuple[Told, ...]
    silence: TurnEnded | None

    def told[Between](self, between: tuple[Between, ...] = ()) -> tuple[Told | Between, ...]:
        """What the buffer said, in the one order it is stepped in: the speech, then what else its owner heard of the buffer
        (the desk's wake word), then the silence."""
        return (*self.changes, *between, *([self.silence] if self.silence else []))


class Life:
    """The work around the models for the turns of one stream of audio: the deadlines each asks are told to `later`, and a
    verdict that ends a turn is told to `first`, which puts it before everything its owner was told that it has yet to
    step. A verdict is stepped as it is given, ahead of what was heard while Smart Turn thought, so it ends the turn it
    judged and no turn opened since: the rule is here, once, for every owner.

    The models take one use at a time: a use begun while another is in flight is refused out loud. The owner of the turn
    orders them, as the desk's loop does by awaiting each use before the next; an owner whose judge runs beside its next
    buffer keeps them apart itself."""

    def __init__(
        self,
        clock: Clock,
        turn_detector: TurnDetector,
        later: Callable[[Told], None],
        first: Callable[[Told], None],
        emit: Callable[[WideEvent], None],
        name: str,
    ) -> None:
        self._clock = clock
        self._turn_detector = turn_detector
        self._later = later
        self._first = first
        self._emit = emit
        # The unit of work each verdict is: `<name>.judged`.
        self._name = name
        # The silence the last buffer was heard in, as the detector said it.
        self._detected = VADState.QUIET
        # First captured sound of an ongoing utterance. Reopening detection
        # for a follow-up can report that same utterance a second time.
        self.speech_at: float | None = None
        self._pending_at: float | None = None
        # The use of the models in flight, if one is.
        self._in_use: str | None = None

    @contextmanager
    def _using(self, use: str) -> Generator[None]:
        # [LAW:no-silent-failure] a use of the models beside another would clear Smart Turn under its own judge, or feed it
        # audio the judge was not asked about, and say nothing.
        if self._in_use is not None:
            raise RuntimeError(f"the models were asked to {use} while they {self._in_use}")
        self._in_use = use
        try:
            yield
        finally:
            self._in_use = None

    def reset(self, *, after_wake: bool = False) -> None:
        """Hear on as if nothing came before: Silero is quiet until sure of speech again, and Smart Turn holds none."""
        with self._using("reset"):
            self._turn_detector.reset(after_wake=after_wake)
        self._pending_at = None
        self._detected = VADState.QUIET
        self.speech_at = None

    def reset_speech_state(self) -> None:
        """Forget the silence the last buffer was heard in, so the speech the next buffer says starts as any speech does."""
        self._detected = VADState.QUIET

    def moved(self, was: Turn | None, now: Turn | None) -> None:
        """The owner's turn went from `was` to `now`, by its own rules or by something outside its life, a gate that took
        it. Smart Turn starts the next turn with no speech of the last in it: Pipecat clears it only as a verdict or the
        silence completes a turn, so a turn thrown away, sent at the limit or taken is cleared here. A turn that opened is
        reset if a wake opened it, and its deadlines are set."""
        if voiceturn.closed(was, now) is not None:
            with self._using("clear"):
                self._turn_detector.clear()
        # [LAW:types-are-the-program] the models are reset where the wake word opened the turn, so the question starts
        # like any speech and Smart Turn judges it without the wake word.
        if isinstance(voiceturn.opened(was, now), voiceturn.Waiting):
            self.reset(after_wake=True)
        for at, told in voiceturn.asked(was, now):
            self._clock.call_at(at, partial(self._later, told))

    async def hear(self, audio: bytes, speech_allowed: bool, turn: Turn | None, *, captured_at: float | None = None) -> Detected:
        """Hear a buffer: detect, and feed Smart Turn where the detector is sure of speech and `speech_allowed`, as Pipecat
        feeds it, so the room heard otherwise is trimmed as silence is. `turn` is the one open as it is heard: the silence
        that runs out in it ends it, and in no turn it ends nothing."""
        with self._using("hear a buffer"):
            async with model_deadline(self._clock, f"Silero did not detect speech at the {self._name}"):
                state = await self._turn_detector.detect(audio)
            silent_too_long = self._turn_detector.heard(audio, speech_allowed and state == VADState.SPEAKING)
        # [LAW:no-ambient-temporal-coupling] One detector frame can span multiple microphone
        # callbacks and the end of a readback. Keep the first sample even across a delayed callback.
        at = self._pending_at if self._pending_at is not None else captured_at
        pending = self._turn_detector.pending_samples
        if not pending or captured_at is None:
            self._pending_at = None
        elif pending <= len(audio) // 2:
            self._pending_at = captured_at + (len(audio) // 2 - pending) / RATE
        changes = self._observed(state, at, speech_allowed)
        return Detected(changes, TurnEnded("silence", turn.id) if silent_too_long and turn is not None else None)

    def _observed(self, state: VADState, at: float | None, speech_allowed: bool) -> tuple[Told, ...]:
        if state == VADState.QUIET or not speech_allowed:
            self.speech_at = None
        elif self.speech_at is None:
            self.speech_at = at
        changes = _changed(self._detected, state, self._clock)
        self._detected = state
        return changes

    async def finish_detection(self) -> Detected:
        """Decide the last partial detector frame before closing the window to new speech."""
        with self._using("finish detection"):
            async with model_deadline(self._clock, f"Silero did not finish detecting speech at the {self._name}"):
                state = await self._turn_detector.finish_detection()
        if state is None:
            return Detected((), None)
        at, self._pending_at = self._pending_at, None
        return Detected(self._observed(state, at, True), None)

    async def judge(self, turn: Speaking) -> bool:
        """Ask Smart Turn whether the speech that just stopped ends `turn`: its own unit of work, with its verdict. Whether
        it was judged complete; the verdict that ends the turn names it, and is the owner's next to step."""
        with self._using("judge"), unit(f"{self._name}.judged", self._emit, wide.begun(self._clock)):
            async with model_deadline(self._clock, f"Smart Turn did not judge {self._name} turn {turn.id}"):
                verdict = await self._turn_detector.judge()
            metrics = verdict.metrics
            # [LAW:nothing-unseen] the verdict, how sure of it the model was, and how much of the silence that had run it
            # judged; no metrics is a segment with no audio in it.
            annotate(
                complete=verdict.complete,
                probability=None if metrics is None else metrics.probability,
                inference_ms=None if metrics is None else metrics.inference_ms,
                trailing_silence_secs=verdict.trailing_silence_secs,
                judged_silence_secs=verdict.judged_silence_secs,
            )
        if verdict.complete:
            self._first(TurnEnded("verdict", turn.id))
        return verdict.complete


def _changed(was: VADState, now: VADState, clock: Clock) -> tuple[Told, ...]:
    """What the detector's state moving from `was` to `now` says of the speech."""
    match was, now:
        case VADState.QUIET, VADState.STARTING:
            return (SpeechStarting(),)
        case VADState.QUIET | VADState.STARTING, VADState.SPEAKING:
            return (SpeechStarted(clock.now()),)
        case VADState.STARTING | VADState.SPEAKING | VADState.STOPPING, VADState.QUIET:
            return (SpeechStopped(),)
        case _:
            return ()
