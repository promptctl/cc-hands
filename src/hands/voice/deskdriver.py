"""The desk's turn detector and its driver: the models that hear the room between turns, and the one task that steps the desk
(`hands.voice.desk`) with everything it hears.

Two models listen to the desk's microphone, heard through the echo canceller as every buffer is: Silero's voice
activity detector says where speech starts and stops, a silence shorter than `STOP_SECS` being inside the speech, and
at each stop Smart Turn says whether it is the end of the turn or a pause inside it, from how the speech ended. A pause
it judges a thought still going holds the turn open; if the silence then runs on to Smart Turn's own `stop_secs`, the
turn ends there. They hear for conversation mode and for the wake word alike, and the wake word's own model beside
them (`hands.voice.wake`). What is done with the two models for a turn the voice opened is `hands.voice.turnlife`, which
the desk runs and anything else that hears a person speak can; this module is the desk's own part, its push-to-talk, its taps and
its listening mode.

The desk moves the gate with push-to-talk's own moves, so the gate, the clip owner, and the cues take a turn the voice
opened as they take a held one: speech starting arms the microphone, speech confirmed opens the turn, a start that was
only a noise disarms it, and the end of the turn sends it. Listening, the desk keeps the second before each turn opens, so
the words said while the detector made sure of them are in it.
"""

import asyncio
import concurrent.futures
import math
from abc import ABC
from collections import deque
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from contextlib import AbstractAsyncContextManager, AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, replace
from functools import partial
from typing import Any, Literal, Protocol, cast, get_args, override

import numpy as np
import numpy.typing as npt
from pipecat.audio.turn.base_turn_analyzer import EndOfTurnState
from pipecat.audio.turn.smart_turn.base_smart_turn import BaseSmartTurn
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams, VADState
from pipecat.metrics.metrics import TurnMetricsData

from hands.clock import Clock
from hands.sessions import wide
from hands.sessions.channel import Incoming
from hands.sessions.wide import WideEvent, annotate, count, unit
from hands.threads import off_loop
from hands.voice import loads, mlxthread, voiceturn
from hands.voice.clips import PRE_ROLL_SECONDS, RATE, Trigger, samples_before
from hands.voice.desk import (
    Act,
    ByHand,
    Chosen,
    Closer,
    Desk,
    Event,
    FollowUpWindowClosed,
    FollowUpWindowOpened,
    FollowUpWindowOver,
    HeldAnswer,
    InputChanged,
    Loading,
    Made,
    ModeChanged,
    ModelReset,
    ModelsLoaded,
    NoFollowUpWindow,
    Resting,
    Served,
    Unopened,
    WakeRefused,
    Woken,
    changes_source,
    model_reset,
    step,
    turn_of,
)
from hands.voice.floorcontrol import Move
from hands.voice.handsvoice import HandsStoppedSpeaking, HandsVoice, RoomAudio
from hands.voice.listening import LISTENING_MODES, Choice, Driving, ModeChoice, WakeUnavailable
from hands.voice.mlxthread import OnMLX
from hands.voice.pushtotalk import (
    MAX_SPEECH_SECONDS,
    Arming,
    KeyEvent,
    Pressed,
    Released,
    Talking,
    TapInterrupted,
    TimedOut,
)
from hands.voice.speechfiles import TURN
from hands.voice.turnlife import Detected, Life, TurnDetector, TurnEvents, TurnMetrics, Verdict, model_deadline
from hands.voice.voiceturn import Judging, TurnEnded

# The silence that ends speech: a pause between words is shorter, so it is inside the speech. At Pipecat's 0.2 s, tuned
# for Smart Turn, Smart Turn judged every such pause, and a phrase said before one read to it as complete, so each
# phrase was a turn (the real-model test in tests/test_deskdriver_models.py fails at 0.2). The price is that every turn ends this
# long after the speech does, before Smart Turn is asked. It sets when Smart Turn is asked, not what it judges.
STOP_SECS = 0.8

# A confirmed wake can arrive partway into a short request. "Hey Hands stop" leaves five
# voiced Silero frames. Require four new frames after the wake, never the wake alone.
WAKE_START_SECS = 0.128

# The most of the silence after the speech that Smart Turn judges a pause with, however long the detector waited before
# asking: its makers run it once their VAD has heard 200 ms of silence, and want its training samples to end with about
# that much (smart-turn's docs/data_generation_contribution_guide.md). Shown the whole wait, it hears the silence as an end.
MAX_JUDGED_SILENCE_SECS = 0.2


# Smart Turn v3.2 ported to MLX, fetched from the Hugging Face hub into its cache on the first load, at the revision
# measured for it.
SMART_TURN = TURN.repo
SMART_TURN_REVISION = TURN.revision
# The port's weights, under the name its repository gives them: in the hub's cache once the port is fetched.
SMART_TURN_WEIGHTS = "model.safetensors"


class Unported(Exception):
    """Smart Turn's port could not be fetched or loaded, and why."""


def fetched() -> Callable[[OnMLX], Any]:
    """Smart Turn's MLX port, fetched into the hub's cache now unless it is there already: what loads it, with every weight,
    from the directory fetched, on the MLX thread, which a download never holds up. [LAW:types-are-the-program] a load
    given a directory reads it alone, so the load never asks the hub."""
    # mlx-audio ships no types.
    from mlx_audio.utils import get_model_name_parts
    from mlx_audio.vad import load

    port = _unported(TURN.mlx_path)
    # [LAW:no-silent-failure] strict: a weight the port's loader no longer maps fails the load, where it would be left at
    # random and every verdict after it noise. [LAW:one-source-of-truth] the port's class is told by its repository's
    # name, as a load by that name tells it.
    return lambda on: _unported(
        lambda: cast(Any, load(port, strict=True, model_name_parts=get_model_name_parts(SMART_TURN)))
    )


def _unported[T](got: Callable[[], T]) -> T:
    """What `got` got of the port. [LAW:single-enforcer] every way the port is not got is one error, naming the port, which
    a switch is refused with: the hub's errors, its client's, a strict load's, and MLX's on a damaged file are each a
    different class, and mlx-audio, untyped, says which of them it raises nowhere."""
    try:
        return got()
    except Exception as error:
        raise Unported(f"Smart Turn, {SMART_TURN} at {SMART_TURN_REVISION}: {error}") from error


class TrimmingSmartTurn(BaseSmartTurn, ABC):
    """Pipecat's Smart Turn analyzer, judging a pause through at most MAX_JUDGED_SILENCE_SECS of the silence after the
    speech: the 8 s of the turn that end there, however long the desk waited before asking, and however it is asked. Every
    Smart Turn hands judges with is one."""

    # How long warming the model up took as it loaded: none was run unless the model says how long it took.
    warmup_secs: float | None = None

    @override
    def append_audio(self, buffer: bytes, is_speech: bool) -> EndOfTurnState:
        state = super().append_audio(buffer, is_speech)
        # [LAW:locality-or-seam] exception: Pipecat exposes the model window but only applies it during a verdict.
        # Keep that window plus the silence `_cut` may discard. Drop whole entries before the cutoff so waiting for a
        # wake word amid continuous speech cannot retain the room's audio for the rest of the run.
        audio = self._audio_buffer
        remaining = math.ceil((self.params.max_duration_secs + self.params.stop_secs) * self.sample_rate)
        for index in range(len(audio) - 1, -1, -1):
            remaining -= len(audio[index][1])
            if remaining <= 0:
                del audio[:index]
                break
        return state

    async def judge(self) -> Verdict:
        """Smart Turn's verdict on the pause, with the silence that had run since the speech and how much of it was judged."""
        segment, trailing, judged = self._cut()
        state, metrics = await self._asked(segment)
        return Verdict(
            complete=state == EndOfTurnState.COMPLETE,
            metrics=None
            if metrics is None
            else TurnMetrics(probability=metrics.probability, inference_ms=metrics.e2e_processing_time_ms),
            trailing_silence_secs=trailing / self.sample_rate,
            judged_silence_secs=judged / self.sample_rate,
        )

    @override
    async def analyze_end_of_turn(self) -> tuple[EndOfTurnState, TurnMetricsData | None]:
        # [LAW:single-enforcer] asked as Pipecat asks, Smart Turn judges what `judge` has it judge: the type has one verdict.
        segment, _, _ = self._cut()
        return await self._asked(segment)

    def _cut(self) -> tuple[list[tuple[float, npt.NDArray[np.int16]]], int, int]:
        """The buffer cut to the silence Smart Turn judges, with the samples of silence that had run since the speech, and
        the samples of it judged."""
        # [LAW:locality-or-seam] exception: Pipecat counts the silence and keeps the audio only inside the analyzer, and its
        # `analyze_end_of_turn` hands its segment step the whole buffer, so the buffer is cut here and the step asked of it.
        # [LAW:one-source-of-truth] one read of Pipecat's count of the silence both cuts the segment and says what was
        # judged. The count is the audio fed as not speech since the last fed as speech.
        # [LAW:dataflow-not-control-flow] always cut: a silence no longer than the most judged loses nothing.
        trailing = round(self._silence_ms * self.sample_rate / 1000)
        judged = min(trailing, round(MAX_JUDGED_SILENCE_SECS * self.sample_rate))
        return _without_last(self._audio_buffer, trailing - judged), trailing, judged

    async def _asked(
        self, segment: list[tuple[float, npt.NDArray[np.int16]]]
    ) -> tuple[EndOfTurnState, TurnMetricsData | None]:
        """Pipecat's segment step on `segment`, on the analyzer's executor, letting go of a turn its verdict ends, as
        Pipecat's own `analyze_end_of_turn` does."""
        state, metrics = await asyncio.get_running_loop().run_in_executor(
            self._model_executor, self._process_speech_segment, segment
        )
        if state == EndOfTurnState.COMPLETE:
            self.clear()
        return state, metrics


def _without_last(
    buffer: list[tuple[float, npt.NDArray[np.int16]]], samples: int
) -> list[tuple[float, npt.NDArray[np.int16]]]:
    """Pipecat's buffer, each entry the time it was heard and its samples, with its last `samples` samples cut off. Each entry
    keeps its time, so where Pipecat finds the speech's start is unchanged."""
    left = sum(len(chunk) for _, chunk in buffer) - samples
    # [LAW:no-silent-failure] Pipecat keeps every sample of the silence it counts; a cut past what it keeps would judge an
    # empty segment, read as one with no audio in it, and every turn would wait out the fallback with nothing said.
    if left < 0:
        raise ValueError(f"cutting the last {samples} samples of a buffer that holds {left + samples}")
    kept = list[tuple[float, npt.NDArray[np.int16]]]()
    for at, chunk in buffer:
        kept.append((at, chunk[: max(0, left)]))
        left -= len(chunk)
    return kept


class SmartTurn(TrimmingSmartTurn):
    """Smart Turn v3.2 on MLX: Pipecat's analyzer keeps the speech, times the silence, and cuts the segment, and the port
    judges it. The port is converted from the full-precision build, which Pipecat's benchmark puts ahead of the quantized
    one its own local analyzer runs on the CPU, and judges a segment in a fifth of the time."""

    def __init__(self, on: OnMLX, port: Callable[[OnMLX], Any], clock: Clock, sample_rate: int) -> None:
        super().__init__(sample_rate=sample_rate)
        self.set_sample_rate(sample_rate)
        self._model = port(on)
        # [LAW:no-ambient-temporal-coupling] a warm-up: the port builds its Metal kernels, and MLX its stream for the
        # thread, on the first verdict there, so one is given on silence as it loads, on the MLX thread every verdict runs
        # on, and a person's first turn is judged at every turn's latency. The port pads or trims every segment to the same
        # frames, so silence builds exactly the kernels every verdict runs.
        started = clock.now()
        self._verdict(on, np.zeros(sample_rate, dtype=np.float32))
        self.warmup_secs = clock.now() - started

    @property
    @override
    def _model_executor(self) -> concurrent.futures.Executor:
        # [LAW:locality-or-seam] exception: Pipecat judges each segment on the executor this property gives, a thread of
        # the analyzer's own as it builds it, and types it as that ThreadPoolExecutor though it only submits to it. It is
        # the MLX thread here, where the port runs, so no thread of Pipecat's waits on MLX, and the time Pipecat puts on a
        # verdict is the model's alone.
        return mlxthread.EXECUTOR

    def _predict_endpoint(self, audio_array: np.ndarray) -> dict[str, Any]:
        # Pipecat asks on its executor, the MLX thread: the token is made only there.
        return self._verdict(OnMLX(), audio_array)

    def _verdict(self, on: OnMLX, audio_array: np.ndarray) -> dict[str, Any]:
        verdict = self._model.predict_endpoint(audio_array, sample_rate=self.sample_rate)
        return {"prediction": verdict.prediction, "probability": verdict.probability}


def detector(sample_rate: int) -> SileroVADAnalyzer:
    """Silero's voice activity detector, on the CPU as Pipecat ships it, ending speech at STOP_SECS of silence."""
    vad = SileroVADAnalyzer(sample_rate=sample_rate, params=VADParams(stop_secs=STOP_SECS))
    vad.set_sample_rate(sample_rate)
    return vad


class DetectorFrames:
    """[LAW:one-source-of-truth] Hold Silero's incomplete frame here so it can be
    flushed at the deadline and cleared on a change of input or mode."""

    def __init__(self, samples: int) -> None:
        self._size = 2 * samples
        self._pending = b""

    @property
    def pending_samples(self) -> int:
        return len(self._pending) // 2

    def take(self, audio: bytes) -> bytes:
        buffered = self._pending + audio
        end = len(buffered) - len(buffered) % self._size
        self._pending = buffered[end:]
        return buffered[:end]

    def finish(self) -> bytes:
        """Only the detector sees the added silence. Smart Turn and the recording retain the original samples."""
        pending, self._pending = self._pending, b""
        return pending.ljust(self._size, b"\x00") if pending else b""


class Models:
    """Silero's voice activity detector and Smart Turn, on MLX at the desk and on a Mac hub, on the CPU on a CPU hub."""

    def __init__(self, vad: SileroVADAnalyzer, turn: TrimmingSmartTurn) -> None:
        self._vad = vad
        self._ordinary = vad.params
        self._frames = DetectorFrames(vad.num_frames_required())
        self._turn = turn
        # As Pipecat syncs it at each start: the speech Silero takes to be sure of is kept before the segment judged.
        self._turn.update_vad_start_secs(self._vad.params.start_secs)

    @property
    def vad_stop_secs(self) -> float:
        return self._vad.params.stop_secs

    @property
    def warmup_secs(self) -> float | None:
        return self._turn.warmup_secs

    @property
    def pending_samples(self) -> int:
        return self._frames.pending_samples

    async def detect(self, audio: bytes) -> VADState:
        return await self._vad.analyze_audio(self._frames.take(audio))

    async def finish_detection(self) -> VADState | None:
        last = self._frames.finish()
        return await self._vad.analyze_audio(last) if last else None

    def heard(self, audio: bytes, speech: bool) -> bool:
        """Give Smart Turn the audio as it is heard; True once the silence after speech has run past `stop_secs`."""
        return self._turn.append_audio(audio, speech) == EndOfTurnState.COMPLETE

    async def judge(self) -> Verdict:
        return await self._turn.judge()

    def clear(self) -> None:
        if self._vad.params != self._ordinary:
            self.reset()
        else:
            self._turn.clear()

    def reset(self, *, after_wake: bool = False) -> None:
        """Hear on as if nothing came before: Silero is quiet until sure of speech again, and Smart Turn holds none."""
        # Setting the detector's parameters puts it back to quiet, with no speech counted toward starting or stopping.
        self._frames = DetectorFrames(self._vad.num_frames_required())
        params = self._ordinary.model_copy(update={"start_secs": WAKE_START_SECS}) if after_wake else self._ordinary
        self._vad.set_params(params)
        self._turn.clear()

    async def close(self) -> None:
        """Let go of what each analyzer holds, as Pipecat ends one."""
        await self._vad.cleanup()
        await self._turn.cleanup()


@asynccontextmanager
async def cpu_models(clock: Clock, sample_rate: int, emit: Callable[[WideEvent], None]) -> AsyncGenerator[Models]:
    """Use Pipecat's bundled ONNX Smart Turn and Silero on a CPU hub."""
    from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3

    class CpuSmartTurn(TrimmingSmartTurn, LocalSmartTurnAnalyzerV3):
        """Pipecat's bundled ONNX Smart Turn on the CPU, judging what every Smart Turn here judges. It is made here, beside
        the import it derives from, so onnxruntime is loaded only on a CPU hub."""

    def build() -> Models:
        turn = CpuSmartTurn(sample_rate=sample_rate)
        turn.set_sample_rate(sample_rate)
        return Models(detector(sample_rate), turn)

    async with AsyncExitStack() as held:
        with loads.loading(clock, "phone.loaded", emit):
            annotate(smart_turn="smart-turn-v3.2-cpu.onnx", provider="cpu")
            loading = asyncio.create_task(off_loop(build, "loading the CPU phone turn detector"))
            held.push_async_callback(_let_go, loading)
            models = await asyncio.shield(loading)
            _annotate_judge(models)
        yield models


@asynccontextmanager
async def loaded(
    clock: Clock, sample_rate: int, emit: Callable[[WideEvent], None], name: Literal["desk.loaded", "phone.loaded"]
) -> AsyncGenerator[Models]:
    """Both models, loaded off the loop as their own unit of work, `name`, Smart Turn judging at a turn's latency from the
    first verdict, for as long as what hears with them does: the desk (`desk.loaded`) or the phone (`phone.loaded`)."""
    async with AsyncExitStack() as held:
        with loads.loading(clock, name, emit):
            # [LAW:nothing-unseen] the Smart Turn being loaded, before the load, so one that fails says which; and the
            # pause the detector ends speech at, as it was loaded with it, and how long Smart Turn's warm-up took.
            annotate(smart_turn=SMART_TURN, smart_turn_revision=SMART_TURN_REVISION)
            # Smart Turn fetched, and Silero loaded, off the MLX thread, so a download holds up only this load, and Smart
            # Turn then loaded and warmed up on it, as every model's load is; all inside the unit, so the load's time and
            # growth are all on it, the wait behind other models' MLX work included.
            port = await off_loop(fetched, f"fetching Smart Turn for {name}")
            vad = await off_loop(lambda: detector(sample_rate), f"loading Silero for {name}")

            def build(on: OnMLX) -> Models:
                turn = SmartTurn(on, port, clock, sample_rate)
                return Models(vad, turn)

            loading = mlxthread.settles(build)
            held.push_async_callback(_let_go, loading)
            models = await asyncio.shield(loading)
            _annotate_judge(models)
        yield models


def _annotate_judge(models: Models) -> None:
    """[LAW:one-source-of-truth] what every load says of the judge it built: how long the detector waits before Smart Turn
    is asked, the most of that silence Smart Turn judges, and how long its warm-up took."""
    annotate(
        vad_stop_secs=models.vad_stop_secs,
        smart_turn_max_judged_silence_secs=MAX_JUDGED_SILENCE_SECS,
        smart_turn_warmup_secs=models.warmup_secs,
    )


async def _let_go(loading: asyncio.Future[Models]) -> None:
    """A switch away while they load waits the load out, so what it built is let go of too."""
    await (await loading).close()


def _named(counted: str, value: str) -> str:
    """The name `value` is counted under, beside the others `counted` the same way."""
    return f"{counted}_{value.replace(' ', '_').replace('-', '_')}"


# [LAW:one-source-of-truth] each move the desk makes is counted on the desk's event, by the move's name and by the trigger
# that made it, and each change of listening mode by the mode it went to; each time hands stopped speaking, as a follow-up window opened
# or by why none did, so the two add up to `hands_stopped_speaking`; and each window closed, by what closed it.
_COUNTED: tuple[str, ...] = (
    *(name for literal in get_args(Move) for name in get_args(literal)),
    *(_named("by", trigger) for trigger in get_args(Trigger)),
    *(_named("to", mode) for mode in LISTENING_MODES),
    *(_named("no_window", why) for why in get_args(Unopened)),
    *(_named("closed", closer) for closer in get_args(Closer)),
    "held_open",
    "ended_on_silence",
    "heard",
    "wake_words",
    "hands_stopped_speaking",
    "windows",
)

# The wake word detector (`hands.voice.wake`): takes a buffer of the desk's microphone and whether wake word mode has
# just started, which resets it first, and returns the wake word the buffer ends with, if any.
WakeWordDetector = Callable[[bytes, bool], Awaitable[Woken | None]]


async def _heard_wake(clock: Clock, woken: WakeWordDetector, audio: bytes, begun: bool) -> Woken | None:
    async with model_deadline(clock, "Wake word scoring did not complete at the desk"):
        return await woken(audio, begun)


class Finishing(Protocol):
    def finish_detection(self) -> Awaitable[Detected]: ...


@dataclass(frozen=True)
class Overheard:
    """A buffer of the desk's microphone, with the life of the models it is heard with."""

    sample: RoomAudio
    life: Life
    woken: WakeWordDetector | None
    source: object

    def split(self, until: float) -> tuple["Overheard", "Overheard"] | None:
        """Keep samples from opposite sides of a deadline in separate detector inputs."""
        index = samples_before(self.sample.at, until, RATE)
        cut = index * 2
        if 0 < cut < len(self.sample.audio):
            return (
                replace(self, sample=RoomAudio(self.sample.audio[:cut], self.sample.at)),
                replace(self, sample=RoomAudio(self.sample.audio[cut:], self.sample.at + index / RATE)),
            )
        return None


@dataclass(frozen=True)
class Transition:
    """A committed desk step. The one model owner processes its consequences in order."""

    was: Desk
    now: Desk
    event: Event
    acts: tuple[Act, ...]


def _models(life: Life | None) -> Life:
    """The life of the models a voice turn is made of: what it is heard and judged with is heard with them, so none opens
    or is judged before they are loaded."""
    # [LAW:no-silent-failure] a turn that moved with no models loaded is a desk that was stepped wrongly, and says so.
    if life is None:
        raise RuntimeError("a voice turn moved or was judged before the models that hear it were loaded")
    return life


async def drive(
    clock: Clock,
    tapped: Callable[[Callable[[KeyEvent | InputChanged], None]], AbstractAsyncContextManager[None]],
    overheard: Callable[[], AbstractAsyncContextManager[AsyncIterator[RoomAudio]]],
    hearing: Callable[[], AbstractAsyncContextManager[tuple[TurnDetector, WakeWordDetector | WakeUnavailable]]],
    spoken: Callable[[], AbstractAsyncContextManager[AsyncIterator[HandsVoice]]],
    modes: Driving,
    served: Callable[[Served], Awaitable[None]],
    emit: Callable[[WideEvent], None],
    *,
    commit: Callable[[Made], tuple[Move, ...]] = lambda made: (made.move,),
    ready_to_hear: Callable[[], None] = lambda: None,
    wake_refused: Callable[[WakeUnavailable], Awaitable[None]] | None = None,
) -> None:
    """Hand everything the desk does to `served`, in the order it does it, until cancelled, the desk made in the listening
    mode `modes` says the run starts in, and `modes` told the desk after every step. `spoken` says each time hands starts
    and stops speaking.

    Key and device edges step the desk immediately on the loop, even during a verdict. One task owns the models,
    including every reset. A verdict is stepped as it is given, before any
    audio heard while the model thought, so it ends the turn it judged and no other. Push-to-talk is read from the start;
    the room is heard once `hearing` has loaded the shared turn models. A listening mode chosen before then is
    listened in, with its cue, once its models are ready.
    """
    events = TurnEvents[Event | Overheard | Choice | Transition]("desk")
    pending: Incoming[Event | Overheard | Choice | Transition] = events
    source = object()
    # The desk may have fallen quiet before the sender confirmed the end of the response. Retain
    # the same pre-roll for the detector that the gate retains for the transcriber.
    quiet: deque[Overheard] = deque()
    ready: deque[Overheard] = deque()
    delayed_input = False

    def advance(event: Event) -> Transition:
        nonlocal desk, source, delayed_input
        was = desk
        desk, acts = step(was, event)
        modes.stepped(desk)
        # A detector started under a hold cannot open another turn once that key comes up. A tap
        # over a voice turn leaves its owner alone, so speech can continue uninterrupted there.
        held = ByHand | HeldAnswer
        changed = changes_source(was.phase, desk.phase) and not isinstance(event, ModelsLoaded)
        if changed or isinstance(event, InputChanged) or isinstance(was.phase, held) != isinstance(desk.phase, held):
            source = object()
            quiet.clear()
            ready.clear()
            delayed_input = False
        if isinstance(was.phase, Resting) and was.phase.quiet and was.phase != desk.phase:
            if desk.window is not None:
                ready.extend(quiet)
            quiet.clear()
        # [LAW:no-ambient-temporal-coupling] a phone press may vacate the desk at the next await. The gate
        # has to see a real release or an interruption now, even if the model is still judging the last pause.
        effects: list[Act] = []
        for act in acts:
            if isinstance(act, Made):
                if act.move in ("arm", "start"):
                    # [LAW:one-source-of-truth] An arm deferred under a voice turn still belongs to
                    # the original press. Speech can start before the follow-up window opens.
                    press = desk.phase.push_to_talk
                    at = life.speech_at if life is not None and act.by != "push-to-talk" else None
                    if isinstance(press, Arming | Talking):
                        at = press.since if at is None else min(at, press.since)
                    act = replace(act, captured_at=at)
                elif isinstance(event, Pressed | Released) and act.move == "stop":
                    act = replace(act, captured_at=event.at)
                elif isinstance(event, TimedOut) and act.move == "timeout":
                    act = replace(act, captured_at=event.pressed_at + MAX_SPEECH_SECONDS)
                effects.extend(Made(move, act.by) for move in commit(act))
            else:
                effects.append(act)
        return Transition(was, desk, event, tuple(effects))

    def physical(event: KeyEvent | InputChanged) -> None:
        transition = advance(event)
        if transition.acts or transition.was != transition.now:
            events.put_nowait(transition)

    # What has been told and is yet to be stepped, in the order it is stepped.
    heard: deque[Event] = deque()

    async def overhearing() -> None:
        # [LAW:no-ambient-temporal-coupling] each buffer carries the life of the models it is heard with, so none is heard
        # before they are loaded, and push-to-talk never waits on them.
        async with hearing() as (turn_detector, wake), overheard() as room:
            # Ahead of the first buffer, so the listening mode chosen while the models loaded is heard from it on.
            unavailable = wake if isinstance(wake, WakeUnavailable) else None
            woken = None if isinstance(wake, WakeUnavailable) else wake
            events.put_nowait(ModelsLoaded(unavailable))
            life = Life(clock, turn_detector, events.put_nowait, heard.appendleft, emit, "desk")
            async for sample in room:
                events.put_nowait(Overheard(sample, life, woken, source))

    async def choosing() -> None:
        while True:
            events.put_nowait(await modes.taken())

    async def telling(edges: AsyncIterator[HandsVoice]) -> None:
        async for edge in edges:
            events.put_nowait(edge)

    # [LAW:dataflow-not-control-flow] the listening mode the run starts in is the start's choice, held as any choice is while the
    # models load, and then the gate is told the desk listens, its cue plays, and its change is said, as for a tap; off, a
    # cold start's, is no change.
    desk = Desk.starting(modes.last_chosen)
    # The life of the models the last buffer was heard with: None until they are loaded, while Smart Turn has heard nothing.
    life: Life | None = None
    # How the models are reset before the next buffer, where the desk has moved since the last in a way that resets them.
    pending_reset: ModelReset | None = None
    restart_word = False
    # [LAW:no-ambient-temporal-coupling] hands' speech is subscribed to as the drive starts, before anything it says can be missed.
    async with tapped(physical), spoken() as edges, asyncio.TaskGroup() as group, events.receiving():
        group.create_task(overhearing(), name="the desk's microphone, overheard")
        group.create_task(choosing(), name="the listening modes the tools chose")
        group.create_task(telling(edges), name="hands' speech starting and stopping")
        mode = desk.mode
        while True:
            # [LAW:nothing-unseen] one event for each stint in a listening mode, counting every move, trigger, and change
            # of mode in it, emitted as the mode changes.
            with unit("desk", emit, wide.begun(clock), _COUNTED):
                annotate(listening_mode=mode)
                while True:
                    events.check()
                    if heard:
                        change = advance(heard.popleft())
                    else:
                        if ready:
                            incoming: Event | Overheard | Choice | Transition = ready.popleft()
                        else:
                            incoming = await pending.get()
                        match incoming:
                            # [LAW:types-are-the-program] the stream is open whatever the desk hears: what it is deaf
                            # to, off between turns, its phase says.
                            case Transition() as change:
                                pass
                            case Overheard(source=origin) if origin is not source or desk.listening is None:
                                continue
                            case Overheard(sample=sample, life=life, source=origin) as buffer if (
                                desk.window is not None and sample.at >= desk.window.until
                            ):
                                # A 20 ms callback can leave samples in the detector's 32 ms frame.
                                # Resolve only those samples before considering the next callback.
                                ready.appendleft(buffer)
                                end = FollowUpWindowOver(desk.window.until)
                                if pending_reset is None:
                                    detector_at_end: Finishing = life
                                    last = await detector_at_end.finish_detection()
                                    if origin is source:
                                        heard.extend(last.changes)
                                if origin is source:
                                    heard.append(end)
                                continue
                            case FollowUpWindowOver() if delayed_input:
                                # The device is still delivering the last samples from inside the window.
                                # The first buffer beyond the deadline closes it before detection.
                                continue
                            case Overheard(sample=sample, life=life, woken=woken, source=origin) as buffer:
                                if desk.window is not None and (parts := buffer.split(desk.window.until)):
                                    first, after = parts
                                    sample = first.sample
                                    ready.appendleft(after)
                                # Only the audio already processed when the deadline arrives can say
                                # whether the microphone clock has caught up.
                                delayed_input = sample.at < clock.now()
                                audio = sample.audio
                                count(heard=1)
                                match pending_reset:
                                    case "full":
                                        life.reset()
                                    case "speech_state":
                                        life.reset_speech_state()
                                    case None:
                                        pass
                                begun = restart_word or pending_reset == "full"
                                restart_word, pending_reset = False, None
                                if isinstance(desk.phase, Resting) and desk.phase.quiet:
                                    # The sender can pause between sentences. Keep listening for an explicit
                                    # wake immediately. Replay only to the turn detector if the reply ended.
                                    quiet.append(replace(buffer, woken=None))
                                    while quiet[0].sample.at < sample.at - PRE_ROLL_SECONDS:
                                        _ = quiet.popleft()
                                    if desk.mode == "wake word" and woken is not None:
                                        wake = await _heard_wake(clock, woken, audio, begun)
                                        if origin is source and wake is not None:
                                            heard.append(wake)
                                    continue
                                # Smart Turn hears speech only with no push-to-talk down, so the room it hears otherwise is
                                # trimmed as silence is.
                                detected = await life.hear(
                                    audio, not isinstance(desk.phase, ByHand | HeldAnswer), turn_of(desk.phase), captured_at=sample.at
                                )
                                # The wake word's model is run only where it can open a turn.
                                wake = None
                                if origin is source and desk.mode == "wake word" and woken is not None:
                                    wake = await _heard_wake(clock, woken, audio, begun)
                                if origin is source:
                                    heard.extend(detected.told(() if wake is None else (wake,)))
                                continue
                            case Choice(mode=chose, by=asker) as choice:
                                change = advance(Chosen(chose, asker))
                                modes.answer(choice, ModeChoice(
                                    change.was.mode, change.now.mode, isinstance(change.now.models, Loading),
                                    change.now.unavailable_for(chose),
                                ))
                            case event:
                                change = advance(event)
                    was, each, acts = change.was, change.event, change.acts
                    if isinstance(each, ModelsLoaded):
                        ready_to_hear()
                    was_turn, turn = turn_of(was.phase), turn_of(change.now.phase)
                    if was_turn != turn:
                        _models(life).moved(was_turn, turn)
                        if (
                            voiceturn.closed(was_turn, turn) is not None
                            and isinstance(each, TurnEnded)
                            and each.by == "silence"
                        ):
                            count(ended_on_silence=1)
                    # A full reset resets the speech state too, and more.
                    if isinstance(each, InputChanged) or (isinstance(each, TapInterrupted) and acts):
                        pending_reset = "full"
                    elif pending_reset != "full":
                        pending_reset = model_reset(was.phase, change.now.phase) or pending_reset
                    if was.mode != change.now.mode:
                        # A follow-up can outlive a mode change. Wake-word features cannot.
                        restart_word = True
                    if isinstance(each, HandsStoppedSpeaking):
                        count(hands_stopped_speaking=1)
                    for act in acts:
                        match act:
                            case Judging(turn=judged):
                                # Only speech the detector heard is judged, and it is heard with the models.
                                if not await _models(life).judge(judged):
                                    count(held_open=1)
                            case FollowUpWindowClosed(by=closer):
                                count(**{_named("closed", closer): 1})
                            case NoFollowUpWindow(why=why, asked=asked):
                                count(**{_named("no_window", why): 1})
                                # [LAW:nothing-unseen] each time hands stops speaking is its own event: what its words
                                # asked, and the window opened for them or why none was.
                                with unit("desk.hands_stopped", emit, wide.begun(clock)):
                                    annotate(asked=asked, window=why)
                            case Made(move=move, by=by):
                                count(**{move: 1, _named("by", by): 1})
                                await served(act)
                            case FollowUpWindowOpened(end=end, asked=asked):
                                count(windows=1)
                                with unit("desk.hands_stopped", emit, wide.begun(clock)):
                                    annotate(asked=asked, window="opened", until=end.until)
                                # [LAW:no-ambient-temporal-coupling] the end the desk asked for, told as it is due: it
                                # names the window it is for, so it closes no window opened after it.
                                clock.call_at(end.until, partial(events.put_nowait, end))
                                await served(act)
                            case ModeChanged(was=was_mode, now=now, by=chooser):
                                count(**{_named("to", now): 1})
                                # [LAW:nothing-unseen] each change of listening mode is its own event: from, to, and by.
                                with unit("desk.mode_changed", emit, wide.begun(clock)):
                                    annotate(was=was_mode, now=now, by=chooser)
                                await served(act)
                            case WakeRefused(unavailable=unavailable):
                                if wake_refused is not None:
                                    await wake_refused(unavailable)
                    if change.now.mode != mode:
                        mode = change.now.mode
                        break
