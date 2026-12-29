"""The user's turns through Pipecat's real turn machinery: gated microphone frames in, what the model is sent out.

No keyboard and no microphone, so nothing anyone does at this computer can change a result. Each clip is a run of frames
tagged with the gate they were captured under, as the gated microphone makes them, and each transcription waits until the
test hands Whisper its text, so a clip that lands while another is still being transcribed is set up on purpose rather
than hoped for. Whisper, the user aggregator, and the stop strategy are the ones `build_voice` wires.
"""

import asyncio
import heapq
import itertools
import math
import queue
import struct
import threading
import weakref
from collections.abc import AsyncGenerator, Awaitable, Callable, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import Literal, Protocol, cast, override

import pytest
from conftest import captured_under, consuming, events, model_facts, running, unprompted
from doorbell import Doorbell
from fakedtln import PASS_THROUGH, pass_through
from loguru import logger
from pipecat.frames.frames import (
    Frame,
    InputAudioRawFrame,
    InterruptionFrame,
    LLMFullResponseStartFrame,
    TextFrame,
    TTSSpeakFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.filters.identity_filter import IdentityFilter
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.processors.frameworks.rtvi import RTVIProcessor
from pipecat.turns import user_turn_controller
from pipecat.workers.runner import WorkerRunner
from speech import spoken as recording
from test_deskdriver import Rig as Desktop
from test_deskdriver import stopped as stop_desk
from test_narrator import heard
from test_playback import ended, spoken

from hands.brain import pinned
from hands.clock import SYSTEM, Clock
from hands.core.attention import Attention
from hands.core.effects import Asking, Narrate, SessionGone
from hands.core.pending import Finished, News
from hands.core.playback import Own, hands_says
from hands.core.session import (
    Held,
    Membership,
    Permission,
    PinnedClaude,
    RequestId,
    Runnable,
    Running,
    Session,
    SessionId,
)
from hands.core.status import Busy, Stamp
from hands.daemon.run import Startup, stop_for_failure, until_told
from hands.daemon.starting import Failed, QuitKey, Stop
from hands.sessions.audit import (
    BargeIn,
    ClipHeard,
    Entry,
    Levels,
    Logged,
    Record,
    Replied,
    Transcribed,
    TurnStart,
    UserTurn,
    logged_to,
)
from hands.sessions.wide import Fact, WideEvent, begun
from hands.threads import tell
from hands.virtualclock import VirtualClock
from hands.voice import desk, pushtotalk, streaming, voicechoice, voices, voiceturn
from hands.voice import pipeline as built
from hands.voice import player as played
from hands.voice.backends import Account, ClaudeCodeBackend
from hands.voice.clipowner import TRANSCRIBING_SECONDS, ClipOwner
from hands.voice.clips import Clip, Playhead, Reference, Sound, Synthesis
from hands.voice.conversation import AssistantTurns, UserTurns, UserWords, cue_receipt, record_turns
from hands.voice.desk import Act
from hands.voice.dtln import Model, Stages
from hands.voice.floor import Announcements, AnnouncementsReady, Floor
from hands.voice.floorcontrol import Arming, FloorControl, Gate, GatedAudio, GateState, GateWritten, Move, Open, Resting
from hands.voice.handsvoice import DeskQuiet, HandsStoppedSpeaking
from hands.voice.latency import LatencyObserver
from hands.voice.milestone import ClipMilestone, ClipOpened, ClipReleased, Told
from hands.voice.mlxthread import OnMLX
from hands.voice.player import Player
from hands.voice.pushtotalk import Idle, KeyEvent, Pressed, Released
from hands.voice.speech import Aloud, Narrated, Unprompted
from hands.voice.trigger import Trigger, place_of
from hands.voice.turnstop import TurnOpened, TurnResolved, Typed
from hands.voice.whisper import Whisper

CLOSING = "that is all"
# What hands asked, which the follow-up window answers.
ASKED = ("Should I push?",)


class Recorded(FrameProcessor):
    """What leaves the user aggregator for the model, the turns it ended, and the clips Whisper opened."""

    def __init__(self) -> None:
        super().__init__()  # (untyped in Pipecat)
        self.changed: Doorbell = Doorbell()
        self.first_audio: asyncio.Event = asyncio.Event()
        self.sent: list[str] = []
        self.started = 0
        self.stopped = 0
        self.clips: list[int] = []
        self.asked_from: list[Clip | None] = []
        self.first_words: list[Clip | None] = []
        self.resolved: list[int] = []
        # How many interruptions the user's turns broadcast to what stands behind them.
        self.interrupted = 0
        # How many clips have ended, sent or thrown away.
        self.released = 0
        # The user's turn and what hands said around it, in the order the model's stage would take them.
        self.order: list[str] = []
        # What hands handed the brain to say in its own words, in order.
        self.told: list[str] = []

    @override
    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        self.record(frame)
        await self.push_frame(frame, direction)

    def record(self, frame: Frame) -> None:
        match frame:
            case AnnouncementsReady():
                ready = Announcements(frame, 0)
                while announcement := ready.take(Attention()):
                    self.record(announcement[0])
                return
            case GatedAudio():
                self.first_audio.set()
                return
            case UserWords(words=words):
                self.asked_from.append(frame.clip)
                self.first_words.append(frame.first_clip)
                self.sent.append(words)
                self.order.append(f"sent: {words}")
            case UserStartedSpeakingFrame():
                self.started += 1
                self.order.append("started")
            case UserStoppedSpeakingFrame():
                self.stopped += 1
                self.order.append("stopped")
            case TTSSpeakFrame(text=text) | Aloud(spoken=TTSSpeakFrame(text=text)):
                self.order.append(f"said: {text}")
            case Narrated(text=text):
                self.told.append(text)
                self.order.append(f"told: {text}")
            case TextFrame(text=text):
                self.order.append(text)
            case TurnResolved(clip=clip):
                self.resolved.append(clip.number)
            case TurnOpened(clip=clip):
                self.clips.append(clip.number)
            case VADUserStoppedSpeakingFrame():
                self.released += 1
            case InterruptionFrame():
                self.interrupted += 1
            case _:
                return
        self.changed.ring()


class NoSpeech(IdentityFilter):
    """Stands in for pocket-tts, which loads its weights when it is made."""

    Settings = built.SaidInTTS.Settings

    def __init__(self, _clock: object, **_: object) -> None:
        super().__init__()  # (untyped in Pipecat)


@dataclass
class Streamed:
    """The streaming recognizer's session as the rig scripts it: each time it is fed, the next text the test said it
    decodes, speaker 0's unless it names its speaker, or the failure it raises, oldest first, and none once there is none;
    it decodes nothing while `flowing` is clear, so a test can hold the words back until the clip they were said in has
    ended. As the diarizer commits whole frames, a text is decoded only by a feed that completes one, and whoever says it
    is heard in every frame completed since the last text was said."""

    said: "queue.SimpleQueue[str | streaming.Said | Exception]" = field(
        default_factory=queue.SimpleQueue[str | streaming.Said | Exception]
    )
    flowing: threading.Event = field(default_factory=threading.Event)
    fed: int = 0
    marked: int = 0

    def __post_init__(self) -> None:
        self.flowing.set()

    def decoded(self, on: OnMLX, samples: streaming.Samples) -> streaming.Decoded:
        assert self.flowing.wait(timeout=60), "the test never let the words through"
        self.fed += len(samples)
        if self.fed // streaming.FRAME == self.marked:
            return streaming.Decoded((), ())
        try:
            text = self.said.get_nowait()
        except queue.Empty:
            return streaming.Decoded((), ())
        match text:
            case Exception() as failure:
                raise failure
            case str():
                return self._heard(streaming.Said(0, text))
            case streaming.Said():
                return self._heard(text)

    def _heard(self, said: streaming.Said) -> streaming.Decoded:
        frames, self.marked = range(self.marked, self.fed // streaming.FRAME), self.fed // streaming.FRAME
        return streaming.Decoded((said,), tuple(streaming.Active(said.speaker, frame) for frame in frames))

    def closed(self, on: OnMLX) -> streaming.Closed:
        """No stream to close: every word is decoded as it is said."""
        return streaming.Closed(frozenset(), ())


# A gate state, or "dropped": the turn open thrown away, and the gate at rest.
Captured = GateState | Literal["dropped"]


def _under(gate: Gate, state: Captured, by: Trigger) -> Gate:
    """The gate once a frame is captured with it at `state` for `by`'s microphone: the state the pipeline reads is the
    gate's position and what listens, so the test sets those."""
    place = place_of(by)
    match state:
        case "down":
            return replace(gate, position=Open(by), place=place)
        case "arming":
            return replace(gate, position=Arming(by, gate.opened), place=place)
        case "listening":
            return replace(gate, position=Resting(by), place=place, listening=gate.listening | {place})
        case "up" | "dropped":
            return replace(gate, position=Resting(by), place=place, listening=gate.listening - {place})


@dataclass
class Rig:
    worker: PipelineWorker
    stt: ClipOwner
    out: Recorded
    recorded: list[Entry]
    clock: VirtualClock
    # Each live session, as the floor reads it when it lets go.
    live: dict[SessionId, Session]
    # What each transcription, oldest first, will find; it waits for the test to say.
    texts: asyncio.Queue[str] = field(default_factory=asyncio.Queue[str])
    # The audio each transcription was given.
    heard: list[bytes] = field(default_factory=list[bytes])
    # Each turn hands said it received, as its words went to the brain.
    received: list[None] = field(default_factory=list[None])
    # Each milestone the latency observer told of the turns, as the phone's page would be told.
    told: list[Told] = field(default_factory=list[Told])
    # Both sides of the conversation, as build_voice wires them.
    conversation: tuple[UserTurns, AssistantTurns] = field(kw_only=True)
    # Each time Whisper read the vocabulary, which is none.
    prompted: list[None] = field(kw_only=True)
    # What the streaming recognizer hears in each clip while it is open.
    streamed: Streamed = field(kw_only=True)

    # The gate as last written, which the last frame was captured under.
    gate: Gate = field(default_factory=Gate)

    async def clip(
        self,
        states: Sequence[Captured],
        sound: bytes = b"\x00\x00" * 320,
        by: Trigger = "push-to-talk",
        capture: bytes | None = None,
        voices: tuple[str, ...] | None = None,
    ) -> None:
        """The gate written at each state, and a frame captured under it by `by`'s microphone, counted as the gate counts
        them: the gate leaving down for a rest, or for a press (one that finds the gate down, its release gone by unseen),
        sends the turn, and for "dropped" throws it away; a clip it opens is opened by `by`. `capture` is the sound before
        the echo canceller, where the canceller changed it; `voices` hands' TTS played over every frame, nothing known of it
        for None."""
        syntheses = (
            ()
            if voices is None
            else tuple(
                Playhead(Synthesis(voice, "Hands here.", begun(self.clock), line=Own("Hands here.")), 0.0)
                for voice in voices
            )
        )
        reference = (
            None
            if voices is None
            else tuple(Reference(bytes(320), 16000, 1, syntheses, True) for _ in range(len(sound) // 320))
        )
        received: list[Frame] = []
        for state in states:
            match self.gate.state, state:
                case "down", "up" | "listening" | "arming":
                    self.gate = replace(self.gate, ended=(*self.gate.ended, "sent"))
                case "down", "dropped":
                    self.gate = replace(self.gate, ended=(*self.gate.ended, "dropped"))
                case _:
                    pass
            self.gate = _under(self.gate, state, by)
            received += [
                GateWritten(gate=self.gate),
                self.gate.framed(sound, sound if capture is None else capture, reference, 16000, 1),
            ]
        await self.worker.queue_frames(received)

    async def play(self, timeline: "Timeline") -> None:
        """Feed the pipeline a timeline's input, after which the rig's gate is the timeline's: the turns it ended are on the
        gate's record."""
        self.gate = timeline.gate
        await self.worker.queue_frames(timeline.received)

    async def capture(self, gate: Gate, sound: bytes) -> None:
        """`gate` written, as it stands after whatever moves made it, and a frame captured under it."""
        self.gate = gate
        await self.worker.queue_frames([GateWritten(gate=gate), gate.framed(sound, sound, None, 16000, 1)])

    async def until(self, what: Callable[[], bool]) -> None:
        changed: Doorbell = self.out.changed
        await changed.until(what)

    async def everything_sent(self, clips: int) -> list[str]:
        """What the model was sent once the test's `clips` clips are all resolved, closed by one more spoken clip.

        Whether a clip joins the turn the one before it is still open in depends on whether its opening, a system
        frame, overtakes the last one's resolution, a data frame, so what is waited for is every clip resolved and
        every turn that took over ended, not a number of turns; a test with a turn that took nothing over, which says
        only that it stopped, waits for its line. The aggregator says a turn stopped, a system frame,
        ahead of what it sends the model, a data frame, which keeps its order among the data; so once the closing
        clip's words are in, so is everything sent before them.
        """
        out = self.out
        await self.until(lambda: len(out.clips) == len(out.resolved) == clips and out.started <= out.stopped)
        await self.clip(["down", "up"])
        await self.texts.put(CLOSING)
        await self.until(lambda: CLOSING in self.out.sent)
        return self.out.sent[:-1]


@pytest.fixture
async def rig(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> AsyncGenerator[Rig, None]:
    async with rigged(monkeypatch, tmp_path, FrameProcessor(), []) as made:
        yield made


def voice_config(tmp_path: Path, voice: voicechoice.Voice) -> built.VoiceConfig:
    return built.VoiceConfig(
        llm=ClaudeCodeBackend(
            model="claude-sonnet-5-5",
            config_dir=tmp_path,
            account=Account("claude.ai", None),
            brain=Runnable(PinnedClaude(pinned.PIN.claude(tmp_path), pinned.PIN.version), None),
        ),
        voice=voice,
    )


def voiced(
    clock: Clock,
    tmp_path: Path,
    voice: voicechoice.Voice,
    llm: FrameProcessor,
    prompt: Callable[[], Awaitable[str | None]],
    record: Record,
    echo_model: Callable[[], Model],
) -> built.Voice:
    """The voice as build_voice wires it, speaking in `voice`, with what it records said to `record` and its echo
    canceller on the model `echo_model` loads."""
    return built.build_voice(
        clock,
        voice_config(tmp_path, voice),
        llm=llm,
        floor_control=FloorControl(clock, record),
        player=Player(record),
        floor=Floor(lambda id: id, dict, clock),
        prompt=prompt,
        clips=tmp_path / "clips",
        record=record,
        echo_model=echo_model,
        observer_failed=lambda error: pytest.fail(str(error)),
    )


@asynccontextmanager
async def rigged(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    llm: FrameProcessor,
    behind: list[FrameProcessor],
    watching: Sequence[BaseObserver] = (),
    *,
    clock: VirtualClock | None = None,
) -> AsyncGenerator[Rig]:
    """The rig, with `behind` run behind what records the user's turns, and `watching` beside the latency observer."""
    monkeypatch.setattr(voices, "SaidInTTS", NoSpeech)
    recorded: list[Entry] = []
    prompted: list[None] = []
    streamed = Streamed()
    out = Recorded()
    loop = asyncio.get_running_loop()

    def record(entry: Entry) -> None:
        recorded.append(entry)
        # Streaming reports its model load from its own thread.
        _ = tell(loop, out.changed.ring)

    def fetched(_gating: int) -> Callable[[OnMLX], Streamed]:
        return lambda _on: streamed

    monkeypatch.setattr(streaming, "fetched", fetched)

    async def vocabulary() -> None:
        prompted.append(None)

    clock = VirtualClock() if clock is None else clock
    prompt: Callable[[], Awaitable[str | None]] = vocabulary
    voice = voiced(clock, tmp_path, voicechoice.DEFAULT, llm, prompt, record, lambda: PASS_THROUGH)
    live: dict[SessionId, Session] = {}
    texts: asyncio.Queue[str] = asyncio.Queue()
    heard: list[bytes] = []

    async def transcribe(_self: Whisper, clip: int, sound: Sound, _prompt: str | None) -> ClipHeard:
        # The samples the model would be given: what the microphone heard.
        heard.append(sound.cancelled)
        out.changed.ring()
        return ClipHeard(clip, await texts.get() or None, ())

    monkeypatch.setattr(Whisper, "_heard", transcribe)
    # The floor sits where build_voice puts it, between the clip owner and the user aggregator.
    received: list[None] = []
    cue_receipt(voice.user_turns, out.changed.after(lambda _destination: received.append(None)))
    told: list[Told] = []
    report = out.changed.after(told.append)
    # The assistant aggregator ends the pipeline, as build_voice puts it: a barge-in goes on once it has written what it cut off.
    stages = [
        voice.stt,
        Floor(lambda id: id, lambda: live, clock),
        voice.user_turns,
        out,
        *behind,
        voice.assistant_turns,
    ]
    async with running(
        stages, [LatencyObserver(clock, voice.stt, lambda item, _destination: report(item)), *watching]
    ) as run:
        yield Rig(
            run.worker,
            voice.stt,
            out,
            recorded,
            clock,
            live,
            texts,
            heard,
            received,
            told,
            conversation=(voice.user_turns, voice.assistant_turns),
            prompted=prompted,
            streamed=streamed,
        )


async def test_pocket_tts_loading_as_the_voice_is_built_is_a_load_of_its_own(rig: Rig) -> None:
    [load] = events(rig.recorded, "tts.loaded")
    assert (load.outcome, model_facts(load)) == ("ok", {"voice": voicechoice.DEFAULT})


async def test_the_live_voice_omits_the_rtvi_processor_that_tracks_every_frame(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(voices, "SaidInTTS", NoSpeech)
    vocabulary = asyncio.Future[str | None]()
    vocabulary.set_result(None)
    voice = voiced(
        SYSTEM, tmp_path, voicechoice.DEFAULT, FrameProcessor(), lambda: vocabulary, lambda _: None, lambda: PASS_THROUGH
    )

    assert not any(isinstance(processor, RTVIProcessor) for processor in voice.worker.pipeline.processors)


async def test_a_failed_voice_observer_is_recorded_and_the_pipeline_stops(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: asyncio.Queue[int] = asyncio.Queue()
    witnessed = asyncio.Future[None]()

    def audio() -> GatedAudio:
        pcm = bytes(640)
        return Gate().framed(pcm, pcm, None, 16000, 1)

    last = audio()

    class Broken(BaseObserver):
        @override
        async def on_push_frame(self, data: FramePushed) -> None:
            if isinstance(data.frame, GatedAudio):
                calls.put_nowait(data.frame.id)
                raise ValueError("the observer broke")

    class Witness(BaseObserver):
        @override
        async def on_push_frame(self, data: FramePushed) -> None:
            if data.frame is last and not witnessed.done():
                witnessed.set_result(None)

    class NoTranscriber:
        def transcribed(self, clip: Clip, sound: Sound) -> Awaitable[str | None]:
            pytest.fail(f"clip {clip.number} has {len(sound.cancelled)} bytes, but no clip opens in this test")

    class RunsVoice(Protocol):
        def add_workers(self, worker: PipelineWorker, /) -> Awaitable[None]: ...
        def run(self) -> Awaitable[None]: ...
        def cancel(self, reason: str, /) -> Awaitable[None]: ...

    def broken(*_args: object) -> Broken:
        return Broken()

    def witness(*_args: object) -> Witness:
        return Witness()

    monkeypatch.setattr(built, "LatencyObserver", broken)
    monkeypatch.setattr(built, "TranscriptObserver", witness)
    monkeypatch.setattr(voices, "SaidInTTS", NoSpeech)
    stop = Stop()
    clock = VirtualClock()
    recorded: list[Entry] = []
    voice = built.build_remote_voice(
        clock, voice_config(tmp_path, voicechoice.DEFAULT), IdentityFilter(), FloorControl(clock, recorded.append),
        Player(recorded.append), Floor(lambda id: id, dict, clock), NoTranscriber(), tmp_path / "clips", recorded.append,
        observer_failed=partial(stop_for_failure, stop, "the pipeline observers"),
    )
    startup = Startup(desk=False, packaged=False)
    startup.watch(voice.worker)
    runner = cast(RunsVoice, WorkerRunner(handle_sigint=False, handle_sigterm=False))
    await runner.add_workers(voice.worker)
    audit = logged_to(recorded.append, lambda item: item["name"] == "hands.daemon.run")
    pipeline = asyncio.create_task(until_told(runner.run(), stop, "the pipeline"))
    try:
        await startup.started.wait()
        microphone = voice.audio.input()
        await microphone.push_frame(audio())
        _ = await calls.get()
        assert stop.told
        # A frame queued while the daemon is preparing to stop must still be drained by the proxy.
        later = audio()
        pending = weakref.ref(later)
        await microphone.push_frame(later)
        await microphone.push_frame(last)
        del later
        await witnessed
    finally:
        if not stop.told:
            stop.tell(QuitKey())
        try:
            await runner.cancel("quit")
            await pipeline
        finally:
            logger.remove(audit)

    assert calls.empty()
    assert pending() is None
    assert stop.named == ("the pipeline observers",)
    ending = stop.end
    assert isinstance(ending, Failed)
    [error] = ending.errors
    assert isinstance(error.__cause__, ValueError)
    [logged] = [entry for entry in recorded if isinstance(entry, Logged)]
    assert "Broken failed while observing GatedAudio" in logged.message


async def test_the_echo_cancellers_model_is_loaded_as_a_load_of_its_own_that_says_which_files_it_fetched(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The 41 MB of a first run's fetch, and the first canceller's parts built from them, are timed by a load of their
    own, before the transport opens its streams on that canceller."""
    monkeypatch.setattr(voices, "SaidInTTS", NoSpeech)

    async def vocabulary() -> None: ...

    recorded: list[Entry] = []
    voiced(
        SYSTEM,
        tmp_path,
        voicechoice.DEFAULT,
        FrameProcessor(),
        vocabulary,
        recorded.append,
        lambda: Model({"dtln_aec_512_1.tflite": "fetched", "dtln_aec_512_2.tflite": "kept"}, pass_through),
    )
    [load] = events(recorded, "echo.loaded")
    assert (load.outcome, load.facts["fetched"], load.facts["replaced"]) == ("ok", "dtln_aec_512_1.tflite", "")


def _unfetched() -> Model:
    raise OSError("the network is unreachable")


def _unbuilt() -> Stages:
    raise ValueError("Could not open 'dtln_aec_512_1.tflite'.")


@pytest.mark.parametrize(
    ("echo_model", "error"),
    [
        (_unfetched, "OSError: the network is unreachable"),
        (lambda: Model({}, _unbuilt), "ValueError: Could not open 'dtln_aec_512_1.tflite'."),
    ],
    ids=["unfetched", "unbuilt"],
)
async def test_an_echo_model_that_cannot_be_fetched_or_whose_parts_cannot_be_built_fails_its_load(
    tmp_path: Path, echo_model: Callable[[], Model], error: str
) -> None:
    async def vocabulary() -> None: ...

    recorded: list[Entry] = []
    with pytest.raises((OSError, ValueError)):
        voiced(SYSTEM, tmp_path, voicechoice.DEFAULT, FrameProcessor(), vocabulary, recorded.append, echo_model)
    [load] = events(recorded, "echo.loaded")
    assert (load.outcome, load.error) == ("failed", error)


async def test_a_spoken_clip_is_sent(rig: Rig) -> None:
    await rig.clip(["down", "down", "up"])
    await rig.texts.put("what time is it")
    assert await rig.everything_sent(clips=1) == ["what time is it"]


def clips_heard(rig: Rig) -> list[ClipHeard]:
    return [entry for entry in rig.recorded if isinstance(entry, ClipHeard)]


def clips_told(rig: Rig) -> list[WideEvent]:
    """Each clip's `clip` event, as the owner resolved it."""
    return [entry for entry in rig.recorded if isinstance(entry, WideEvent) and entry.event == "clip"]


async def test_a_clips_event_says_how_loud_it_was_before_and_after_the_echo_canceller(rig: Rig) -> None:
    # Half of full scale captured, a tenth of that left by the canceller: -6.0 and -26.0 dBFS, 20 dB of echo taken out.
    loud, residual = struct.pack("<h", 16384) * 320, struct.pack("<h", 1638) * 320
    # What the gate was up over is no part of the clip, however loud: the levels are of the audio transcribed alone.
    await rig.clip(["up", "arming", "down", "down", "up"], sound=residual, capture=loud)
    await rig.texts.put("run")
    await rig.until(lambda: len(clips_told(rig)) == 1)
    [told] = clips_told(rig)
    assert (told.facts["clip"], told.facts["fate"], told.facts["levels"], told.facts["transcript"]) == (
        1,
        "sent",
        Levels(captured_dbfs=-6.0, cancelled_dbfs=-26.0),
        "words",
    )
    assert clips_heard(rig) == [ClipHeard(1, "run", ())]
    # The event is of the audio Whisper was given: the three frames from the press on.
    assert rig.heard[0] == residual * 3


async def test_a_clip_of_digital_silence_has_no_level_and_a_clip_at_the_phone_has_one_level(rig: Rig) -> None:
    await rig.clip(["down", "up"])
    await rig.texts.put("")
    await rig.until(lambda: len(clips_told(rig)) == 1)
    quiet = struct.pack("<h", 3277) * 320  # a tenth of full scale
    await rig.clip(["down", "up"], sound=quiet, by="phone push-to-talk")
    await rig.texts.put("hello")
    await rig.until(lambda: len(clips_told(rig)) == 2)
    assert [told.facts["levels"] for told in clips_told(rig)] == [Levels(None, None), Levels(-20.0, -20.0)]


async def test_a_turn_is_received_once_its_words_are_written_and_a_turn_with_none_is_not(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    async with rigged(monkeypatch, tmp_path, FrameProcessor(), []) as rig:
        await by_hand(rig, 1)
        assert rig.received == []
        await rig.texts.put("what time is it")
        await rig.until(lambda: rig.out.sent == ["what time is it"])
        await rig.until(lambda: len(rig.received) >= 1)
        assert len(rig.received) == 1
        # Heard nothing, then dropped: the gate ended both, and neither reached the model.
        await rig.clip(["down", "up"])
        await rig.texts.put("")
        await rig.clip(["down", "down", "dropped"])
        assert await rig.everything_sent(clips=3) == ["what time is it"]
    # Pipecat drains pending event handlers at cleanup. Only the first and closing clips have receipts.
    assert len(rig.received) == 2


@pytest.mark.parametrize("release_first", [False, True])
async def test_the_real_desk_gate_delivers_only_finished_speech_to_one_brain(rig: Rig, release_first: bool) -> None:
    driver = Desktop([True])
    floor = FloorControl(driver.clock, rig.recorded.append)
    first = "Hey Hands, what is the status of the build?"
    last = "create a ticket to read session history."
    question, request = recording(first), recording(last)
    partial = bytes([71, 17]) * 320

    def capture(audio: bytes) -> None:
        for offset in range(0, len(audio), 640):
            frame = audio[offset : offset + 640]
            _ = floor.captured("desk", frame, frame, None, 16000, 1)

    async def receive(frame: GateWritten | GatedAudio) -> None:
        await rig.worker.queue_frame(frame)

    forward: Callable[[GateWritten | GatedAudio], Awaitable[None]] = receive
    async with consuming(floor, forward):
        driving = driver.start(floor=floor)
        try:
            await driver.choose("conversation")
            key = driver.keys[0]
            key(Pressed(0))
            capture(partial)
            key(pushtotalk.TapInterrupted())
            key(Released())
            key(Pressed(1))
            key(pushtotalk.LongPressed(1))
            capture(question)
            if release_first:
                rig.texts.put_nowait(first)
                key(Released())
            key(pushtotalk.TapInterrupted())
            key(Released())
            await rig.until(lambda: len(rig.out.resolved) == 1)
            expected = [first] if release_first else []
            assert rig.heard == ([question] if release_first else [])
            if release_first:
                await rig.until(lambda: bool(rig.out.sent))
            assert rig.out.sent == expected

            await driver.choose("off")
            key(Pressed(2))
            key(pushtotalk.LongPressed(2))
            capture(partial)
            key(desk.InputChanged(False))
            key(desk.InputChanged(True))
            key(Released())
            await rig.until(lambda: len(rig.out.resolved) == 2)
            assert len(rig.heard) == len(expected)

            rig.texts.put_nowait(first)
            key(Pressed(3))
            key(pushtotalk.LongPressed(3))
            capture(question)
            key(Released())
            await rig.until(lambda: len(rig.out.sent) == len(expected) + 1)
            assert rig.heard[-1] == question

            # The desk falls quiet before the sender reports the response boundary. The opening
            # words are already in the microphone. Shift takes over the rest of the same answer.
            driver.clock.advance_to(4)
            await driver.say(DeskQuiet(ASKED))
            await driver.until(lambda: floor.gate.state == "listening")
            capture(request[:640])
            await driver.hear(b"s", b"S")
            await driver.drained()
            driver.clock.advance_to(4.25)
            await driver.say(HandsStoppedSpeaking(4, "desk", ASKED))
            await driver.until(lambda: floor.gate.turn_open)
            rig.texts.put_nowait(last)
            capture(request[640:1280])
            key(Pressed(5))
            key(pushtotalk.LongPressed(5))
            capture(request[1280:])
            key(Released())
            await rig.until(lambda: len(rig.out.sent) == len(expected) + 2)
            assert rig.heard[-1] == request

            await driver.say(HandsStoppedSpeaking(6, "desk", ASKED))
            await driver.until(lambda: len(driver.windows) == 2)
            driver.clock.advance_to(12)
            await driver.hear(b"s", b"S", b"q")
            await driver.drained()
            await driver.choose("off")
            assert not floor.gate.turn_open
            rig.texts.put_nowait(first)
            key(Pressed(12))
            key(pushtotalk.LongPressed(12))
            capture(question)
            key(Released())
            await rig.until(lambda: len(rig.out.sent) == len(expected) + 3)
            assert rig.out.sent == [*expected, first, last, first]
            assert rig.heard[-3:] == [question, request, question]
            assert floor.gate.state == "up"
        finally:
            await stop_desk(driving)


async def test_a_clip_hears_from_its_press_and_nothing_before_it(rig: Rig) -> None:
    shift, early, said = (bytes([n, n]) * 320 for n in (1, 2, 3))
    # A press that was Shift after all, then one said into before it meant talk.
    await rig.clip(["arming"], sound=shift)
    await rig.clip(["up"])
    await rig.clip(["arming", "arming"], sound=early)
    await rig.clip(["down", "up"], sound=said)
    await rig.texts.put("what time is it")
    assert await rig.everything_sent(clips=1) == ["what time is it"]
    assert rig.heard[0].startswith(early + early + said)
    assert shift not in rig.heard[0]


async def test_a_clip_keeps_everything_from_its_press_however_long_it_takes_to_mean_talk(rig: Rig) -> None:
    # Pipecat keeps the last second of audio nobody is speaking in; 60 frames of 20 ms arm for 1.2 s.
    early, said = (bytes([n, n]) * 320 for n in (2, 3))
    arming: list[GateState] = ["arming"] * 60
    await rig.clip(arming, sound=early)
    await rig.clip(["down", "up"], sound=said)
    await rig.texts.put("what time is it")
    assert await rig.everything_sent(clips=1) == ["what time is it"]
    assert rig.heard[0].startswith(early * 60 + said)


async def test_a_press_that_was_shift_leaves_nothing_behind_for_the_next_clip(rig: Rig) -> None:
    shift, said = (bytes([n, n]) * 320 for n in (1, 3))
    arming: list[GateState] = ["arming"] * 60
    up: list[GateState] = ["up"] * 60
    await rig.clip(arming, sound=shift)
    await rig.clip(up)
    await rig.clip(["arming", "down", "up"], sound=said)
    await rig.texts.put("what time is it")
    assert await rig.everything_sent(clips=1) == ["what time is it"]
    assert shift not in rig.heard[0]
    assert rig.heard[0].startswith(said * 2)


async def test_a_conversation_mode_turn_keeps_the_second_the_desk_heard_before_it_and_listens_on_after(
    rig: Rig,
) -> None:
    # Pipecat keeps the last second of audio nobody is speaking in: 50 frames of 20 ms. The desk listens for 1.6 s
    # while the room is quiet, then the user's first word comes as the detector makes sure of it.
    room, onset, said, after = (bytes([n, n]) * 320 for n in (1, 2, 3, 4))
    listening: list[GateState] = ["listening"]
    await rig.clip(listening * 70, sound=room)
    await rig.clip(listening * 5, sound=onset)
    await rig.clip(["arming", "down", "down"], sound=said)
    await rig.clip(["listening"], sound=after)
    await rig.texts.put("what time is it")
    assert await rig.everything_sent(clips=1) == ["what time is it"]
    assert rig.heard[0].startswith(room * 45 + onset * 5 + said * 3)
    assert after not in rig.heard[0]


async def test_a_conversation_mode_start_that_was_only_noise_opens_no_turn_and_the_desk_listens_on(rig: Rig) -> None:
    noise, said = (bytes([n, n]) * 320 for n in (1, 3))
    listening: list[GateState] = ["listening"]
    await rig.clip(["listening", "arming", "arming", "listening"], sound=noise)
    await rig.clip(listening * 60)
    await rig.clip(["arming", "down", "listening"], sound=said)
    await rig.texts.put("what time is it")
    assert await rig.everything_sent(clips=1) == ["what time is it"]
    assert noise not in rig.heard[0]


async def test_a_phone_turn_opened_while_the_desk_listens_hears_nothing_the_desk_heard(rig: Rig) -> None:
    room, said = (bytes([n, n]) * 320 for n in (1, 3))
    listening: list[GateState] = ["listening"]
    await rig.clip(listening * 20, sound=room)
    await rig.clip(["down", "down", "up"], sound=said, by="phone push-to-talk")
    await rig.texts.put("what time is it")
    assert await rig.everything_sent(clips=1) == ["what time is it"]
    assert room not in rig.heard[0]


async def test_a_turn_ended_and_the_next_armed_between_two_frames_is_sent(rig: Rig) -> None:
    # The verdict ends a turn in conversation mode and the voice arms the next before the microphone captures a frame at rest.
    said, more = (bytes([n, n]) * 320 for n in (3, 5))
    turn = (
        Gate()
        .after("listen", "conversation mode")
        .after("arm", "conversation mode")
        .after("start", "conversation mode")
    )
    for _ in range(3):
        await rig.capture(turn, said)
    await rig.capture(turn.after("stop", "conversation mode").after("arm", "conversation mode"), more)
    await rig.texts.put("what time is it")
    assert await rig.everything_sent(clips=1) == ["what time is it"]
    assert rig.heard[0].startswith(said * 3)
    assert more not in rig.heard[0]


class Speaker(FrameProcessor):
    """Stands in for the output transport: a marker waits here, as behind audio still playing, until a barge-in drops it."""

    def __init__(self) -> None:
        super().__init__()  # (untyped in Pipecat)
        self.playing: list[played.Marker] = []
        self.marked: asyncio.Event = asyncio.Event()

    @override
    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        match frame:
            case played.Marker():
                self.playing.append(frame)
                self.marked.set()
            case InterruptionFrame():
                self.playing.clear()
                await self.push_frame(frame, direction)
            case _:
                await self.push_frame(frame, direction)


@asynccontextmanager
async def reading(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> AsyncGenerator[tuple[Rig, list[Entry], "asyncio.Task[bool]"]]:
    """The rig with the player behind it, as the pipeline stands it ahead of the speaker, partway through reading a reply,
    and a line said through `heard` waiting on the speaker: what the player records, and that line's waiter."""
    cut: list[Entry] = []
    player, speaker = Player(cut.append), IdentityFilter()
    output = Speaker()
    async with rigged(
        monkeypatch, tmp_path, FrameProcessor(), [player.lines, speaker, output], [player.watching(speaker, output)]
    ) as rig:
        await rig.worker.queue_frames([spoken("The parser is fixed."), spoken("Its tests pass.")])
        line = asyncio.create_task(player.heard(hands_says("Shall I push it?")))
        try:
            marked: asyncio.Event = output.marked
            await marked.wait()
            assert len(output.playing) == 1
            yield rig, cut, line
        finally:
            line.cancel()


# Hands' own reply heard back through the echo canceller, or someone speaking: either way the desk's detector opens it.
OPENED_BY_THE_VOICE: list[Captured] = ["listening", "arming", "down", "down", "listening"]


def user_turns(rig: Rig) -> list[tuple[TurnStart, bool]]:
    """Each user turn's line, as it ended: when its trigger had it cut, and whether it did."""
    return [(entry.start, entry.barge_in_after is not None) for entry in rig.recorded if isinstance(entry, UserTurn)]


async def test_a_clip_the_voice_opened_that_heard_no_words_cuts_nothing_off_and_is_a_line(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    async with reading(monkeypatch, tmp_path) as (rig, cut, line):
        await rig.clip(OPENED_BY_THE_VOICE, by="conversation mode")
        await rig.texts.put("")
        # The line is recorded as Pipecat stops the turn, ahead of the stop reaching the end of the pipeline.
        await rig.until(lambda: user_turns(rig) == [("on a person", False)] and rig.out.stopped == 1)
        # The turn took the floor and nothing over: nothing behind it heard the user start, so the model's reply streams
        # on and runs on a tool's result, the reading plays on, and the line waits.
        assert (rig.out.started, rig.out.stopped, rig.out.interrupted, cut, line.done()) == (0, 1, 0, [], False)
        assert await rig.everything_sent(clips=1) == []
        # The closing clip is push-to-talk's, which cut the reading at once.
        assert user_turns(rig) == [("on a person", False), ("on the clip", True)]


async def test_a_clip_the_voice_opened_cuts_hands_off_once_whisper_hears_words_in_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    async with reading(monkeypatch, tmp_path) as (rig, cut, line):
        await rig.clip(OPENED_BY_THE_VOICE, by="conversation mode")
        await rig.until(lambda: rig.out.released == 1)
        # The turn is the user's from the clip's opening, but it takes nothing over until its words are heard.
        assert (rig.out.started, rig.out.interrupted, cut, line.done()) == (0, 0, [], False)
        await rig.texts.put("wait, not yet")
        assert await line is False
        assert cut == [BargeIn("The parser is fixed.", 1)]
        assert (rig.out.started, rig.out.interrupted) == (1, 1)
        assert await rig.everything_sent(clips=1) == ["wait, not yet"]
        assert user_turns(rig)[0] == ("on a person", True)


# A second of the user speaking, in 20 ms frames: the diarizer's first step of the run commits 0.33 s in and one every
# 0.24 s after, so three of the streaming recognizer's hearings.
SPEAKING: list[Captured] = ["down"] * 50


def hearings(rig: Rig) -> list[WideEvent]:
    """The event of each of the streaming recognizer's hearings, in order."""
    return [
        entry
        for entry in rig.recorded
        if isinstance(entry, WideEvent) and entry.event == "hearing" and entry.facts["listener"] == "streaming"
    ]


def overheard(rig: Rig) -> list[Fact]:
    """What came of each hearing, in order."""
    return [event.facts["heard"] for event in hearings(rig)]


def ends(rig: Rig) -> list[WideEvent]:
    """The streaming recognizer's hearing of each clip as it ended."""
    return [event for event in hearings(rig) if "fate" in event.facts]


def end_of(rig: Rig, clip: int) -> list[WideEvent]:
    """The streaming recognizer's hearing of `clip` as it ended, once it is recorded. One listener's hearings are run in
    the order it gave them, so every hearing of the clip is recorded by then; nothing in the turn waits on them."""
    return [event for event in ends(rig) if event.facts["clip"] == clip]


async def test_words_said_over_hands_in_a_clip_the_voice_opened_cut_it_off_while_the_user_is_still_speaking(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # As the audit log had it (hands-voice-o6o): conversation mode, hands reading a reply, and the user speaking over
    # it for seconds; hands was cut off only once end-of-turn detection closed the clip and Whisper heard it whole.
    async with reading(monkeypatch, tmp_path) as (rig, cut, line):
        rig.streamed.said.put("wait, not")
        await rig.clip(["listening", "arming", *SPEAKING], by="conversation mode")
        # Cut while the clip is still open: the user has not stopped speaking.
        assert (await line, rig.out.released) == (False, 0)
        assert cut == [BargeIn("The parser is fixed.", 1)]
        assert (rig.out.started, rig.out.interrupted) == (1, 1)
        await rig.clip([*SPEAKING, "listening"], by="conversation mode")
        await rig.texts.put("wait, not yet, read me the diff first")
        # What was heard while the clip was open only cut; the clip heard whole by the transcriber is what is sent.
        assert await rig.everything_sent(clips=1) == ["wait, not yet, read me the diff first"]
        assert user_turns(rig)[0] == ("on a person", True)
        # What cut hands off is on the hearing's event, to be looked into where the clip heard whole says nothing.
        await rig.until(lambda: bool(end_of(rig, 1)))
        [first, *_] = hearings(rig)
        assert (first.facts["clip"], first.facts["heard"], first.facts["barge_in"], first.facts["added"]) == (
            1,
            "words",
            True,
            (streaming.Said(0, "wait, not"),),
        )


async def test_a_clip_the_voice_opened_cuts_nothing_off_where_no_words_are_heard_in_it_while_it_is_open(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Hands' own reply heard back through the canceller as no word, or a cough, for as long as a user's sentence.
    async with reading(monkeypatch, tmp_path) as (rig, cut, line):
        await rig.clip(["listening", "arming", *SPEAKING, "listening"], by="conversation mode")
        await rig.texts.put("")
        await rig.until(lambda: user_turns(rig) == [("on a person", False)])
        await rig.until(lambda: bool(end_of(rig, 1)))
        assert set(overheard(rig)) == {"nothing"}
        assert (rig.out.started, rig.out.interrupted, cut, line.done()) == (0, 0, [], False)


async def test_a_clip_the_voice_opened_dropped_before_its_words_are_heard_cuts_nothing_off(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    async with reading(monkeypatch, tmp_path) as (rig, cut, line):
        # The model is behind: what was said in the clip is decoded only once it has been thrown away.
        rig.streamed.flowing.clear()
        await rig.clip(["listening", "arming", *SPEAKING, "dropped"], by="conversation mode")
        await rig.until(lambda: rig.out.released == 1)
        rig.streamed.said.put("stop")
        rig.streamed.flowing.set()
        await rig.until(lambda: len(hearings(rig)) == 4)
        # What it heard in a clip thrown away is no one's, and barges in on nothing.
        assert (overheard(rig)[0], {event.facts["barge_in"] for event in hearings(rig)}) == ("words", {False})
        await rig.until(lambda: user_turns(rig) == [("on a person", False)])
        assert (rig.out.started, rig.out.interrupted, cut, line.done()) == (0, 0, [], False)
        assert await rig.everything_sent(clips=1) == []


async def test_a_clip_the_voice_opened_is_heard_open_and_only_its_transcription_reads_the_vocabulary(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Hands' echo, or a cough, keeping a clip open: it is heard at every chunk the model decodes, which no vocabulary prompts.
    async with reading(monkeypatch, tmp_path) as (rig, cut, line):
        await rig.clip(["listening", "arming", *SPEAKING, "listening"], by="conversation mode")
        await rig.texts.put("")
        await rig.until(lambda: user_turns(rig) == [("on a person", False)])
        await rig.until(lambda: len(hearings(rig)) == 4)
        # Three while it is open, for the 1.04 s it gathered, a step of the diarizer's committing 0.33 s in and every
        # 0.24 s after; one as it ends.
        assert [event.facts.get("fate") for event in hearings(rig)] == [None] * 3 + ["sent"]
        assert len(rig.prompted) == 1
        assert (rig.out.started, rig.out.interrupted, cut, line.done()) == (0, 0, [], False)


async def test_a_clip_the_voice_opened_not_heard_while_open_barges_in_on_the_words_it_is_heard_whole_with(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    async with reading(monkeypatch, tmp_path) as (rig, cut, line):
        rig.streamed.said.put(RuntimeError("Metal ran out of memory"))
        await rig.clip(["listening", "arming", *SPEAKING], by="conversation mode")
        await rig.until(lambda: len(hearings(rig)) == 3)
        # Its words are not known, so nothing heard while it is open barges in.
        assert (set(overheard(rig)), line.done()) == ({"nothing"}, False)
        # Heard whole as it closes, and cut on its words then; its end says why it was not heard open.
        await rig.clip([*SPEAKING, "listening"], by="conversation mode")
        await rig.texts.put("wait, not yet")
        assert await line is False
        assert cut == [BargeIn("The parser is fixed.", 1)]
        await rig.until(lambda: user_turns(rig) == [("on a person", True)])
        await rig.until(lambda: bool(end_of(rig, 1)))
        [whole] = end_of(rig, 1)
        assert (whole.outcome, whole.error, whole.facts["clip"]) == (
            "failed",
            "RuntimeError: decoding failed: RuntimeError: Metal ran out of memory",
            1,
        )
        assert [
            (event.facts["clip"], event.facts.get("barge_in"))
            for event in rig.recorded
            if isinstance(event, WideEvent) and event.event == "clip"
        ] == [(1, "at close")]


# The voice hands speaks in.
SPOKEN_IN = voices.source(voicechoice.DEFAULT)


def turn_lines(rig: Rig) -> list[UserTurn]:
    return [entry for entry in rig.recorded if isinstance(entry, UserTurn)]


@pytest.mark.parametrize("by", ["conversation mode", "wake word"])
async def test_a_person_over_hands_in_a_clip_the_voice_opened_cuts_it_off_while_they_speak_and_the_turn_says_how_soon(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, by: Trigger
) -> None:
    async with reading(monkeypatch, tmp_path) as (rig, cut, line):
        for _ in range(2 * len(SPEAKING) + 2):
            rig.streamed.said.put("wait")
        await rig.clip(["listening", "arming", *SPEAKING, *SPEAKING], by=by, voices=(SPOKEN_IN,))
        # Cut while the clip is still open, on the first words heard in it: the canceller took hands' voice out of the sound.
        assert (await line, rig.out.released) == (False, 0)
        assert cut == [BargeIn("The parser is fixed.", 1)]
        assert (rig.out.started, rig.out.interrupted) == (1, 1)
        await rig.clip(["listening"], by=by, voices=(SPOKEN_IN,))
        await rig.texts.put("wait, not yet")
        await rig.until(lambda: len(turn_lines(rig)) == 1)
        [turn] = turn_lines(rig)
        # [LAW:nothing-unseen] how long after their first word the barge-in came.
        assert turn.start == "on a person"
        assert turn.barge_in_after is not None
        assert turn.barge_in_after_speech is not None
        assert turn.barge_in_after_speech > 0


async def test_a_turn_the_voice_opened_barges_in_once_for_all_its_clips_words_and_ends_once_every_clip_resolves(
    rig: Rig,
) -> None:
    await rig.clip(OPENED_BY_THE_VOICE, by="conversation mode")
    await rig.clip(OPENED_BY_THE_VOICE, by="conversation mode")
    await rig.until(lambda: rig.out.released == 2)
    await rig.texts.put("turn it off")
    await rig.texts.put("and the lights")
    # The cut lands behind the first clip's words, ahead of the second's: neither is dropped by it.
    assert await rig.everything_sent(clips=2) == ["turn it off and the lights"]
    assert rig.out.interrupted == 2  # the closing clip's is the second
    assert user_turns(rig)[0] == ("on a person", True)


async def test_push_to_talk_pressed_in_a_turn_the_voice_opened_barges_in_at_once(rig: Rig) -> None:
    await rig.clip(OPENED_BY_THE_VOICE, by="conversation mode")
    await rig.until(lambda: rig.out.released == 1)
    await rig.clip(["down", "down", "up"])
    await rig.until(lambda: rig.out.interrupted == 1)
    await rig.texts.put("")
    await rig.texts.put("stop")
    assert await rig.everything_sent(clips=2) == ["stop"]
    assert user_turns(rig)[0] == ("on a person", True)


@pytest.mark.parametrize(
    ("by", "states"), [("push-to-talk", ["down", "down", "up"]), ("conversation mode", OPENED_BY_THE_VOICE)]
)
async def test_the_reply_a_turn_cut_off_is_written_ahead_of_the_words_that_cut_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, by: Trigger, states: list[Captured]
) -> None:
    # The pipeline's stages between the user's turn and the assistant aggregator, which writes the reply as cut off.
    stages: list[FrameProcessor] = [IdentityFilter() for _ in range(8)]
    async with rigged(monkeypatch, tmp_path, FrameProcessor(), stages) as rig:
        written: list[Entry] = []
        record_turns(*rig.conversation, rig.out.changed.after(written.append))
        await rig.worker.queue_frames([LLMFullResponseStartFrame(), ended("The parser is fixed.")])
        await rig.until(lambda: "The parser is fixed." in rig.out.order)
        await rig.clip(states, by=by)
        await rig.until(lambda: rig.out.released == 1)
        # A turn the voice opened barges in as its words arrive, a few stages ahead of them; the audit log still reads in order.
        await rig.texts.put("wait, not yet")
        await rig.until(lambda: len(written) == 2)
        assert written == [Replied("The parser is fixed.", interrupted=True), Transcribed("wait, not yet")]


@pytest.mark.parametrize("by", ["push-to-talk", "phone push-to-talk"])
async def test_a_clip_the_user_opened_on_purpose_cuts_hands_off_at_once_with_or_without_words(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, by: Trigger
) -> None:
    async with reading(monkeypatch, tmp_path) as (rig, cut, line):
        await rig.clip(["down", "down", "up"], by=by)
        # Cut before Whisper has heard anything: its transcription waits on the test.
        assert await line is False
        assert cut == [BargeIn("The parser is fixed.", 1)]
        await rig.texts.put("")
        assert await rig.everything_sent(clips=1) == []
        assert user_turns(rig)[0] == ("on the clip", True)


async def test_words_typed_are_sent_as_a_turn_of_their_own(rig: Rig) -> None:
    await rig.worker.queue_frame(Typed(text="what time is it"))
    assert await rig.everything_sent(clips=1) == ["what time is it"]
    assert rig.received == [None, None]


async def test_words_typed_cut_hands_off_at_once(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    async with reading(monkeypatch, tmp_path) as (rig, cut, line):
        await rig.worker.queue_frame(Typed(text="stop there"))
        assert await line is False
        assert cut == [BargeIn("The parser is fixed.", 1)]
        assert await rig.everything_sent(clips=1) == ["stop there"]
        assert user_turns(rig)[0] == ("on the clip", True)


async def test_words_typed_while_a_desk_clip_is_open_stay_in_the_shared_pages_own_turn(rig: Rig) -> None:
    await rig.clip(["down", "down"], sound=b"\x01\x00" * 320)
    await rig.until(lambda: rig.out.clips == [1])
    await rig.worker.queue_frame(Typed(text="and the tests"))
    await rig.until(lambda: rig.out.resolved == [2])
    await rig.clip(["up"], sound=b"\x01\x00" * 320)
    await rig.texts.put("run the parser")
    assert await rig.everything_sent(clips=2) == ["and the tests", "run the parser"]
    # The gate's clip is heard from its own audio: both frames captured while it was down.
    assert rig.heard[0].startswith(b"\x01\x00" * 320 * 2)


async def test_words_typed_while_a_clip_is_being_transcribed_come_after_its_words(rig: Rig) -> None:
    await rig.clip(["down", "up"])
    await rig.until(lambda: rig.out.clips == [1])
    await rig.worker.queue_frame(Typed(text="and the tests"))
    await rig.until(lambda: rig.out.clips == [1, 2])
    await rig.texts.put("run the parser")
    assert await rig.everything_sent(clips=2) == ["run the parser", "and the tests"]


async def test_a_dropped_clip_ends_its_turn_and_sends_nothing(rig: Rig) -> None:
    await rig.clip(["down", "down", "dropped"])
    assert await rig.everything_sent(clips=1) == []


async def test_a_clip_that_heard_nothing_ends_its_turn_and_sends_nothing(rig: Rig) -> None:
    await rig.clip(["down", "up"])
    await rig.texts.put("")
    assert await rig.everything_sent(clips=1) == []


async def test_a_clip_a_press_finds_open_is_sent_and_the_press_is_a_clip_of_its_own(rig: Rig) -> None:
    # A press that finds the gate down sends the clip, its release gone by unseen, and arms again between two frames, so
    # no frame sees the gate at rest.
    await rig.clip(["down", "arming", "down", "up"])
    await rig.texts.put("what time is it")
    await rig.texts.put("and the date")
    assert " ".join(await rig.everything_sent(clips=2)) == "what time is it and the date"


# 20 ms of speech at 16 kHz, as the gated microphone captures it.
FRAME_SECONDS = 0.02
SPEECH = bytes([3, 3]) * 320


@dataclass
class Timeline:
    """The pipeline's input over a timeline, each gate write and each frame captured under it, and every move the trigger
    made."""

    received: list[GateWritten | GatedAudio]
    moves: list[Move]
    # The gate as last written, which the last frame was captured under.
    gate: Gate

    def states(self) -> list[GateState]:
        """The gate state each frame was captured under, as the gate writes ahead of it record."""
        return [gate.state for gate, _ in captured_under(self.received)]

    def clip_frames(self) -> int:
        """How many frames were captured with the turn open or its press arming: the audio the turn is made of."""
        return sum(state in ("arming", "down") for state in self.states())


def play_out[S, E](
    step: Callable[[S, E], tuple[S, tuple[Act | Move, ...]]],
    state: S,
    asked: Callable[[S, E, S], tuple[tuple[float, E], ...]],
    told: Sequence[tuple[float, E]],
    seconds: float,
    by: Trigger,
) -> Timeline:
    """Speech captured every 20 ms for `seconds`, under the gate as the trigger's own `step` moves it: each event of `told`,
    and each that a step `asked` to be told later, stepped at its instant, as the loop delivers them. No keyboard, no
    microphone and no clock: hours play out in the time it takes to step them."""
    # In order of instant, then of arrival: the loop's own order for two calls due at once.
    arrival = itertools.count()
    due: list[tuple[float, int, E]] = [(at, next(arrival), event) for at, event in told]
    heapq.heapify(due)
    gate, received, moves = Gate(), list[GateWritten | GatedAudio](), list[Move]()
    for n in range(round(seconds / FRAME_SECONDS)):
        while due and due[0][0] <= n * FRAME_SECONDS:
            _, _, event = heapq.heappop(due)
            was = state
            state, acts = step(state, event)
            for at, later in asked(was, event, state):
                heapq.heappush(due, (at, next(arrival), later))
            for act in acts:
                match act:
                    # What moves no gate: a verdict asked for, a change of listening mode, and the window's cue and what came of it.
                    case (
                        voiceturn.Judging()
                        | desk.ModeChanged()
                        | desk.FollowUpWindowOpened()
                        | desk.FollowUpWindowClosed()
                        | desk.NoFollowUpWindow()
                    ):
                        pass
                    case desk.Made(move=move, by=trigger):
                        moves.append(move)
                        gate = gate.after(move, trigger)
                        received.append(GateWritten(gate=gate))
                    case move:
                        moves.append(move)
                        gate = gate.after(move, by)
                        received.append(GateWritten(gate=gate))
        received.append(gate.framed(SPEECH, SPEECH, None, 16000, 1))
    return Timeline(received, moves, gate)


def push_to_talk_timeline(told: Sequence[tuple[float, KeyEvent]], seconds: float) -> Timeline:
    """Push-to-talk, told `told`, with its press's LongPressed and TimedOut told as `keys.tapped` tells them."""
    return play_out(
        pushtotalk.step, Idle(), lambda _was, event, _now: pushtotalk.asked(event), told, seconds, "push-to-talk"
    )


def in_conversation_mode(told: Sequence[tuple[float, desk.Event]], seconds: float) -> Timeline:
    """The desk, told `told`, with its push-to-talk presses told as `keys.tapped` tells them and each turn's limit as
    `deskdriver.drive` tells it."""

    def asked(was: desk.Desk, event: desk.Event, now: desk.Desk) -> tuple[tuple[float, desk.Event], ...]:
        return (
            *(pushtotalk.asked(event) if isinstance(event, KeyEvent) else ()),
            *voiceturn.asked(desk.turn_of(was.phase), desk.turn_of(now.phase)),
        )

    return play_out(desk.step, desk.Desk(desk.Loaded(desk.Resting("off"))), asked, told, seconds, "conversation mode")


async def test_a_push_to_talk_turn_of_three_minutes_of_speech_reaches_the_brain_whole_as_one_turn(rig: Rig) -> None:
    timeline = push_to_talk_timeline([(0.0, Pressed(0.0)), (180.0, Released())], 181.0)
    assert timeline.moves == ["arm", "start", "stop"]
    await rig.play(timeline)
    await rig.texts.put("three minutes of dictation")
    assert await rig.everything_sent(clips=1) == ["three minutes of dictation"]
    # Every frame from the press to the release, then Pipecat's silence: 180 s of it, none cut.
    assert timeline.clip_frames() == 9000
    assert rig.heard[0].rstrip(b"\x00") == SPEECH * timeline.clip_frames()


async def test_a_conversation_mode_turn_of_three_minutes_of_speech_reaches_the_brain_whole_as_one_turn(
    rig: Rig,
) -> None:
    to_conversation = [(1.0, desk.Chosen("conversation", "tool"))]
    timeline = in_conversation_mode(
        [
            *to_conversation,
            (2.0, voiceturn.SpeechStarted(2.0)),
            (182.0, voiceturn.TurnEnded("verdict", voiceturn.TurnId(1))),
        ],
        183.0,
    )
    assert timeline.moves == ["listen", "arm", "start", "stop"]
    await rig.play(timeline)
    await rig.texts.put("three minutes of conversation")
    assert await rig.everything_sent(clips=1) == ["three minutes of conversation"]
    # The turn is all 180 s it was open, after the second the desk heard before it.
    assert timeline.clip_frames() == 9000
    assert rig.heard[0].rstrip(b"\x00") == SPEECH * (timeline.clip_frames() + 50)


async def test_a_turn_whose_release_never_comes_is_sent_at_the_limit_with_all_it_recorded(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("hands.voice.pushtotalk.MAX_SPEECH_SECONDS", 3.0)
    # Pressed, and never released: a key stuck down, or a release macOS never reported.
    timeline = push_to_talk_timeline([(0.0, Pressed(0.0))], 5.0)
    assert timeline.moves == ["arm", "start", "timeout"]
    await rig.play(timeline)
    await rig.texts.put("what I said before the limit")
    assert await rig.everything_sent(clips=1) == ["what I said before the limit"]
    # The three seconds up to the limit, every one; after it the microphone is closed, and the room is no part of it.
    assert timeline.clip_frames() == 150
    assert rig.heard[0].rstrip(b"\x00") == SPEECH * timeline.clip_frames()
    [*_, (_, last)] = captured_under(timeline.received)
    assert last.audio == bytes(len(SPEECH))


async def test_a_conversation_mode_turn_that_never_ends_is_sent_at_the_limit_with_all_it_recorded(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("hands.voice.pushtotalk.MAX_SPEECH_SECONDS", 3.0)
    to_conversation = [(1.0, desk.Chosen("conversation", "tool"))]
    # Speech that never stops and is never judged ended.
    timeline = in_conversation_mode([*to_conversation, (2.0, voiceturn.SpeechStarted(2.0))], 6.0)
    assert timeline.moves == ["listen", "arm", "start", "timeout"]
    await rig.play(timeline)
    await rig.texts.put("what I said before the limit")
    assert await rig.everything_sent(clips=1) == ["what I said before the limit"]
    # The three seconds up to the limit, every one, after the second the desk heard before it.
    assert timeline.clip_frames() == 150
    assert rig.heard[0].rstrip(b"\x00") == SPEECH * (timeline.clip_frames() + 50)


async def test_a_clip_dropped_while_the_last_is_transcribed_leaves_the_last_to_be_sent(rig: Rig) -> None:
    # The second press joins the turn the first is still open in; its drop must not end that turn before the first
    # clip's words are in it.
    await rig.clip(["down", "down", "up", "down", "dropped"])
    await rig.until(lambda: rig.out.clips == [1, 2])
    await rig.texts.put("what time is it")
    assert await rig.everything_sent(clips=2) == ["what time is it"]


async def test_a_clip_that_heard_nothing_does_not_end_the_clip_pressed_after_it(rig: Rig) -> None:
    await rig.clip(["down", "up", "down", "down"])
    await rig.until(lambda: rig.out.clips == [1, 2])
    # The first clip's empty transcription arrives while the second is still open.
    await rig.texts.put("")
    await rig.clip(["up"])
    await rig.texts.put("how many sessions are running")
    assert await rig.everything_sent(clips=2) == ["how many sessions are running"]


async def by_hand(rig: Rig, clip: int) -> None:
    """A clip as a hand makes it: the gate down until its press has crossed the pipeline, then up until its release has.

    The latency observer takes a press and a release by the user going from one to the other, so a release queued in
    the same burst as its press, as the other tests here queue them, reaches it between two pushes of that press and
    reads as a second clip."""
    await rig.clip(["down"])
    await rig.until(lambda: rig.out.clips[-1:] == [clip])
    await rig.clip(["up"])
    await rig.until(lambda: rig.out.released == clip)


def by_push_to_talk(number: int) -> list[Told]:
    """What the page is told of a push-to-talk clip, numbered `number`, as it opens and as it is sent."""
    return [ClipOpened(Clip(number, "push-to-talk"), number - 1), ClipReleased(Clip(number, "push-to-talk"))]


async def test_a_turn_with_no_words_is_told_as_that_once_it_ends(rig: Rig) -> None:
    await by_hand(rig, 1)
    await rig.texts.put("")
    await rig.until(lambda: rig.out.stopped == 1 and len(rig.told) >= 3)
    assert rig.told == [*by_push_to_talk(1), ClipMilestone(Clip(1, "push-to-talk"), "no words")]


async def test_a_silent_clip_in_a_turn_that_has_words_is_not_told_as_no_words(rig: Rig) -> None:
    await by_hand(rig, 1)
    await rig.clip(["down"])
    await rig.until(lambda: rig.out.clips == [1, 2])
    # The first clip's words arrive while the second is still open, so both are one turn.
    await rig.texts.put("what time is it")
    await rig.until(lambda: rig.out.resolved == [1])
    await rig.clip(["up"])
    await rig.texts.put("")
    await rig.until(lambda: rig.out.sent == ["what time is it"] and len(rig.told) >= 5)
    assert rig.out.asked_from == [Clip(2, "push-to-talk")]
    assert rig.out.first_words == [Clip(1, "push-to-talk")]
    assert rig.told == [
        *by_push_to_talk(1),
        ClipOpened(Clip(2, "push-to-talk"), 1),
        ClipMilestone(Clip(1, "push-to-talk"), "transcript"),
        ClipReleased(Clip(2, "push-to-talk")),
    ]


async def test_a_clip_whisper_is_slow_to_transcribe_is_sent_with_its_own_turn(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    clock = VirtualClock()
    first_wait: asyncio.Future[float | None] = asyncio.get_running_loop().create_future()

    class ControllerAsyncio:
        Event = asyncio.Event

        @staticmethod
        async def wait_for(ready: Awaitable[bool], timeout: float | None) -> bool:  # noqa: ASYNC109 - asyncio signature
            if not first_wait.done():
                first_wait.set_result(timeout)
            async with clock.timeout(timeout):
                return await ready

    # Pipecat owns a second deadline in its controller. Exercise the real controller with only its timer changed.
    monkeypatch.setattr(user_turn_controller, "asyncio", ControllerAsyncio)
    async with rigged(monkeypatch, tmp_path, FrameProcessor(), [], clock=clock) as rig:
        await by_hand(rig, 1)
        await rig.until(lambda: len(rig.heard) == 1)
        assert await first_wait == math.inf
        clock.advance(6)  # Past Pipecat's default five-second stop deadline.
        await clock.sleep(0)
        assert rig.out.stopped == 0
        await rig.texts.put("what time is it")
        await rig.until(lambda: rig.out.sent == ["what time is it"] and len(rig.told) >= 3)
        assert rig.out.stopped == 1
        assert rig.told == [*by_push_to_talk(1), ClipMilestone(Clip(1, "push-to-talk"), "transcript")]


async def test_a_clip_whisper_could_not_transcribe_is_told_as_failed_and_not_as_no_words(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def refused(_self: Whisper, clip: int, sound: Sound, prompt: str | None) -> ClipHeard:
        raise ConnectionError("LowTalker is not serving")

    monkeypatch.setattr(Whisper, "_heard", refused)
    await by_hand(rig, 1)
    await rig.until(lambda: rig.out.stopped == 1 and len(rig.told) >= 3)
    assert rig.told == [*by_push_to_talk(1), ClipMilestone(Clip(1, "push-to-talk"), "failed")]


async def test_a_clip_whisper_never_finishes_transcribing_fails_and_ends_its_turn(rig: Rig) -> None:
    await by_hand(rig, 1)
    await rig.until(lambda: len(rig.heard) == 1)
    rig.clock.advance(TRANSCRIBING_SECONDS - 1)
    await rig.clock.sleep(0)
    assert rig.out.stopped == 0
    rig.clock.advance(1)
    await rig.until(lambda: rig.out.stopped == 1 and rig.out.resolved == [1] and len(rig.told) >= 3)
    assert rig.told == [*by_push_to_talk(1), ClipMilestone(Clip(1, "push-to-talk"), "failed")]


async def test_a_long_turn_has_as_long_as_it_ran_to_be_transcribed(rig: Rig) -> None:
    seconds = int(TRANSCRIBING_SECONDS) + 5
    await rig.clip(["down"], sound=SPEECH * (50 * seconds))
    await rig.out.first_audio.wait()
    await rig.clip(["up"])
    await rig.until(lambda: len(rig.heard) == 1)
    rig.clock.advance(seconds - 1)
    await rig.clock.sleep(0)
    await rig.texts.put("a long dictation")
    await rig.until(
        lambda: rig.out.stopped == 1 and rig.out.resolved == [1] and len(rig.told) >= 3 and bool(rig.out.sent)
    )
    assert rig.told == [*by_push_to_talk(1), ClipMilestone(Clip(1, "push-to-talk"), "transcript")]
    assert rig.out.sent == ["a long dictation"]


API, WEB = SessionId("api"), SessionId("web")


def waiting() -> Unprompted:
    return Unprompted(SessionGone(API), (heard(),))


def asking(session: SessionId, request: str) -> Unprompted:
    return Unprompted(Narrate(Asking(session, RequestId(request), Permission("Bash", {"command": "ls"}))), (heard(),))


def finished(session: SessionId, reply: str) -> Unprompted:
    return Unprompted(Finished(session, (News(None, reply, "", "", (), frozenset()),), "full"), (heard(),))


def let_go(unprompted: Unprompted) -> dict[str, Fact]:
    """What the floor found of the one thing hands heard that `unprompted` tells, and its fate where the floor settled it."""
    [utterance] = unprompted.utterances
    settled: dict[str, Fact] = {"fate": utterance.settled.result()} if utterance.settled.done() else {}
    return {key: value for key, value in utterance.facts.items() if key in ("held_ms", "told", "folded")} | settled


# A clip push-to-talk opens and lets go of, and one the voice opens and its end of turn closes.
CLIPS: list[tuple[Trigger, list[Captured], list[Captured]]] = [
    ("push-to-talk", ["down", "down"], ["up"]),
    ("conversation mode", ["listening", "arming", "down", "down"], ["listening"]),
]


@pytest.mark.parametrize(
    ("by", "opened", "let_go_of", "order"),
    [
        # Push-to-talk's turn takes over as it opens; the voice's only once its words are heard, so after the floor held.
        (*CLIPS[0], ["started", "marker", "stopped"]),
        (*CLIPS[1], ["marker", "started", "stopped"]),
    ],
)
async def test_a_session_waiting_while_push_to_talk_is_held_is_said_after_the_users_turn_is_sent_and_not_before(
    rig: Rig, by: Trigger, opened: list[Captured], let_go_of: list[Captured], order: list[str]
) -> None:
    rig.clock.advance_to(10.0)
    # A turn the voice opens holds the floor from its opening, though it takes nothing over until its words are heard.
    await rig.clip(opened, by=by)
    await rig.until(lambda: rig.out.clips == [1])
    gone = waiting()
    await rig.worker.queue_frames([gone, TextFrame("marker")])
    # Frames keep their order, so the marker past the floor with the announcement not is the announcement held.
    await rig.until(lambda: "marker" in rig.out.order)
    rig.clock.advance_to(13.5)
    await rig.clip(let_go_of, by=by)
    await rig.texts.put("what time is it")
    await rig.until(lambda: "said: The session api is gone." in rig.out.order)
    assert rig.out.order == [*order, "sent: what time is it", "said: The session api is gone."]
    assert let_go(gone) == {"held_ms": 3500.0, "told": "SessionGone", "folded": 1}


async def test_a_press_that_passes_the_floor_ahead_of_the_last_turns_stop_keeps_the_floor_until_its_own_turn_stops() -> (
    None
):
    """The stop comes back up from the user aggregator while a press goes down past the floor, so the press can arrive
    first: the floor stays the user's through the turn that press opened."""
    out = Recorded()
    one, two = Clip(1, "push-to-talk"), Clip(2, "conversation mode")
    async with running([Floor(lambda id: id, dict, SYSTEM), out], []) as run:
        await run.worker.queue_frames([TurnOpened(clip=one), TurnResolved(clip=one)])
        await out.changed.until(lambda: out.resolved == [1])
        # The aggregator stops the first turn behind its clip's resolution, as the second clip opens.
        await run.worker.queue_frames(
            [TurnOpened(clip=two), UserStoppedSpeakingFrame(), waiting(), TextFrame("marker")]
        )
        await out.changed.until(lambda: "marker" in out.order)
        assert not any(each.startswith("said:") for each in out.order)
        await run.worker.queue_frame(TurnResolved(clip=two))
        await out.changed.until(lambda: out.resolved == [1, 2])
        await run.worker.queue_frame(UserStoppedSpeakingFrame())
        await out.changed.until(lambda: "said: The session api is gone." in out.order)
        assert out.order == ["stopped", "marker", "stopped", "said: The session api is gone."]


def waiting_on(session: SessionId, request: str) -> Session:
    """The session live, its dialog waiting on the user to answer `request`."""
    member = Membership(session, pid=4242, cwd=Path("/code/a"), transcript=Path("/code/a/t.jsonl"))
    dialog = Held(Permission("Bash", {"command": "ls"}), RequestId(request), 0.0)
    return Session(member, Running(Busy(), Stamp(1000), None), mode=None, dialogs=(dialog,))


async def test_a_request_heard_while_push_to_talk_is_held_is_handed_the_brain_after_the_users_turn(rig: Rig) -> None:
    rig.live[API] = waiting_on(API, "r1")
    await rig.clip(["down", "down"])
    await rig.until(lambda: rig.out.started == 1)
    await rig.worker.queue_frames([asking(API, "r1"), TextFrame("marker")])
    await rig.until(lambda: "marker" in rig.out.order)
    await rig.clip(["up"])
    await rig.texts.put("what time is it")
    await rig.until(lambda: len(rig.out.order) == 5)
    assert rig.out.order[:4] == ["started", "marker", "stopped", "sent: what time is it"]
    assert rig.out.order[4].startswith(
        "told: [hands] The Claude Code session api is waiting for permission to use Bash"
    )


async def test_two_sessions_finishing_during_one_push_to_talk_turn_are_told_asks_first_and_one_telling_a_session(
    rig: Rig,
) -> None:
    """What a session waits on the user for is told before what a session did; a session's turns that finished while
    the user talked are one telling; and a request answered at the keyboard meanwhile is not told at all."""
    rig.live[API] = replace(waiting_on(API, "previous"), dialogs=())
    rig.live[WEB] = waiting_on(WEB, "w2")
    await rig.clip(["down", "down"])
    await rig.until(lambda: rig.out.started == 1)
    # web's first request was answered at the keyboard while push-to-talk was down; its second still waits.
    held = [finished(API, "Fixed the parser."), asking(WEB, "w1"), finished(API, "Pushed it."), asking(WEB, "w2")]
    rig.clock.advance_to(2.0)
    await rig.worker.queue_frames([*held, TextFrame("marker")])
    await rig.until(lambda: "marker" in rig.out.order)
    # Each is held from when it came, not from the press.
    rig.clock.advance_to(5.0)
    await rig.clip(["up"])
    await rig.texts.put("what time is it")
    await rig.until(lambda: len(rig.out.told) == 2)
    asked, told = rig.out.told
    assert rig.out.sent == ["what time is it"]
    assert asked.startswith("[hands] The Claude Code session web is waiting for permission")
    assert "Request id: w2." in asked
    assert told.startswith(
        "[hands] The Claude Code session api (id api) finished 2 turns. The last thing it said was:\n\nFixed the parser.\n\nThen, in the turn after that: The last thing it said was:\n\nPushed it."
    )
    # Each thing heard is followed to its fate: both turns told in one telling, and the request answered meanwhile dropped.
    assert [let_go(each) for each in held] == [
        {"held_ms": 3000.0, "told": "Finished", "folded": 2},
        {"held_ms": 3000.0, "fate": "dropped"},
        {"held_ms": 3000.0, "told": "Finished", "folded": 2},
        {"held_ms": 3000.0, "told": "Narrate", "folded": 1},
    ]


async def test_a_press_that_was_shift_after_all_gives_back_what_waited_for_it(rig: Rig) -> None:
    await rig.clip(["down"])
    await rig.until(lambda: rig.out.started == 1)
    await rig.worker.queue_frame(waiting())
    await rig.clip(["dropped"])
    await rig.until(lambda: "said: The session api is gone." in rig.out.order)
    assert rig.out.order == ["started", "stopped", "said: The session api is gone."]


async def test_what_hands_says_with_no_turn_open_passes_at_once_and_records_no_wait(rig: Rig) -> None:
    gone = waiting()
    await rig.worker.queue_frame(gone)
    await rig.until(lambda: rig.out.order == ["said: The session api is gone."])
    assert let_go(gone) == {"held_ms": 0.0, "told": "SessionGone", "folded": 1}


async def test_a_request_answered_before_it_reaches_the_floor_is_not_told(rig: Rig) -> None:
    answered = asking(API, "gone")
    await rig.worker.queue_frames([answered, TextFrame("marker")])
    await rig.until(lambda: "marker" in rig.out.order)
    assert rig.out.order == ["marker"]
    assert let_go(answered) == {"held_ms": 0.0, "fate": "dropped"}


def owned() -> ClipOwner:
    return ClipOwner(SYSTEM, Whisper(clock=SYSTEM, prompt=unprompted, record=lambda _: None), (), lambda _: None)


async def test_the_clip_owner_hears_only_the_gated_microphone() -> None:
    with pytest.raises(TypeError, match="is not the gated microphone's"):
        await owned().process_frame(InputAudioRawFrame(b"\x00\x00", 16000, 1), FrameDirection.DOWNSTREAM)


async def test_the_clip_owner_hears_only_mono_audio_at_the_rate_every_model_hears() -> None:
    with pytest.raises(ValueError, match="48000 Hz"):
        await owned()._captured(Gate().framed(b"\x00\x00", b"\x00\x00", None, 48000, 1))


async def test_over_many_turns_each_is_sent_as_its_own_words_and_neither_side_keeps_any_of_them(rig: Rig) -> None:
    """hands-brain-80y: each turn was appended to a message list the brain's stage was handed whole, which grew for as
    long as the daemon ran; the stage counted what it had read to pick the new words out."""
    said = [f"turn {n}" for n in range(10)]
    for words in said:
        await rig.clip(["down", "up"])
        await rig.texts.put(words)
        await rig.until(lambda words=words: rig.out.sent[-1:] == [words])
    assert rig.out.sent == said
    user, assistant = rig.conversation
    assert user.messages == assistant.messages == []


async def test_each_clip_the_gate_sent_or_dropped_is_told_with_each_speakers_words_beside_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    async with rigged(monkeypatch, tmp_path, FrameProcessor(), []) as rig:
        rig.streamed.said.put("what time")
        rig.streamed.said.put(streaming.Said(1, "is it"))
        # Two of the diarizer's frames, each decoding one speaker's words.
        speaking: list[Captured] = ["down"] * 8
        await rig.clip([*speaking, "up"], sound=struct.pack("<h", 1000) * 320)
        await rig.texts.put("what time is it")
        # Once the first clip's silence has been decoded, so the next words are the second's.
        await rig.until(lambda: len(ends(rig)) == 1)
        rig.streamed.said.put(streaming.Said(1, "never mind"))
        await rig.clip(["down", "dropped"], sound=struct.pack("<h", 1000) * 320)
        await rig.until(lambda: len(ends(rig)) == 2)
        sent, dropped = ends(rig)
        assert (sent.facts["clip"], sent.facts["fate"], sent.facts["words"]) == (
            1,
            "sent",
            (streaming.Said(0, "what time"), streaming.Said(1, "is it")),
        )
        assert (dropped.facts["clip"], dropped.facts["fate"], dropped.facts["words"]) == (
            2,
            "dropped",
            (streaming.Said(1, "never mind"),),
        )


async def test_a_clip_whose_streaming_breaks_still_sends_its_words(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    async with rigged(monkeypatch, tmp_path, FrameProcessor(), []) as rig:
        rig.streamed.said.put(RuntimeError("the model broke"))
        await rig.clip(["down", "down", "up"], sound=struct.pack("<h", 1000) * 320)
        await rig.texts.put("what time is it")
        assert await rig.everything_sent(clips=1) == ["what time is it"]
        # The broken stream fails every clip from it on, the one `everything_sent` closes the run with too.
        await rig.until(lambda: len(ends(rig)) == 2)
        assert [(event.facts["clip"], event.outcome) for event in ends(rig)] == [(1, "failed"), (2, "failed")]
