"""Assemble the voice pipeline from a configuration.

Building it loads the local models, Whisper's and pocket-tts's, so a
built voice answers its first turn as fast as its tenth; nothing here opens a
microphone or calls an API until the returned worker is run. `VoiceConfig` is
the whole variability of the pipeline as data.
"""

import math
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, override

from pipecat.frames.frames import Frame, InterruptionFrame, LLMFullResponseEndFrame
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_response_universal import LLMUserAggregatorParams
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.turns.user_turn_strategies import UserTurnStrategies

from hands.clock import Clock
from hands.core.place import ClientCall
from hands.sessions.audit import Record
from hands.sessions.overview import SessionRef
from hands.sessions.wide import annotate
from hands.voice import conversation, loads, voicechoice, voices
from hands.voice.backends import ClaudeCodeBackend
from hands.voice.clipowner import ClipOwner
from hands.voice.clips import Transcriber
from hands.voice.devicechoice import Choices
from hands.voice.echo import EchoCanceller
from hands.voice.floor import Floor
from hands.voice.floorcontrol import FloorControl
from hands.voice.latency import LatencyObserver
from hands.voice.miniplayer import MiniPlayer
from hands.voice.phone import Phone
from hands.voice.player import Lines, Markers, Player
from hands.voice.recorder import Recorder
from hands.voice.remoteaudio import RemoteAudio
from hands.voice.routedspeaker import RoutedSpeaker
from hands.voice.transcript import TranscriptObserver
from hands.voice.turnstart import TriggerTurnStart, interrupting
from hands.voice.turnstop import (
    ClipDiscarded,
    ClipSent,
    ClipsResolvedTurnStop,
    SpeechHeard,
    TurnOpened,
    TurnResolved,
    Words,
)
from hands.voice.utterance import Audible
from hands.voice.voices import SaidInTTS
from hands.voice.wakeword import HEY_HANDS, Word

if TYPE_CHECKING:
    from hands.voice.microphone import GatedAudioTransport


@dataclass(frozen=True)
class VoiceConfig:
    """Everything that varies between two runs of the pipeline."""

    llm: ClaudeCodeBackend
    voice: voicechoice.Chosen
    # How the model comes across, in the user's words; None is hands' own.
    personality: str | None = None
    # What the desk listens for in wake word mode.
    wake: Word = HEY_HANDS
    # The audio devices the desk hears and speaks on.
    devices: Choices = field(default_factory=Choices)


class Audio(Protocol):
    def input(self) -> FrameProcessor: ...
    def output(self) -> RoutedSpeaker: ...


class DeskActivity(BaseObserver):
    """Watch desk clips at their owner and desk replies as they pass through the speaker."""

    def __init__(self, stt: FrameProcessor, output: FrameProcessor, mini: MiniPlayer) -> None:
        super().__init__()
        self._stt = stt
        self._output = output
        self._mini = mini

    @override
    async def on_push_frame(self, data: FramePushed) -> None:
        self.pushed(data.source, data.frame)

    def pushed(self, source: FrameProcessor, frame: Frame) -> None:
        if source is self._output:
            # [LAW:no-ambient-temporal-coupling] The model can be done while the speaker
            # is still making the first sentence. Only locally routed audio reveals the player.
            match frame:
                case conversation.ReplyStarted(reply_to="desk", turn_id=turn_id):
                    self._mini.rendering(turn_id)
                case LLMFullResponseEndFrame() | InterruptionFrame():
                    self._mini.rendering(None)
                case _:
                    pass
            return
        if source is not self._stt or not isinstance(
            frame, (TurnOpened, SpeechHeard, ClipSent, ClipDiscarded, Words, TurnResolved)
        ):
            return
        if frame.clip.reply_to != "desk":
            return
        number = frame.clip.number
        match frame:
            case TurnOpened():
                self._mini.opened(number)
            case SpeechHeard():
                self._mini.heard(number)
            case ClipSent():
                self._mini.released(number)
            case ClipDiscarded():
                self._mini.released(number)
                self._mini.resolved(number)
            case Words(text=text):
                self._mini.heard(number, text)
            case TurnResolved():
                self._mini.resolved(number)


class _SupervisedObserver(BaseObserver):
    """Report a failed frame-push callback and keep taking frames until the pipeline stops."""

    def __init__(self, observer: BaseObserver, report: Callable[[Exception], None]) -> None:
        super().__init__()
        self._observer = observer
        self._report = report
        self._failed = False

    @override
    async def on_push_frame(self, data: FramePushed) -> None:
        # [LAW:no-silent-failure] Pipecat keeps feeding an observer's queue even if its callback kills the consumer.
        # Report the failure once and let the consumer drain while Hands shuts the pipeline down.
        if self._failed:
            return
        try:
            await self._observer.on_push_frame(data)
        except Exception as error:
            self._failed = True
            failure = RuntimeError(f"{type(self._observer).__name__} failed while observing {type(data.frame).__name__}")
            failure.__cause__ = error
            self._report(failure)


@dataclass(frozen=True)
class BuiltVoice[T: Audio]:
    """The assembled pipeline plus the handles its edges need: floor control, the audio devices, the phone, the three stages that report failures (the clip owner for the user's words, the model's stage, pocket-tts), and the two sides of the conversation."""

    worker: PipelineWorker
    floor_control: FloorControl
    audio: T
    phone: Phone
    stt: ClipOwner
    llm: FrameProcessor
    # Where every line of hands' enters ahead of the TTS (`Player.lines`).
    lines: Lines
    tts: SaidInTTS
    user_turns: conversation.UserTurns
    assistant_turns: conversation.AssistantTurns


type Voice = BuiltVoice[GatedAudioTransport]


def build_voice(
    clock: Clock,
    config: VoiceConfig,
    llm: FrameProcessor,
    floor_control: FloorControl,
    player: Player,
    floor: Floor,
    prompt: Callable[[], Awaitable[str | None]],
    clips: Path,
    record: Record,
    *,
    observer_failed: Callable[[Exception], None],
    session_opened: Callable[[ClientCall, SessionRef, str], None] | None = None,
    mini: MiniPlayer | None = None,
) -> Voice:
    """Wire mic, push-to-talk, the clip owner with Whisper transcribing and the streaming recognizer and the recorder
    listening, the model's stage, pocket-tts, speakers, and the phone beside the mic and speakers; each clip the recorder
    hears is kept under `clips`, in a directory of this build's own."""
    from pipecat.transports.local.audio import LocalAudioTransportParams

    from hands.voice import streaming
    from hands.voice.microphone import GatedAudioTransport
    from hands.voice.whisper import Whisper

    def desk(phone: Phone) -> GatedAudioTransport:
        transport = GatedAudioTransport(
            clock,
            LocalAudioTransportParams(audio_in_enabled=True, audio_out_enabled=True),
            floor_control,
            phone,
            record,
            EchoCanceller,
            choices=config.devices,
        )
        if mini is not None:
            transport.output().on_desk_sentence = mini.sentence
            transport.output().on_desk_quiet = mini.quiet
        return transport

    def hear(phone: Phone) -> ClipOwner:
        # Whisper says what each clip sent held; the streaming recognizer hears each clip's words while it is open, each with
        # who said it, on a line of its own that its models' fetch and load hold up alone. The recorder keeps each clip in a
        # directory of the run's own, named by when the voice was built: a clip's number is the run's.
        recorder = Recorder(clock, clips, clock.wall().strftime("%Y-%m-%dT%H-%M-%SZ"), record)
        whisper = Whisper(clock=clock, prompt=prompt, record=record)
        listeners = (streaming.StreamingRecognizer(clock, streaming.fetched, record), recorder)
        return ClipOwner(clock, phone.recognizer(whisper), listeners, record)

    return _assemble(
        clock, config, llm, floor_control, player, floor, record, desk, hear, session_opened, observer_failed, mini
    )


def build_remote_voice(
    clock: Clock, config: VoiceConfig, llm: FrameProcessor, floor_control: FloorControl, player: Player,
    floor: Floor, transcriber: Transcriber, clips: Path, record: Record, *,
    observer_failed: Callable[[Exception], None],
    session_opened: Callable[[ClientCall, SessionRef, str], None] | None = None,
) -> BuiltVoice[RemoteAudio]:
    def hear(phone: Phone) -> ClipOwner:
        recorder = Recorder(clock, clips, clock.wall().strftime("%Y-%m-%dT%H-%M-%SZ"), record)
        return ClipOwner(clock, phone.recognizer(transcriber), (recorder,), record)

    return _assemble(
        clock, config, llm, floor_control, player, floor, record,
        lambda phone: RemoteAudio(clock, floor_control, phone, record), hear, session_opened, observer_failed,
    )


def _assemble[T: Audio](
    clock: Clock, config: VoiceConfig, llm: FrameProcessor, floor_control: FloorControl,
    player: Player, floor: Floor, record: Record, audio: Callable[[Phone], T], hear: Callable[[Phone], ClipOwner],
    session_opened: Callable[[ClientCall, SessionRef, str], None] | None,
    observer_failed: Callable[[Exception], None],
    mini: MiniPlayer | None = None,
) -> BuiltVoice[T]:
    # [LAW:one-source-of-truth] the gate is the only voice activity signal:
    # it mutes the microphone at the transport, and the clip owner reads it off
    # each frame to push the VAD frames the turn strategies act on, so the user
    # aggregator runs no VAD of its own. The turn opens on the press, and cuts
    # hands off there or, where the voice pressed it, once a person is heard in it
    # (`hands.voice.turnstart`); it closes on the release, which is final, so
    # there is no wait for the user to "say more".
    params = PipelineParams(enable_metrics=True)
    # [LAW:one-source-of-truth] the phone's audio is at the pipeline's own rates, as the desk's devices are opened at.
    phone = Phone(
        clock,
        floor_control,
        audio_in_sample_rate=params.audio_in_sample_rate,
        audio_out_sample_rate=params.audio_out_sample_rate,
        record=record,
        speaking=lambda: transport.output().hands_speaking,
        session_opened=session_opened,
    )
    transport = audio(phone)
    # [LAW:nothing-unseen] PocketTTS loads its model as it is made: a load of its own, as every model's is, and made before
    # the streaming pair starts its load on a thread of its own, so neither load's growth is the other's.
    with loads.loading(clock, "tts.loaded", record):
        annotate(voice=str(config.voice))
        # [LAW:single-enforcer] the service's own filter is the one every utterance meets (`voices.hands_tts`).
        tts = voices.hands_tts(clock, config.voice, phone)
    stt = hear(phone)
    start = TriggerTurnStart(clock, record)
    turns = UserTurnStrategies(
        start=[start],
        stop=[ClipsResolvedTurnStop()],
    )
    user_aggregator, assistant_aggregator = conversation.turns(
        # [LAW:single-enforcer] the gate's clips alone end a user turn. Pipecat's aggregator also ends one itself after
        # this long with no speech and no transcript, which a slow or queued transcription outlasts: the turn would end
        # empty and the clip's words go out with the next one. The clip owner resolves every clip it opens, heard or not
        # or failed, and fails one it cannot transcribe within a minute or as long as it ran, so every turn ends.
        LLMUserAggregatorParams(user_turn_strategies=turns, user_turn_stop_timeout=math.inf),
    )
    interrupting(start, user_aggregator)

    # The floor ahead of the user aggregator, so what hands tells of the sessions waits out the user's turn before either the
    # user aggregator or the model's stage takes it, and follows the user's words when given back.
    # What the player says again enters just ahead of the speaker, and it reads what is played off the speaker's pushes.
    # Right behind the output transport, which passes a marker on only once what was said ahead of it has played.
    output = transport.output()
    pipeline = Pipeline(
        [
            transport.input(),
            stt,
            floor,
            user_aggregator,
            llm,
            player.lines,
            tts,
            output,
            Markers(),
            assistant_aggregator,
        ]
    )
    # The phone is told each milestone of every turn, as the latency log is, and each line of the transcript, and passes
    # them to the page of the call that is up.
    observers: list[BaseObserver] = [
        LatencyObserver(clock, stt, phone.tell, output),
        TranscriptObserver(stt, output, phone.tell),
        player.watching(tts, output),
        Audible(clock, output),
    ]
    if mini is not None:
        observers.append(DeskActivity(stt, output, mini))
    worker = PipelineWorker(
        pipeline,
        params=params,
        # [LAW:carrying-cost] Hands uses its own phone protocol. Pipecat's RTVI observer retains every frame ID,
        # including idle microphone frames, for the worker's lifetime.
        enable_rtvi=False,
        observers=[_SupervisedObserver(observer, observer_failed) for observer in observers],
        idle_timeout_secs=None,
    )
    return BuiltVoice(
        worker=worker,
        floor_control=floor_control,
        audio=transport,
        phone=phone,
        stt=stt,
        llm=llm,
        lines=player.lines,
        tts=tts,
        user_turns=user_aggregator,
        assistant_turns=assistant_aggregator,
    )
