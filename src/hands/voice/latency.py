"""Voice-to-voice latency from the release of the clip that asked for a reply to its first token and audio."""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import override
from weakref import WeakKeyDictionary

from loguru import logger
from pipecat.frames.frames import BotStoppedSpeakingFrame, Frame, InterruptionFrame, TTSAudioRawFrame
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.processors.frame_processor import FrameProcessor

from hands.clock import Clock
from hands.core.place import ReplyTo
from hands.voice import turnstop
from hands.voice.clips import Clip, Synthesis
from hands.voice.conversation import ReplyText
from hands.voice.milestone import ClipDiscarded, ClipMilestone, ClipOpened, ClipReleased, Milestone, Told, TurnUnopened
from hands.voice.synthesis import Ended, SpeakingIn
from hands.voice.turnstop import ClipSent, GateTurnOpened, TurnFailed, TurnOpened, TurnResolved, Words


@dataclass
class Window:
    released: float
    milestones: set[Milestone] = field(default_factory=set)


@dataclass
class _Input:
    """A caller's clips still being taken together. Silence in one does not discard another clip's words."""

    open: set[Clip] = field(default_factory=set)
    last_release: Clip | None = None
    said: bool = False
    failed: bool = False


class LatencyObserver(BaseObserver):
    def __init__(
        self,
        clock: Clock,
        clips: FrameProcessor,
        told: Callable[[Told, ReplyTo | None], None],
        output: FrameProcessor | None = None,
    ) -> None:
        super().__init__()
        self._clock = clock
        self._clips = clips
        self._output = output
        self._told = told
        self._inputs: dict[ReplyTo, _Input] = {}
        # [LAW:no-ambient-temporal-coupling] the queued question or reply holds its clip alive; its timing
        # outlives a newer release and disappears when the last consumer lets the clip go.
        self._windows: WeakKeyDictionary[Clip, Window] = WeakKeyDictionary()
        self._sentence: Synthesis | None = None
        self._sounding = False

    @override
    async def on_push_frame(self, data: FramePushed) -> None:
        self.pushed(data.source, data.frame)

    def pushed(self, source: FrameProcessor, frame: Frame) -> None:
        if source is self._clips:
            match frame:
                case TurnOpened(clip=clip):
                    self._inputs.setdefault(clip.reply_to, _Input()).open.add(clip)
                    if isinstance(frame, GateTurnOpened):
                        self._told(ClipOpened(clip, frame.turn), clip.reply_to)
                case turnstop.ClipDiscarded(clip=clip):
                    self._told(ClipDiscarded(clip), clip.reply_to)
                case turnstop.TurnUnheard(turn=turn):
                    self._told(TurnUnopened(turn), None)
                case ClipSent(clip=clip):
                    self._inputs[clip.reply_to].last_release = clip
                    self._windows[clip] = Window(self._clock.now())
                    self._told(ClipReleased(clip), clip.reply_to)
                case Words(clip=clip):
                    self._inputs[clip.reply_to].said = True
                    self._take(clip, "transcript")
                case TurnFailed(clip=Clip() as clip) if frame.turn_id is None:
                    self._inputs[clip.reply_to].failed = True
                case TurnResolved(clip=clip):
                    taking = self._inputs[clip.reply_to]
                    taking.open.remove(clip)
                    if not taking.open:
                        del self._inputs[clip.reply_to]
                        if not taking.said and taking.last_release is not None:
                            self._take(taking.last_release, "failed" if taking.failed else "no words")
                case _:
                    pass

        match frame:
            case ReplyText(clip=Clip() as clip):
                self._take(clip, "first LLM token")
            case TurnFailed(clip=Clip() as clip) if frame.turn_id is not None:
                self._take(clip, "failed")
            case SpeakingIn(synthesis=synthesis) if source is self._output:
                self._sentence = synthesis
            case TTSAudioRawFrame() if source is self._output and self._sentence is not None:
                # Pipecat lets this chunk past the output only after its write succeeded.
                if self._sentence.clip is not None:
                    self._take(self._sentence.clip, "first audio")
                elif not self._sounding:
                    logger.info("latency: first audio, answering no user turn")
                self._sounding = True
                self._sentence = None
            case Ended() if source is self._output:
                self._sentence = None
            case InterruptionFrame() | BotStoppedSpeakingFrame() if source is self._output:
                self._sentence = None
                self._sounding = False
            case _:
                pass

    def _take(self, clip: Clip, milestone: Milestone) -> None:
        window = self._windows.get(clip)
        if window is None or milestone in window.milestones or window.milestones.intersection(("no words", "failed")):
            return
        window.milestones.add(milestone)
        elapsed = self._clock.now() - window.released
        logger.info(f"latency: {milestone} {elapsed * 1000:.0f} ms after the clip's end")
        self._told(ClipMilestone(clip, milestone), clip.reply_to)
