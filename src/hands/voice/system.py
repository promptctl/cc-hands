"""The system channel: what hands says about itself, from a template, with no model in the way.

A failure of the model is spoken without the model, and a failure of speech is posted to the
screen instead. A fact that neither took is logged as an error by the notifier, the path that needs neither.
"""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime
from typing import ClassVar

from loguru import logger
from pipecat.frames.frames import ErrorFrame, Frame
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.utils.errors import ErrorCategory

from hands.clock import Clock
from hands.core.place import ClientCall, ReplyTo
from hands.core.playback import hands_says
from hands.core.runningon import FoundOn, LaunchedOn, NoReport, RunningOn
from hands.core.spoken import counted
from hands.core.stopfailure import LOGIN_EXPIRED_SAID, LoginExpired, StopFailed
from hands.core.wire import Seconds, UsageLimitReached
from hands.sessions.audit import Announced, Record
from hands.sessions.model_facts import (
    ModelActedUntold,
    ModelFact,
    ModelFailed,
    ModelFault,
    ModelReplyEmpty,
    ModelUnanswered,
    ModelUnreachable,
)
from hands.sessions.wide import begun, ended
from hands.voice.devicechoice import Devices, HeardOn, Instead, Missing, Off, PlayedOn
from hands.voice.floorcontrol import Move
from hands.voice.listening import WakeUnavailable
from hands.voice.pipeline import BuiltVoice, Voice
from hands.voice.player import Lines, line_frame
from hands.voice.pushtotalk import MAX_SPEECH_SECONDS
from hands.voice.remoteaudio import RemoteAudio
from hands.voice.turnstop import TurnFailed


@dataclass(frozen=True)
class Started:
    """The pipeline is running on these devices, with the brain on the model its start found; after_crash when the run
    before this one ended without being stopped."""

    after_crash: bool
    running_on: FoundOn
    devices: Devices | None


@dataclass(frozen=True)
class TranscriptionFailed:
    pass


@dataclass(frozen=True)
class NoMicrophone:
    """A turn was opened, and there is no microphone to hear it."""


@dataclass(frozen=True)
class MicrophoneOff:
    """A turn was opened, and config.toml gives the microphone no device."""


@dataclass(frozen=True)
class TurnTimedOut:
    """A turn was open `MAX_SPEECH_SECONDS`, and was sent as it stood: the microphone closed on it, push-to-talk perhaps
    still down and the user still talking."""


@dataclass(frozen=True)
class AudioMoved:
    """Where config.toml puts the streams changed, a default moved or a device it names came or went, and the
    transport was reopened on these."""

    devices: Devices


# [LAW:one-source-of-truth] every fact of the model's, and those of hands' own voice.
SystemFact = ModelFact | Started | TranscriptionFailed | NoMicrophone | MicrophoneOff | TurnTimedOut | AudioMoved | WakeUnavailable


def system_text(fact: SystemFact, *, guided: bool = False) -> str:
    match fact:
        case Started(after_crash=after_crash, running_on=running_on, devices=devices):
            up = _up(after_crash, running_on)
            if devices is None:
                return f"{up}, ready for remote clients."
            return f"{up}{_started_hearing(devices.input)}{_started_playing(devices.output)}."
        case ModelUnreachable():
            return "The language model is unreachable."
        case ModelFailed(category=category):
            return f"The language model failed: {category.value.replace('_', ' ')}."
        case LoginExpired() if guided:
            return "Your Claude sign-in expired. Open Hands in Applications to sign in again. I won’t repeat that request."
        case LoginExpired():
            # [LAW:one-source-of-truth] in hands' words, never Claude Code's, whose text names its own /login.
            return f"{_sentence(LOGIN_EXPIRED_SAID)}."
        case StopFailed(message=str() as message):
            return f"The brain failed: {message.removesuffix('.')}."
        case StopFailed(kind=str() as kind):
            return f"The brain failed: {kind.replace('_', ' ')}."
        case StopFailed():
            return "The brain failed, and Claude Code did not say why."
        case ModelReplyEmpty():
            return "The language model sent back nothing."
        case ModelUnanswered():
            return "The language model gave no answer to that turn."
        case ModelActedUntold():
            return "The language model did not say how that went."
        case UsageLimitReached() as limit:
            return f"The language model's usage limit is reached{_until(limit.returns)}."
        case TranscriptionFailed():
            return "Speech recognition failed for that turn."
        case NoMicrophone():
            return "There is no microphone, so hands cannot hear you."
        case MicrophoneOff():
            return "The microphone is off in config.toml, so hands cannot hear you."
        case TurnTimedOut():
            return f"That turn ran {MAX_SPEECH_SECONDS / 60:.0f} minutes, so hands sent it and stopped recording."
        case AudioMoved(devices=Devices(input=heard, output=played)):
            return _moved(heard, played)
        case WakeUnavailable() as unavailable:
            return unavailable.readback


def _moved(heard: HeardOn, played: PlayedOn) -> str:
    """What a move of the devices says."""
    match heard:
        case None | Missing() | Off():
            # [LAW:no-silent-failure] said on whatever speaker is left, since nothing will be heard until a microphone is back.
            return f"{_deaf(heard)} {_sentence(_playing(played))}."
        case str() | Instead():
            return f"Audio moved: {_hearing(heard)}, {_playing(played)}."


def _sentence(text: str) -> str:
    return text[:1].upper() + text[1:]


def _up(after_crash: bool, running_on: FoundOn) -> str:
    """What a start says of the model the brain runs on, and of the context it has used."""
    match running_on:
        case RunningOn(model=model, context_used=used):
            up = f"hands is back on {model} after a crash" if after_crash else f"hands is up on {model}"
            return f"{up}, {_context_used(used)}"
        case LaunchedOn(model=model, no_report=no_report):
            # [LAW:no-silent-failure] a model Claude Code never said it runs on is said as only the one it was launched on,
            # and why.
            up = "hands is back after a crash" if after_crash else "hands is up"
            return f"{up}, launched on {model}, though {_no_report(no_report)}"


def _no_report(no_report: NoReport) -> str:
    match no_report:
        case "unparsed":
            return "what Claude Code said it runs on could not be read"
        case "late":
            return "Claude Code had not said what it runs on as hands started"


def _context_used(used: int | None) -> str:
    """What a start says of the context used, after the model: the count Claude Code reported, zero included, and no
    other."""
    match used:
        case int():
            return f"with {counted(used, 'token')} of context used"
        case None:
            return "its context used not known"


def _started_hearing(heard: HeardOn) -> str:
    """What a start says of the microphone, after "hands is up": nothing where it is on the device it was chosen on."""
    match heard:
        case None:
            return ", but there is no microphone, so it cannot hear you"
        case Missing(missing=missing):
            return f", but {missing} is missing and there is no other microphone, so it cannot hear you"
        case Off():
            return ", but the microphone is off in config.toml, so it cannot hear you"
        case Instead():
            return f", {_hearing(heard)}"
        case str():
            return ""


def _started_playing(played: PlayedOn) -> str:
    """What a start says of the speaker, after what it says of the microphone: nothing where it is on the device it was chosen on."""
    match played:
        case str():
            return ""
        case Instead() | Off():
            return f", {_playing(played)}"


def _deaf(heard: Missing | Off | None) -> str:
    """What a move of the devices says of a microphone with no device to open."""
    match heard:
        case None:
            return "No microphone: hands cannot hear you."
        case Missing(missing=missing):
            return f"No microphone: {missing} is missing, so hands cannot hear you."
        case Off():
            return "The microphone is off in config.toml, so hands cannot hear you."


def _hearing(heard: str | Instead) -> str:
    match heard:
        case str():
            return f"listening on {heard}"
        case Instead(missing=missing, device=device):
            return f"listening on {device} in place of the missing {missing}"


def _playing(played: PlayedOn) -> str:
    match played:
        case str():
            return f"speaking on {played}"
        case Instead(missing=missing, device=device):
            return f"speaking on {device} in place of the missing {missing}"
        case Off():
            return "the speaker is off in config.toml"


def _fault(fact: SystemFact) -> str:
    """What recurs of a fact, which `SystemChannel._claim` keys its window on: the sentence it is said as, but for a
    StopFailed the sentence of its kind alone. The text Claude Code showed is from outside, and can differ every time
    the same failure happens; the kind is one of the closed set its hook names."""
    match fact:
        case StopFailed(kind=kind):
            return system_text(StopFailed(kind, None))
        case _:
            return system_text(fact)


@dataclass(frozen=True)
class Say:
    fact: SystemFact
    reply_to: ReplyTo | None = None
    turn_id: str | None = None


@dataclass(frozen=True)
class Post:
    """For the screen: speech is what failed.

    `fault` is what recurs and `error` is what varies. Pipecat's own text for a silent utterance carries a fresh
    context id every time — `TTS context {uuid} completed with no audio`, pushed without costing the service its
    usability — so the sentence is never twice the same and cannot be what a burst is measured by. The fault it
    reports can, and this whole type reports one fault.
    """

    error: str
    fault: ClassVar[str] = "hands cannot speak"

    @property
    def text(self) -> str:
        return f"{self.fault}: {self.error}"


@dataclass(frozen=True)
class Unrouted:
    """An error from a processor the channel has no sentence for; it is logged."""

    source: str
    error: str


Alarm = Say | Post | Unrouted


def alarm(error: ErrorFrame, *, stt: FrameProcessor, llm: FrameProcessor, tts: FrameProcessor) -> Alarm:
    """What the user is told about a pipeline error, decided by the processor that raised it."""
    reply_to, turn = (error.reply_to, error.turn_id) if isinstance(error, TurnFailed) else (None, None)
    match error.processor:
        case None:
            # Pipecat leaves it unset when nothing named the processor; it must not pass for a stage that is absent.
            return Unrouted("no processor", error.error)
        case processor if processor is tts:
            return Post(error.error)
        case processor if processor is llm:
            return Say(model_fact(error), reply_to, turn)
        case processor if processor is stt:
            return Say(TranscriptionFailed(), reply_to, turn)
        case processor:
            return Unrouted(str(processor), error.error)


def model_fact(error: ErrorFrame) -> ModelFact:
    # The brain's stage says what failed a turn as a ModelFault, read off the wire; a turn it could not hand the brain at
    # all carries no fact of its own.
    match error.exception:
        case ModelFault(fact=fact):
            return fact
        case _:
            return ModelFailed(error.category or ErrorCategory.UNKNOWN)


def _until(returns: Seconds | None) -> str:
    """When access comes back, in the listener's own time, for the end of a sentence."""
    match returns:
        case None:
            return ""
        case _:
            local = datetime.fromtimestamp(returns).astimezone()
            return f", until {local:%B} {local.day} at {local:%-I:%M %p}"


# Posts to the screen. True when the screen took it, so nothing is recorded as given that was not given.
Notify = Callable[[str], Awaitable[bool]]

THROTTLE_SECONDS = 10.0
"""How long a fault stays said, counted from the last time it was said and not from its last occurrence.

A fault that recurs recurs in bursts: push-to-talk held down on 2026-09-22 queued hundreds of empty turns whose reports
then went out every 0.43 s for as long as they drained, which is not a loud failure but a jammed one, because nothing
else could have been heard while it ran. Ten seconds is twenty-odd times slower than that cadence and still
answers a user who pressed push-to-talk again. It is a span of silence rather than "until something else was said"
because in the case this exists for — no microphone, a model that is down — nothing else ever is.
"""


class SystemChannel:
    """Says each fact through text-to-speech alone, and posts it to the screen when speech cannot.

    It says a burst once: a sentence is not said again until `THROTTLE_SECONDS` have passed since it last was, because
    is the one channel that reports the daemon's own faults and a fault that recurs recurs in bursts. What a burst
    costs is the repeats: the first is said and audited, the rest inside its window are dropped — and `Announced` is written
    where the sentence was taken: handed to a working TTS, or accepted by the screen, never where it was refused.
    """

    def __init__(
        self,
        tts: FrameProcessor,
        lines: Lines,
        notify: Notify | None,
        record: Record,
        clock: Clock,
        throttle: float = THROTTLE_SECONDS,
        *,
        guided: bool = False,
    ) -> None:
        self._guided = guided
        self._tts = tts
        # [LAW:single-enforcer] where every line of hands' enters ahead of the TTS, so the player knows whose it is.
        self._lines = lines
        self._notify = notify
        self._record = record
        self._clock = clock
        self._throttle = throttle
        # When each sentence last reached the user, so the rest of its burst is not said again.
        self._said: dict[tuple[str, ReplyTo | None], float] = {}

    async def say(self, fact: SystemFact, reply_to: ReplyTo | None = None, turn_id: str | None = None) -> None:
        text = system_text(fact, guided=self._guided)
        if not self._claim(_fault(fact), reply_to):
            # Said and audited once already inside this window; the terminal is not where it is read again.
            return
        if self._notify is None and reply_to in (None, "desk"):
            if isinstance(fact, Started):
                logger.info(text)
            else:
                logger.error(text)
            return
        if self._tts.is_usable:
            # [LAW:effects-at-boundaries] queued just ahead of the TTS, past the model, because this channel reports the model's own failures;
            # kept out of the replies the audit log records too, where it would read as a reply the model gave.
            line = line_frame(hands_says(text), append_to_context=False, reply_to=reply_to)
            line.turn_id = turn_id
            await self._lines.queue_frame(line)
            self._record(Announced(text, "speech"))
        elif isinstance(reply_to, ClientCall):
            ended(
                "client.reply",
                self._record,
                begun(self._clock),
                None,
                "speech is unavailable",
                client=reply_to,
                turn=turn_id,
            )
        elif self._notify is not None and await self._notify(f"hands cannot speak, so: {text}"):
            self._record(Announced(text, "screen"))

    def _claim(self, fault: str, reply_to: ReplyTo | None = None) -> bool:
        """True when this fault may be said now, taking its window as it answers.

        The fault is what recurs, and it comes from a closed set by construction — a fact's `_fault`, or `Post.fault`
        — never text from outside. Keyed on a sentence carrying a
        Pipecat error verbatim, this window would be taken again by every occurrence and would never once close.

        How often hands tries to reach the user and what the user was given are two different facts, kept apart:
        the window is taken here at the decision, with no await between the asking and the taking, while
        `Announced` is written below by whichever delivery actually took the sentence. Both halves matter.
        Pipecat dispatches each pipeline error on its own task, so a dead TTS raising once per queued frame puts
        hundreds of these in flight together and a window taken on the way out is one that none of them sees; and
        a screen with no GUI session to post into refuses every time, which must still cost only one attempt.
        """
        now = self._clock.now()
        # A fault older than its window can no longer keep anything quiet, so the map holds only those inside one.
        self._said = {said: at for said, at in self._said.items() if now - at < self._throttle}
        key = fault, reply_to
        if key in self._said:
            return False
        self._said[key] = now
        return True

    async def sound(self, alarm: Alarm) -> None:
        match alarm:
            case Say(fact=fact, reply_to=reply_to, turn_id=turn_id):
                await self.say(fact, reply_to, turn_id)
            case Post() as post:
                logger.error(post.text)
                # [LAW:single-enforcer] the same window `say` takes: a TTS that fails fails once per frame it
                # was handed, and hundreds of notifications fill the screen exactly as hundreds filled the ear.
                if self._notify is not None and self._claim(post.fault) and await self._notify(post.text):
                    self._record(Announced(post.text, "screen"))
            case Unrouted(source=source, error=error):
                # [LAW:no-silent-failure] no sentence fits, so the log carries it.
                logger.error(f"{source} failed: {error}")


def told(move: Move, devices: Devices) -> tuple[NoMicrophone | MicrophoneOff | TurnTimedOut, ...]:
    """What a move of the gate says aloud, beyond its tone: a press to talk, or the desk starting to listen, with no microphone, which no
    turn will answer since no frame reaches the clip owner, and a turn sent for being open too long, since the user may still be
    talking into a microphone that has closed; with no microphone it recorded nothing, and nobody was heard to be cut off."""
    match move, devices:
        case "start" | "listen", Devices(input=Off()):
            return (MicrophoneOff(),)
        case "start" | "listen", _ if devices.deaf:
            return (NoMicrophone(),)
        case "timeout", _ if devices.deaf:
            return ()
        case "timeout", _:
            return (TurnTimedOut(),)
        case _:
            return ()


def listen(voice: Voice | BuiltVoice[RemoteAudio], channel: SystemChannel, after_crash: bool, running_on: FoundOn) -> None:
    """Connect the pipeline's own reports to the channel: its start, on the model the brain runs on, and its errors."""

    @voice.worker.event_handler("on_pipeline_started")
    async def announce(_worker: PipelineWorker, _frame: Frame) -> None:
        # The devices are read once the pipeline has opened its streams on them.
        devices = None if isinstance(voice.audio, RemoteAudio) else voice.audio.devices
        await channel.say(Started(after_crash, running_on, devices))

    @voice.worker.event_handler("on_pipeline_error")
    async def failed(_worker: PipelineWorker, error: ErrorFrame) -> None:
        await channel.sound(alarm(error, stt=voice.stt, llm=voice.llm, tts=voice.tts))
