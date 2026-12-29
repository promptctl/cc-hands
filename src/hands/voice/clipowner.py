"""The clip owner: it cuts the microphone's audio into clips where the gate cut them, numbers each, and gives every model
the same samples of it, in the order they were captured; it passes on what the models heard, in clip order.

Every gate write reaches the owner in-band, as a `hands.voice.floorcontrol.GateWritten` frame ahead of the audio frames captured
under it. A clip opens at the first frame captured while the gate has a turn open, and ends at the write that records
the turn's end; nothing else bounds a clip, and no turn waits on a later frame to end. As a clip opens, the owner pushes
`TurnOpened`; as it ends, `ClipSent` or `ClipDiscarded`, each naming its clip. A turn the gate ended with no frame
captured while it was open is pushed as `TurnUnheard`, so every turn the gate ends is either a clip or unheard. Words
the user typed are a clip of their own, numbered with the gate's and taken as they came. Each listener
(`hands.voice.clips.Listener`) hears every clip the gate opens as it is spoken; the transcriber is given each clip the gate
sent, whole, once it ends, and its words, or why it had none, go on in the order the clips ended, followed by the clip's
`TurnResolved`.

[LAW:one-source-of-truth] the owner alone says where a clip is and what audio it is made of: no model keeps a clip's
bounds of its own, so no two can disagree about them.
"""

import asyncio
import contextlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import override

from pipecat.frames.frames import CancelFrame, EndFrame, ErrorFrame, Frame, InputAudioRawFrame, StartFrame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.transcriptions.language import Language

from hands.clock import Clock, Scheduled
from hands.core.place import ClientCall
from hands.sessions.audit import Levels, Record
from hands.sessions.wide import Begun, Fact, annotate, begun, continuing, ended, since, unit
from hands.voice.clips import (
    LANGUAGE,
    RATE,
    Clip,
    Fate,
    Hearing,
    Hearings,
    Listener,
    Recording,
    Sound,
    Transcriber,
    voices,
)
from hands.voice.floorcontrol import Gate, GatedAudio, GateWritten
from hands.voice.processortask import task_of
from hands.voice.trigger import turn_start
from hands.voice.turnstop import (
    ClipDiscarded,
    ClipSent,
    GateTurnOpened,
    SpeechHeard,
    TurnFailed,
    TurnOpened,
    TurnResolved,
    TurnUnheard,
    Typed,
    Words,
)
from hands.voice.voiceturn import TurnId

# What every clip is said in, as Pipecat names it.
_LANGUAGE = Language(LANGUAGE)

# The least time between releasing a clip and giving up on its transcription. Whisper hears a clip of a few seconds in
# about a third of a second, so a minute is a transcription that is not coming back; see `_transcribing_seconds` for a long one.
TRANSCRIBING_SECONDS = 60.0

# The longest a listener's hearing may take, from when the listener returned it, so a hearing that waits behind a slow one
# is given what is left of its own. The streaming recognizer hears 20 ms of a clip open in about 8 ms, so a minute is a
# hearing that is not coming back.
HEARING_SECONDS = 60.0


def _transcribing_seconds(length: float) -> float:
    """The longest a clip `length` seconds long may wait for its words: a minute, or the clip's own length.

    Ten minutes of speech took 17 s on this Mac, so a model still running after as long as the clip
    took to say is not coming back; a bound that did not grow with the clip would fail a long one whole on a busier Mac,
    which is a turn lost to its length (promptctl-voice-je8.d20)."""
    return max(TRANSCRIBING_SECONDS, length)


@dataclass(frozen=True)
class _OpenClip:
    """The gate's open clip, and the gate's turn it belongs to."""

    clip: Clip
    turn: TurnId


@dataclass
class _Spoken:
    """A clip of the gate's as it ended. Its levels outlive its audio so the event can still be recorded in clip order."""

    clip: Clip
    turn: TurnId
    fate: Fate
    began: Begun
    seconds: float
    audio: Sound | Levels
    expiry: Scheduled | None = None

    @property
    def deadline(self) -> float:
        return self.began.began + _transcribing_seconds(self.seconds)

    def take_audio(self) -> Sound | None:
        """Leave only the levels when the resolver claims this clip or its time to wait in line runs out."""
        if self.expiry is not None:
            self.expiry.cancel()
            self.expiry = None
        if isinstance(self.audio, Sound):
            sound = self.audio
            self.audio = sound.levels
            return sound
        return None

    def forget_audio(self) -> None:
        _ = self.take_audio()


@dataclass(frozen=True)
class _Written:
    """A typed clip, its words, and when it was taken."""

    clip: Clip
    text: str
    began: Begun


@dataclass(frozen=True)
class _Lanes:
    """The tasks the owner runs off the audio path, made as the pipeline starts: what pushes, what resolves, and one
    hearing lane for each listener."""

    pushing: "asyncio.Task[None]"
    resolving: "asyncio.Task[None]"
    hearing: "tuple[asyncio.Task[None], ...]"


@dataclass(frozen=True)
class _Unstarted:
    """No lane runs: the pipeline has not started, or has stopped."""


def _facts(ending: "_Spoken | _Written") -> dict[str, Fact]:
    """The facts the `clip` event records however a clip ends: its number and opener, and for a spoken clip its turn,
    outcome, duration and levels."""
    match ending:
        case _Written(clip=clip):
            return {"clip": clip.number, "opener": clip.opener}
        case _Spoken(clip=clip, turn=turn, fate=fate, seconds=seconds, audio=audio):
            return {
                "clip": clip.number,
                "opener": clip.opener,
                "turn": turn,
                "fate": fate,
                "seconds": round(seconds, 3),
                "levels": audio.levels if isinstance(audio, Sound) else audio,
            }


class ClipOwner(FrameProcessor):
    """The pipeline's voice activity detector, the owner of every clip's audio, and the one place the user's words enter
    the pipeline.

    [LAW:no-ambient-temporal-coupling] everything the owner says off the audio path goes out through one queue and one
    task that pushes it: a listener's words for the clip open are checked against it and queued in one step, with nothing
    awaited between, so they can never land behind that clip's `TurnResolved`, which is queued only after it ended.
    """

    def __init__(self, clock: Clock, transcriber: Transcriber, listeners: Sequence[Listener], record: Record) -> None:
        super().__init__()  # (Pipecat's **kwargs is untyped)
        self._clock = clock
        self._transcriber = transcriber
        self._listeners = tuple(listeners)
        self._record = record
        # The latest gate write the owner has handled, which every frame since was captured under; before the first, the
        # gate every floor control starts at. It is the floor control's own gate, whole, because its stream is consumed once, from its
        # first write on (`FloorControl.frames`).
        self._gate = Gate()
        self._recording = Recording()
        # How many clips have opened, the gate's and those typed; and the gate's open clip, from the first frame captured
        # while the gate has a turn open until the write that records that turn's end.
        self._clips = 0
        self._open: _OpenClip | None = None
        # What is to be pushed, oldest first; the clips ended and not yet resolved; and each listener's hearings, with the
        # clip open as it returned them and when it did. None ends a queue, as the pipeline ends.
        self._out: asyncio.Queue[Frame | None] = asyncio.Queue()
        # The clips that barged in while they were open, until each is resolved: their close has no barge-in to wait for.
        self._barged_in = set[Clip]()
        self._ended: asyncio.Queue[_Spoken | _Written | None] = asyncio.Queue()
        self._hearings: tuple[asyncio.Queue[tuple[Clip, Hearing, Begun]], ...] = tuple(
            asyncio.Queue() for _ in self._listeners
        )
        self._lanes: _Lanes | _Unstarted = _Unstarted()

    @override
    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        match frame:
            case StartFrame():
                await self.push_frame(frame, direction)
                self._lanes = _Lanes(
                    task_of(self, self._push(), "the clip owner's pushes"),
                    task_of(self, self._resolve(), "the clips' resolution"),
                    tuple(
                        task_of(self, self._hear(listener, hearings), f"{listener.name}'s hearings")
                        for listener, hearings in zip(self._listeners, self._hearings, strict=True)
                    ),
                )
            case EndFrame():
                # As Pipecat's segmented transcription stops: every clip ended is resolved, and pushed, before the
                # pipeline ends.
                await self._drained()
                await self._stop()
                await self.push_frame(frame, direction)
            case CancelFrame():
                await self._stop()
                await self.push_frame(frame, direction)
            case Typed(text=text, call=call):
                # Consumed here, not forwarded: the typed clip goes on in its place.
                await self._typed(text, call)
            case GateWritten(gate=gate):
                # Consumed here, not forwarded: the clip frames it produces go on in its place.
                await self._gate_written(gate)
            case GatedAudio():
                await self._captured(frame)
                await self.push_frame(frame, direction)
            case InputAudioRawFrame():
                # [LAW:parse-dont-validate] every frame a clip is cut from is a `GatedAudio`, framed under the gate by
                # the gated microphone.
                raise TypeError(
                    f"{type(frame).__name__} is not the gated microphone's, which makes every frame a clip is cut from"
                )
            case _:
                await self.push_frame(frame, direction)

    def holds_hands(self) -> bool:
        """Whether hands' voice may be in what a clip opened now would keep from before it opened."""
        return bool(voices(self._recording.sound))

    def _stamp(self) -> str:
        """The time a transcript is stamped with, in the form pipecat's own stamps take."""
        return self._clock.wall().isoformat(timespec="milliseconds")

    @override
    async def cleanup(self) -> None:
        await self._stop()
        await super().cleanup()

    async def _drained(self) -> None:
        """Every clip ended resolved, and everything said pushed."""
        match self._lanes:
            case _Lanes(pushing=pushing, resolving=resolving):
                await self._ended.put(None)
                await resolving
                await self._out.put(None)
                await pushing
            case _Unstarted():
                pass

    async def _stop(self) -> None:
        """End the lanes, which Pipecat leaves to the processor that made them. A clip still open, a clip still to be
        resolved, and a hearing still to run each record their event as cancelled."""
        match self._open:
            case _OpenClip(clip=clip, turn=turn):
                # [LAW:nothing-unseen] a clip the gate never ended is still one event: cancelled, with no `fate`.
                self._open = None
                ended(
                    "clip",
                    self._record,
                    begun(self._clock),
                    asyncio.CancelledError(),
                    clip=clip.number,
                    opener=clip.opener,
                    turn=turn,
                )
            case None:
                pass
        match self._lanes:
            case _Lanes(pushing=pushing, resolving=resolving, hearing=hearing):
                self._lanes = _Unstarted()
                for lane in (resolving, *hearing, pushing):
                    await self.cancel_task(lane)  # (untyped in Pipecat)
            case _Unstarted():
                pass
        while not self._ended.empty():
            match self._ended.get_nowait():
                case _Spoken() | _Written() as ending:
                    if isinstance(ending, _Spoken):
                        ending.forget_audio()
                    ended("clip", self._record, ending.began, asyncio.CancelledError(), **_facts(ending))
                case None:
                    pass
        for listener, hearings in zip(self._listeners, self._hearings, strict=True):
            while not hearings.empty():
                clip, _, began = hearings.get_nowait()
                ended(
                    "hearing", self._record, began, asyncio.CancelledError(), listener=listener.name, clip=clip.number
                )

    async def _typed(self, text: str, call: ClientCall | None) -> None:
        """A clip that opens and ends at once, and is resolved in line behind the clips ended ahead of it, as one the gate
        sent would be: it joins a turn a clip of the gate's has open, and leaves the gate's clip and its audio as they were."""
        self._clips += 1
        clip = Clip(self._clips, "typed", call)
        await self.push_frame(TurnOpened(clip=clip))
        await self.push_frame(ClipSent(clip=clip))
        await self._ended.put(_Written(clip, text, begun(self._clock)))

    async def _gate_written(self, gate: Gate) -> None:
        """Handle a gate write: end each turn it ended since the previous write, and reset the pre-roll buffer where the
        write says.

        [LAW:no-ambient-temporal-coupling] a turn ends as the gate's record of ended turns grows, never when a
        microphone next sends: the open clip ends here, over the audio captured before this write, and nothing waits on
        a later frame."""
        for number, fate in enumerate(gate.ended[len(self._gate.ended) :], start=len(self._gate.ended)):
            turn = TurnId(number)
            match self._open:
                case _OpenClip() as clip if clip.turn == turn:
                    await self._end(clip, fate)
                case None:
                    # [LAW:nothing-unseen] a turn with no frame captured while it was open had no clip; it is still one
                    # event, with its outcome, and is pushed as `TurnUnheard`, so nothing waits on it.
                    ended("turn.unheard", self._record, begun(self._clock), None, turn=turn, fate=fate)
                    await self.push_frame(TurnUnheard(turn=turn))
                case _OpenClip(turn=open_turn):
                    # [LAW:no-silent-failure] the gate ends its turns in order and a clip belongs to the turn open as it
                    # opened, so an end that passes the open clip by contradicts the record: it fails, never filed unheard.
                    raise RuntimeError(f"the gate ended turn {turn} while the open clip was turn {open_turn}'s")
        # The pre-roll is what the active input captured since the gate was last up: a turn belongs to one input, a
        # clip's audio begins at its press, a press that turned out to be a Shift chord belongs to no turn, and nothing
        # captured while the gate was up belongs to any clip. From listening to arming, or back, the desk's last second is
        # kept: it holds the turn's first words.
        if gate.place != self._gate.place or "up" in (self._gate.state, gate.state):
            self._recording.clear()
        self._gate = gate

    async def _captured(self, frame: GatedAudio) -> None:
        if (frame.sample_rate, frame.num_channels) != (RATE, 1):
            raise ValueError(
                f"a frame came as {frame.num_channels} channel(s) at {frame.sample_rate} Hz; every clip is mono at {RATE} Hz"
            )
        match self._gate.turn_open, self._open:
            case True, None:
                self._clips += 1
                call = self._gate.phone_call if self._gate.place == "phone" else None
                clip = Clip(self._clips, self._gate.opened, call)
                self._open = _OpenClip(clip, self._gate.turn)
                await self.push_frame(GateTurnOpened(clip=clip, turn=self._gate.turn))
                # What the press heard while arming, or the second the desk heard while listening, is the clip's start.
                before = self._recording.sound
                self._tell(clip, lambda listener: listener.opened(clip, before))
            case _:
                pass
        sound = Sound(frame.audio, frame.capture, frame.reference)
        # [LAW:no-ambient-temporal-coupling] a press is heard as speech from the start: nothing it hears is trimmed while
        # LONG_PRESS_SECONDS runs, however long.
        self._recording.add(sound, gathering=self._gate.state in ("arming", "down"))
        match self._open:
            case _OpenClip(clip=clip):
                self._tell(clip, lambda listener: listener.heard(sound))
            case None:
                pass

    def _tell(self, clip: Clip, told: Callable[[Listener], Hearings]) -> None:
        """Tell every listener of `clip`, in turn: each hearing it returns goes on its lane, beginning now."""
        for listener, hearings in zip(self._listeners, self._hearings, strict=True):
            # A hearing is a trace of its own, part of no unit the audio path is in, so its lane can always run it.
            with continuing(None):
                for hearing in self._told(listener, clip, told):
                    hearings.put_nowait((clip, hearing, begun(self._clock)))

    def _told(self, listener: Listener, clip: Clip, told: Callable[[Listener], Hearings]) -> Hearings:
        """The hearings `listener` returned as it was told of `clip`.

        [LAW:no-silent-failure] a listener that raises is a failed `hearing` event of its own, with what raised, and no
        hearings: it breaks only itself, never the clip, which every other listener and the transcriber still hear."""
        try:
            return told(listener)
        except Exception as error:
            ended("hearing", self._record, begun(self._clock), error, listener=listener.name, clip=clip.number)
            return ()

    async def _end(self, ending: _OpenClip, fate: Fate) -> None:
        """The clip open ends: every listener is told, and it goes in line to be resolved, transcribed where it was sent."""
        clip, sound = ending.clip, self._recording.sound
        # [LAW:no-ambient-temporal-coupling] closed before anything is awaited: words a hearing returns while the clip's
        # end is pushed find it closed, and cut nothing off.
        self._open = None
        self._recording.clear()
        self._tell(clip, lambda listener: listener.ended(clip, fate, sound))
        match fate:
            case "sent":
                await self.push_frame(ClipSent(clip=clip))
            case "dropped":
                await self.push_frame(ClipDiscarded(clip=clip))
        spoken = _Spoken(clip, ending.turn, fate, begun(self._clock), sound.seconds, sound)
        # [LAW:no-ambient-temporal-coupling] A long decode can hold the resolver past a later clip's deadline. Free
        # that clip's PCM at its own deadline, while letting the resolver say what happened in clip order.
        spoken.expiry = self._clock.call_at(spoken.deadline, spoken.forget_audio)
        self._ended.put_nowait(spoken)

    def _clear(self, clip: Clip, first: float) -> bool:
        """Whether speech first heard `first` seconds into `clip` cut hands off.

        [LAW:single-enforcer] the one barge-in while a clip is open, checked and queued in one step, with nothing awaited between.
        Speech heard once the clip closed cuts nothing off, so a late hearing never barges in on the turn after it, and the clip's close
        says what it held."""
        match self._open:
            case _OpenClip(clip=held) if held == clip:
                self._out.put_nowait(SpeechHeard(clip=clip, first=first))
                self._barged_in.add(clip)
                return True
            case _:
                return False

    async def _push(self) -> None:
        """Push what the owner said off the audio path, in the order it said it, until told the pipeline ends."""
        while (frame := await self._out.get()) is not None:
            match frame:
                case ErrorFrame():
                    await self.push_error_frame(frame)
                case _:
                    await self.push_frame(frame)

    async def _resolve(self) -> None:
        """Resolve each clip in the order it ended, until told the pipeline ends."""
        while (ending := await self._ended.get()) is not None:
            await self._resolved(ending)

    async def _resolved(self, ending: _Spoken | _Written) -> None:
        """Queue what a clip came to and its `TurnResolved`, and tell it as the `clip` event, however it ends."""
        facts: dict[str, Fact] = {}
        try:
            match ending:
                case _Written(text=text):
                    self._out.put_nowait(Words(text, "", self._stamp(), _LANGUAGE, clip=ending.clip))
                    facts["transcript"] = "words"
                case _Spoken(clip=clip, fate=fate):
                    match fate:
                        case "dropped":
                            ending.forget_audio()
                        case "sent":
                            transcription = await self._transcribed(ending, facts)
                            # The barge-in lands ahead of the words it came with, as one while the clip was open would have.
                            match self._closing(clip, transcription):
                                case None:
                                    pass
                                case first:
                                    # [LAW:nothing-unseen] the clip's event says it barged in at its close, as `hearing` says one that barged in while open.
                                    facts["barge_in"] = "at close"
                                    self._out.put_nowait(SpeechHeard(clip=clip, first=first))
                            for each in transcription:
                                self._out.put_nowait(each)
            # [LAW:dataflow-not-control-flow] heard, heard nothing, failed, or thrown away, the owner is done with the clip.
            self._barged_in.discard(ending.clip)
            self._out.put_nowait(
                TurnResolved(clip=ending.clip, sent=isinstance(ending, _Written) or ending.fate == "sent")
            )
        except asyncio.CancelledError as cancelled:
            ended("clip", self._record, ending.began, cancelled, **_facts(ending), **facts)
            raise
        ended("clip", self._record, ending.began, None, **_facts(ending), **facts)

    def _closing(self, clip: Clip, transcription: tuple[Words, ...]) -> float | None:
        """When the speaker who cuts hands off as `clip` closes was first heard, None for no barge-in: a turn the voice
        opened barges in here where it did not while the clip was open, on the words the transcriber heard in it, which
        are a person's, heard from its opening. A clip the user's hand opened barged in as it opened, and one that barged
        in while it was open has none left to make."""
        match turn_start(clip.opener), clip in self._barged_in, transcription:
            case "on a person", False, (Words(), *_):
                return 0.0
            case _:
                return None

    async def _transcribed(self, ending: _Spoken, facts: dict[str, Fact]) -> tuple[Words, ...]:
        """What a sent clip's transcription came to: its words, to be pushed, and on its event, why it had none, an error
        queued where it failed.

        [LAW:no-silent-failure] a transcription that never returns would hold its turn open for ever, since nothing but the
        owner resolving its clips ends one: it fails instead. A model that is running cannot be stopped, so the next
        clip's transcription waits behind it on the model's own thread, inside its own bound."""
        clip, sound = ending.clip, ending.take_audio()
        seconds = _transcribing_seconds(ending.seconds)
        bound = self._clock.timeout(ending.deadline - self._clock.now())
        started = False
        try:
            if sound is None:
                raise TimeoutError
            async with bound:
                started = True
                said = await self._transcriber.transcribed(clip, sound)
        except Exception as error:
            # [LAW:no-silent-failure] a failed transcription is heard: the pipeline says an ErrorFrame from here aloud.
            if not started:
                why = f"still waiting to start after {seconds:g} s"
            elif bound.expired():
                why = f"nothing after {seconds:g} s"
            else:
                why = f"{type(error).__name__}: {error}"
            self._out.put_nowait(
                TurnFailed(
                    error=f"Clip {clip.number} could not be transcribed: {why}",
                    exception=error,
                    reply_to=clip.reply_to,
                    clip=clip,
                )
            )
            facts["transcript"] = "failed"
            return ()
        match said:
            case None:
                # Not said, only logged: a clip with no words asks nothing, and a muted microphone's every clip has none.
                facts["transcript"] = "none"
                return ()
            case words:
                facts["transcript"] = "words"
                return (Words(words, "", self._stamp(), _LANGUAGE, clip=clip),)

    async def _hear(self, listener: Listener, hearings: "asyncio.Queue[tuple[Clip, Hearing, Begun]]") -> None:
        """Run one listener's hearings in the order it returned them, each as one `hearing` event."""
        while True:
            clip, hearing, began = await hearings.get()
            # [LAW:no-silent-failure] said already, on its `hearing` event, failed with what raised: the lane hears on.
            with contextlib.suppress(Exception):
                await self._heard(listener, clip, hearing, began)

    async def _heard(self, listener: Listener, clip: Clip, hearing: Hearing, began: Begun) -> None:
        """One hearing, bounded, and what came of it: a speaker who says words in the clip still open cuts hands off."""
        # [LAW:nothing-unseen] the listener puts what its model made of the audio on this event, from inside the hearing;
        # its duration runs from when the listener returned it, and queued_ms is how much of that it waited in line.
        with continuing(None), unit("hearing", self._record, began):
            annotate(listener=listener.name, clip=clip.number, queued_ms=since(self._clock, began.began))
            # What is left of its own bound: one that waited all of it out in line is timed out unstarted, as the clock's
            # timeouts refuse a block entered once its deadline has come.
            bound = self._clock.timeout(began.began + HEARING_SECONDS - self._clock.now())
            try:
                async with bound:
                    heard = await hearing()
            except TimeoutError as error:
                # [LAW:one-source-of-truth] its bound running out is said one way, run or not: queued_ms tells which.
                if bound.expired():
                    raise TimeoutError(f"nothing after {HEARING_SECONDS:g} s") from error
                raise
            annotate(heard="nothing" if heard.words is None else "words")
            # A speaker a listener hears say words barges in while their clip is still open. Heard once it has closed, they
            # cut nothing off, and the clip's close says what it held.
            match heard.barge_in_at:
                case None:
                    annotate(barge_in=False)
                case first:
                    annotate(barge_in=self._clear(clip, first))
