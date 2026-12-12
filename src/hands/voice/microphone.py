"""The Mac's own microphone and speakers, deciding what the pipeline hears at the moment sound is captured.

Two sounds must not reach the pipeline as the user's voice. The first is anything
captured while the gate is up. Pipecat's input filter decides that when the event
loop gets to a frame, tens of milliseconds after capture, so a press passes audio
recorded before it; the gate is read in the capture callback instead. The second is
the pipeline's own speech, which crosses the room from the speakers: an interruption
stops new audio reaching the speaker within a few milliseconds, but what was already
written still plays for about 185 ms (measured 2026-09-14, MacBook Pro speakers and
microphone), and Whisper made a word of it with nobody speaking. So everything the
speaker plays is given to the echo canceller (`hands.voice.echo`), and every buffer
the microphone captures is heard through it: the microphone stays open while the
speaker plays, and a press mid-reply keeps its first word.

Each side is on the device config.toml chooses for it (`hands.voice.devicechoice`): the system's default, one
device by name, or the default while that one is missing. When a device goes, a
headset unplugged, PortAudio says nothing: measured 2026-09-24 against an aggregate
device destroyed mid-stream, the microphone's callbacks simply stop and a write to
the speaker blocks for good. So the transport is reopened whole when where the sides should be changes, which it does
the moment the device under one disappears: macOS moves the defaults then, and a named device leaves the list.

The phone is the other place hands can be (`hands.voice.phone`). The gate says which: the pipeline hears only that
place's microphone, so the clip owner is handed one stream of frames, and the speaker plays to that place, so a reply goes
where the user is.
"""

import asyncio
import queue
import threading
from collections import defaultdict, deque
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import AbstractAsyncContextManager, aclosing
from dataclasses import dataclass
from datetime import timedelta
from functools import partial
from typing import Literal, Protocol, cast, overload, override

import pyaudio
from loguru import logger
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    CancelFrame,
    EndFrame,
    EndWorkerFrame,
    Frame,
    InterruptionFrame,
    OutputAudioRawFrame,
    StartFrame,
    TTSAudioRawFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor, FrameProcessorSetup
from pipecat.transports.base_input import BaseInputTransport
from pipecat.transports.base_output import BaseOutputTransport
from pipecat.transports.base_transport import BaseTransport
from pipecat.transports.local.audio import (
    LocalAudioInputTransport,
    LocalAudioOutputTransport,
    LocalAudioTransport,
    LocalAudioTransportParams,
)

from hands.clock import Clock
from hands.core.place import ClientCall, PlaybackReceipt, ReplyTo
from hands.fanout import Fanout
from hands.sessions.audit import Played, Record
from hands.sessions.wide import annotate, begun, count, unit
from hands.threads import SerialThread, off_loop, tell
from hands.voice import coreaudio
from hands.voice.clips import Playhead
from hands.voice.cues import Cue, sound
from hands.voice.devicechoice import (
    Auto,
    BuiltIns,
    Choice,
    Choices,
    Hardware,
    HeardOn,
    Instead,
    Missing,
    Named,
    Off,
    Placement,
    PlayedOn,
    built_in,
    hears_nothing,
    lost_microphone,
    placed,
)
from hands.voice.echo import COUNTS, SAMPLE_BYTES, Echo, frame_bytes, seconds
from hands.voice.floorcontrol import FloorControl, Framed
from hands.voice.handsvoice import HandsStartedSpeaking, HandsStoppedSpeaking, HandsVoice, Spoken
from hands.voice.phone import Phone
from hands.voice.portaudio import Channels, Lists, default_input, device_index, name_of
from hands.voice.processortask import task_of
from hands.voice.synthesis import Chunker, Chunking, Ended, Made, Piece, SpeakingIn, Syntheses, Synthesis, Taken
from hands.voice.turnstop import TurnOpened

Instant = float  # seconds on the clock's `now`

# The speaker stream's period: how much sound the device takes from the playout at each callback.
SPEAKER_PERIOD_SECS = 0.02

# How far written sound may run ahead of what the device takes. Every chunk reaches the playout through the event loop
# and the writer thread, so a stall longer than this is an underrun, and a reply broken by one every chunk is
# crunchy. A blocking stream with a 20 ms period kept 138 ms ahead on a MacBook's speakers (measured, 24 kHz mono),
# and played without underruns. The device's own latency comes after it.
WRITE_AHEAD_SECS = 0.14

# What a playout counts over its life: 10 ms frames the device took; of those, frames it took with nothing written,
# played as silence (underrun); and callbacks PortAudio flagged as underflowed, the device having played silence before them.
PLAYOUT_COUNTS = ("pulled", "underrun", "underflowed")

# How long each step of a reopen, letting go of a stream or starting PortAudio again, may take before the run gives up
# on reopening in place. Closing a microphone whose device is gone was measured at 2.7 to 3.7 s; a reopen that never
# finishes fails the run, which reads as down, and the next `hands run` opens on the new defaults.
REOPEN_DEADLINE = timedelta(seconds=10)

# The devices a microphone is opened on when none is named: every choice automatic.
NO_CHOICES = Choices()


class Stream(Protocol):
    """What is used of a PyAudio stream, which is untyped."""

    def start_stream(self) -> None: ...
    def stop_stream(self) -> None: ...
    def close(self) -> None: ...


class Playback(Stream, Protocol):
    """A stream the speaker writes to."""

    def write(self, audio: bytes, synthesis: Synthesis | None) -> None: ...
    def end(self, end: Ended) -> None: ...
    def counts(self) -> dict[str, int]: ...


Pull = Callable[[bytes | None, int, object, int], tuple[bytes, int]]


class Playout:
    """The speaker's stream, fed to the device from PortAudio's callback, which gives the echo canceller exactly the
    sound the device takes, silence included, on the device's clock.

    [LAW:one-source-of-truth] the canceller's reference is taken where the device takes it. Given to the canceller as it
    was written to a blocking stream instead, measured 2026-10-06 on MacBook Pro speakers and microphone, the reference
    moved 20 ms against its echo at the start of a reading after a silence, by where the first write fell between the
    device's buffers and the microphone's; the canceller met each move as a new delay to read, and let the reading's opening through.

    A write fills WRITE_AHEAD_SECS of waiting sound as the device makes room in it, as a blocking stream's write fills
    its buffer.
    """

    def __init__(
        self,
        opening: Callable[[Pull], Stream],
        echo: Echo,
        sample_rate: int,
        channels: int,
        failed: Callable[[Exception], None],
        report: Callable[[Taken], None],
    ) -> None:
        self._echo = echo
        self._rate = sample_rate
        self._channels = channels
        self._frame_bytes = frame_bytes(sample_rate, channels)
        self._ahead_bytes = round(sample_rate * WRITE_AHEAD_SECS) * channels * SAMPLE_BYTES
        self._failed = failed
        # Called on the device's thread with what each callback took of hands' speech.
        self._report = report
        # [LAW:no-shared-mutable-globals] written by the speaker's writer thread, taken by the device's callback, under
        # the one condition, which wakes a waiting write as the device takes sound and as the stream stops.
        self._waiting = bytearray()
        # [LAW:one-source-of-truth] whose what is waiting is, in order: how many bytes of it each run of one synthesis or
        # of none is, and the end of each synthesis behind its last byte.
        self._voiced: deque[tuple[int, Synthesis | None] | Ended] = deque()
        # The underrun, in seconds, and the callbacks PortAudio flagged underflowed, since the device last took any of hands'
        # speech.
        self._underrun = 0.0
        self._underflowed = 0
        # How many seconds of each synthesis not yet ended the device has taken; its callback alone touches it.
        self._into: defaultdict[Synthesis, float] = defaultdict(float)
        self._room = threading.Condition()
        self._stopped = False
        # [LAW:nothing-unseen] read onto the speaker's event as it is let go of; written by the device's callback alone.
        self._counts: dict[str, int] = dict.fromkeys(PLAYOUT_COUNTS, 0)
        self._stream = opening(self._pull)

    def write(self, audio: bytes, synthesis: Synthesis | None) -> None:
        """Queue sound behind what is waiting, as there is room for it, of `synthesis` or of none. A stopped stream refuses
        it, as PortAudio's does."""
        with self._room:
            while audio:
                self._room.wait_for(lambda: self._stopped or len(self._waiting) < self._ahead_bytes)
                if self._stopped:
                    raise OSError("the speaker stream is stopped")
                room = self._ahead_bytes - len(self._waiting)
                self._waiting += audio[:room]
                self._voiced.append((len(audio[:room]), synthesis))
                audio = audio[room:]

    def end(self, end: Ended) -> None:
        """Queue the end of a synthesis behind what is waiting: it comes out as its last byte is taken. Never waits, so a
        stopped stream takes it too, and lets go of it as it closes."""
        with self._room:
            self._voiced.append(end)

    def counts(self) -> dict[str, int]:
        """What the device has taken so far, by the names in PLAYOUT_COUNTS."""
        return dict(self._counts)

    def start_stream(self) -> None:
        self._stream.start_stream()

    def stop_stream(self) -> None:
        # [LAW:no-ambient-temporal-coupling] a write waiting on a device that is gone is released here, before PortAudio
        # is asked to stop it, which on such a device fails.
        with self._room:
            self._stopped = True
            self._room.notify_all()
        self._stream.stop_stream()

    def close(self) -> None:
        try:
            self._stream.close()
        finally:
            # [LAW:nothing-unseen] what never played is let go of here, and each synthesis in it still ends.
            with self._room:
                ends = tuple(end for end in self._voiced if isinstance(end, Ended))
                self._voiced.clear()
            if ends:
                self._report(Taken((), ends, 0.0, 0))

    def _pull(self, in_data: bytes | None, frame_count: int, time_info: object, status: int) -> tuple[bytes, int]:
        # [LAW:dataflow-not-control-flow] the device takes a whole buffer every time: what is waiting, then silence.
        size = frame_count * self._channels * SAMPLE_BYTES
        with self._room:
            taken = bytes(self._waiting[:size])
            del self._waiting[:size]
            pieces, ends = self._taken(len(taken))
            self._room.notify_all()
        output = taken + bytes(size - len(taken))
        try:
            self._echo.add_reference(output, self._rate, self._channels, self._playheads(pieces, ends))
            # [LAW:dataflow-not-control-flow] an underrun is before the sound it delays: the underrun and underflowed callbacks
            # since the device last took any of hands' speech are reported with the next of it taken, and a callback that takes
            # none of it, and lets out no end, reports nothing.
            self._underflowed += bool(status & pyaudio.paOutputUnderflow)
            if pieces or ends:
                self._report(Taken(pieces, ends, self._underrun, self._underflowed))
            if pieces:
                self._underrun, self._underflowed = 0.0, 0
            self._underrun += seconds(size - len(taken), self._rate, self._channels)
        except Exception as error:
            # [LAW:no-silent-failure] PyAudio would abort the stream and say so only on stderr, leaving hands mute.
            self._failed(error)
            return output, pyaudio.paAbort
        self._counts["pulled"] += size // self._frame_bytes
        self._counts["underrun"] += (size - len(taken)) // self._frame_bytes
        self._counts["underflowed"] += bool(status & pyaudio.paOutputUnderflow)
        return output, pyaudio.paContinue

    def _playheads(self, pieces: tuple[Piece, ...], ends: tuple[Ended, ...]) -> tuple[Playhead, ...]:
        """Each synthesis one callback took `pieces` of, where in it the first began, the ones that `ends` let go of."""
        playheads: dict[Synthesis, Playhead] = {}
        for synthesis, length in pieces:
            playheads.setdefault(synthesis, Playhead(synthesis, self._into[synthesis]))
            self._into[synthesis] += length
        for end in ends:
            self._into.pop(end.synthesis, None)
        return tuple(playheads.values())

    def _taken(self, taken: int) -> tuple[tuple[Piece, ...], tuple[Ended, ...]]:
        """Which syntheses the `taken` bytes just taken from what is waiting are of, let go of from its runs, and the ends
        of syntheses now behind every byte taken; under the condition."""
        runs: list[tuple[Synthesis | None, float]] = []
        ends: list[Ended] = []
        while self._voiced and (taken or isinstance(self._voiced[0], Ended)):
            match self._voiced.popleft():
                case Ended() as end:
                    ends.append(end)
                case (length, synthesis):
                    piece = min(length, taken)
                    runs.append((synthesis, seconds(piece, self._rate, self._channels)))
                    if length > piece:
                        self._voiced.appendleft((length - piece, synthesis))
                    taken -= piece
        return tuple((synthesis, length) for synthesis, length in runs if synthesis is not None), tuple(ends)


class NoInput:
    """The microphone's stream when the system has no input device, a null object: nothing to start, stop, or close.

    [LAW:dataflow-not-control-flow] the transport opens, starts, stops, and closes the microphone the same way with
    or without one; only this value differs.
    """

    def start_stream(self) -> None:
        pass

    def stop_stream(self) -> None:
        pass

    def close(self) -> None:
        pass


class NoOutput:
    """The speaker's stream when config.toml gives the speaker no device, a null object: what is written to it is dropped,
    at the pace a device would have taken it.

    [LAW:dataflow-not-control-flow] the speaker writes, starts, stops, and closes its stream the same way with or
    without a device; only this value differs. A write waits until no more than WRITE_AHEAD_SECS of what was written is
    yet to play, as a device's playout does, so the pipeline's hearing of its own speech, which the write paces, is the
    same with the speaker off. The wait is to a deadline, so the time a wait overshoots is not added to the next.
    """

    def __init__(self, clock: Clock, sample_rate: int, channels: int, report: Callable[[Taken], None]) -> None:
        self._clock = clock
        self._report = report
        self._rate = sample_rate
        self._channels = channels
        self._plays_until = clock.now()
        self._stopped = False
        self._stop = queue.SimpleQueue[None]()

    def write(self, audio: bytes, synthesis: Synthesis | None) -> None:
        """Take `audio`; a stopped stream refuses it, as PortAudio's does, and releases a write waiting out its time."""
        if self._stopped:
            raise OSError("the speaker stream is stopped")
        now = self._clock.now()
        self._plays_until = max(self._plays_until, now) + seconds(len(audio), self._rate, self._channels)
        try:
            self._clock.take(self._stop, max(0.0, self._plays_until - WRITE_AHEAD_SECS - now))
        except queue.Empty:
            return
        raise OSError("the speaker stream is stopped")

    def end(self, end: Ended) -> None:
        # Nothing written to it plays, so a synthesis ends as its end is written.
        self._report(Taken((), (end,), 0.0, 0))

    def counts(self) -> dict[str, int]:
        return dict.fromkeys(PLAYOUT_COUNTS, 0)

    def start_stream(self) -> None:
        pass

    def stop_stream(self) -> None:
        self._stopped = True
        self._stop.put(None)

    def close(self) -> None:
        pass


@dataclass(frozen=True)
class Output:
    """A speaker stream as opened, with the device it was opened on and the canceller told what it plays."""

    stream: Playback
    device: PlayedOn
    echo: Echo


@dataclass(frozen=True)
class Attached(Output):
    """A speaker stream as attached, with the writer of everything played on it.

    [LAW:one-source-of-truth] a stream and its writer are one value, so letting go of one ends the other whichever
    stream the speaker has attached by then.
    """

    writes: SerialThread


@dataclass(frozen=True)
class Input:
    """A microphone stream as opened, with its device, and the canceller its every buffer is heard through; a NoInput
    stream when there is no device to open."""

    stream: Stream
    device: HeardOn
    echo: Echo


class PortAudio(Lists, Protocol):
    """What is used of PyAudio itself, which is untyped: listing devices, and opening a stream on one."""

    def open(self, **settings: object) -> Stream: ...
    def get_format_from_width(self, width: int) -> int: ...


class Speaker(LocalAudioOutputTransport):
    """The local speaker, whose stream gives the echo canceller everything the device plays, and which hands the sound
    to the phone instead while hands is there."""

    def __init__(
        self,
        py_audio: pyaudio.PyAudio,
        params: LocalAudioTransportParams,
        floor_control: FloorControl,
        phone: Phone,
        echo: Echo,
        record: Record,
        clock: Clock,
        choice: Choice,
        deaf: Callable[[], bool],
    ) -> None:
        super().__init__(py_audio, params)
        self._floor_control = floor_control
        # Whether the desk has no microphone to hear an answer with, read as hands stops speaking.
        self._deaf = deaf
        self._phone = phone
        self._choice = choice
        # The canceller the first stream is opened with; each stream after it is opened with its own.
        self._echo = echo
        self._record = record
        self._clock = clock
        # When sound was last handed to the speaker, for the heartbeat; None before the first.
        self.sounded_at: Instant | None = None
        # What the attached stream was opened on; None until setup opens the first.
        self.opened: Attached | None = None
        # Set while a stream is attached; a write waits on it through a reopen.
        self._attached = asyncio.Event()
        # Who is speaking, as the frames passing out of the pipeline say: hands as its sender starts and stops, the user
        # as a turn opens and closes. `idle` is set while it is nobody, and a cue for silence waits on it.
        self._speaking: set[Literal["hands", "user"]] = set()
        self.idle = asyncio.Event()
        self.idle.set()
        # Hands' speech starting and stopping, told to each listener.
        self._spoken: Fanout[HandsVoice] = Fanout()
        # [LAW:one-source-of-truth] whose each byte of hands' speech is travels with it (`hands.voice.synthesis`): cut
        # into the sender's chunks at ingress, and at egress, the synthesis of the last `SpeakingIn` the sender wrote.
        self._chunker = Chunker()
        self._writing: Synthesis | None = None
        self._receipt: PlaybackReceipt | None = None
        self._delivered_to: Spoken = "undelivered"
        self.syntheses = Syntheses(record)

    @property
    def hands_speaking(self) -> bool:
        """Whether hands is speaking, between its sender's start and stop."""
        return "hands" in self._speaking

    def spoken(self) -> AbstractAsyncContextManager[AsyncIterator[HandsVoice]]:
        """Each time hands starts speaking, and stops, with where it spoke, as its sender says, from now on."""
        return self._spoken.subscribed()

    @override
    async def setup(self, setup: FrameProcessorSetup) -> None:
        # [LAW:one-source-of-truth] Pipecat's local setup is only the base's and an open; the open is open_stream's, so
        # the stream is opened one way at setup and at every reopen.
        await BaseOutputTransport.setup(self, setup)
        py_audio = cast(PortAudio, self._py_audio)
        self.attach(py_audio, self.open_stream(py_audio, self._echo))

    def open_stream(self, py_audio: PortAudio, echo: Echo) -> Output:
        """A new stream on the output config.toml chooses, not yet the speaker's. Blocking: PortAudio talks to the device."""

        def default() -> str:
            # [LAW:one-source-of-truth] the name is read from the same live PortAudio the stream is opened on, as it
            # opens; asked later, an instance that has since been ended answers "no device" whatever is plugged in.
            return name_of(py_audio.get_default_output_device_info())

        match _opening(self._choice, py_audio, "maxOutputChannels"):
            case Off():
                return Output(
                    NoOutput(self._clock, self.sample_rate, self._params.audio_out_channels, self._report), Off(), echo
                )
            case Found(index=index, name=name):
                return Output(self._playout(py_audio, echo, index), name, echo)
            case Absent(name=name):
                # Read before the stream opens, so a name that cannot be read leaves no stream open.
                instead = Instead(name, default())
                return Output(self._playout(py_audio, echo, None), instead, echo)
            case Auto():
                played = default()
                return Output(self._playout(py_audio, echo, None), played, echo)

    def _playout(self, py_audio: PortAudio, echo: Echo, index: int | None) -> Playout:
        return Playout(
            lambda pull: py_audio.open(
                format=py_audio.get_format_from_width(2),
                channels=self._params.audio_out_channels,
                rate=self.sample_rate,
                frames_per_buffer=round(self.sample_rate * SPEAKER_PERIOD_SECS),
                output=True,
                output_device_index=self._params.output_device_index if index is None else index,
                stream_callback=pull,
            ),
            echo,
            self.sample_rate,
            self._params.audio_out_channels,
            self._failed,
            self._report,
        )

    def attach(self, py_audio: PortAudio, opened: Output) -> None:
        self._py_audio = cast(pyaudio.PyAudio, py_audio)
        # [LAW:single-enforcer] every write to the stream goes through one thread, in place of Pipecat's executor, whose
        # thread the interpreter waits for at exit: a write blocked on a lost device would hold the process open.
        self.opened = Attached(opened.stream, opened.device, opened.echo, SerialThread("speaker writes"))
        self._out_stream = opened.stream
        # The new stream's underrun before hands' speech reaches it is the move, not an underrun of a synthesis.
        self.syntheses.moved()
        self._attached.set()

    def detach(self) -> Attached:
        """Take the stream away: a write from here on waits for the next one to be attached."""
        opened = self._held()
        assert opened is not None, "the speaker stream opens in setup"
        self._attached.clear()
        self._out_stream = None
        return opened

    def _held(self) -> Attached | None:
        # As for the microphone: `_out_stream` says a stream is attached; `opened` outlives a detach.
        return None if self._out_stream is None else self.opened

    async def let_go(self, opened: Attached) -> None:
        """Stop a detached stream, end its writer once the writes already given to it have run, then close it."""
        # [LAW:nothing-unseen] one event for each stream let go of, carrying what its device took over its life.
        with unit("speaker.let_go", self._record, begun(self._clock), PLAYOUT_COUNTS):
            annotate(device=opened.device)
            try:
                # [LAW:no-ambient-temporal-coupling] closing frees the stream, so it waits until no write is inside it.
                # Stopping is what releases a write blocked on a lost device, and every write handed over before the
                # detach has returned once the writer thread has ended.
                await off_loop(lambda: _letting_go(opened.stream.stop_stream), "stopping the speaker")
                await opened.writes.close()
                await off_loop(opened.stream.close, "closing the speaker")
            finally:
                count(**opened.stream.counts())

    def _report(self, taken: Taken) -> None:
        # On the device's thread, or the writer's: the syntheses are the loop's, and what the device took once the loop
        # has closed is let go of with the run.
        _ = tell(self.get_event_loop(), self.syntheses.took, taken)

    def _failed(self, error: Exception) -> None:
        # On the device's thread, as the microphone's capture fails on its own.
        _ended(self, "the speaker stopped: its playout failed", error)

    @override
    async def cleanup(self) -> None:
        # Pipecat's local cleanup stops and closes the stream on the loop, under a write that may still be running;
        # the stream is let go of here the one way a reopen does it, off the loop.
        try:
            await BaseOutputTransport.cleanup(self)
            await _let_go_at_cleanup(self._clock, self._held(), self.let_go, self._attached.clear)
        finally:
            # The closed stream's report was queued on the loop before its close returned, and has run: only the
            # syntheses no stream held are left.
            self.syntheses.close()

    @override
    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        # [LAW:single-enforcer] the ingress: hands' TTS audio reaches the sender as whole chunks of one synthesis each,
        # and each synthesis the speaker opens is ended here, once (`hands.voice.synthesis.Chunker`).
        chunking = Chunking(self.audio_chunk_size, self.sample_rate)
        match frame:
            case SpeakingIn(synthesis=synthesis):
                self.syntheses.opened(synthesis)
                passed = self._chunker.speaking_in(frame, chunking)
            case TTSAudioRawFrame():
                passed = self._chunker.heard(frame, chunking)
            case Made():
                passed = self._chunker.made(frame, chunking)
            case InterruptionFrame():
                # Pipecat's sender drops what it holds first; the end comes behind what of the synthesis still plays.
                await super().process_frame(frame, direction)
                passed = self._chunker.interrupted()
            case _:
                passed = [frame]
        for each in passed:
            await super().process_frame(each, direction)

    @override
    async def write_transport_frame(self, frame: Frame) -> None:
        # [LAW:no-ambient-temporal-coupling] the egress: the sender's audio task hands this each frame queued among the
        # audio, in order, after what is ahead of it has been written.
        match frame:
            case SpeakingIn(synthesis=synthesis, receipt=receipt):
                self._writing, self._receipt = synthesis, receipt
            case Ended() as end:
                if (
                    self._receipt is not None
                    and self._writing is end.synthesis
                    and isinstance(end.how, Made)
                    and end.how.made > 0
                    and end.how.failure is None
                ):
                    self._receipt.confirm()
                self._writing, self._receipt = None, None
                self._end(end)
            case _:
                pass
        await super().write_transport_frame(frame)

    def _end(self, end: Ended) -> None:
        # Never waits, so an interruption that cancels the sender's audio task cannot lose it. It goes where the bytes
        # before it went, behind them on the writer thread: the stream last attached, still let go of at a reopen until
        # its writer has closed, after which every byte that stream held is accounted for and nothing of it is to play.
        opened = cast(Attached, self.opened)
        match opened.writes.closed:
            case False:
                opened.writes.give(lambda: opened.stream.end(end))
            case True:
                self.syntheses.finished(end)

    @override
    async def push_frame(self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM) -> None:
        # [LAW:one-source-of-truth] the sender pushes both edges of hands' speech through here, an interruption stops it,
        # and the user's turn edges pass through on their way out.
        was = self.hands_speaking
        match frame:
            case BotStartedSpeakingFrame():
                self._speaking.add("hands")
            case BotStoppedSpeakingFrame():
                self._speaking.discard("hands")
            case TurnOpened():
                # The user is speaking from their turn's first clip, before it cuts anything off.
                self._speaking.add("user")
            case UserStoppedSpeakingFrame():
                self._speaking.discard("user")
            case _:
                pass
        if self._speaking:
            self.idle.clear()
        else:
            self.idle.set()
        # [LAW:one-source-of-truth] each edge of hands' speech is told as it moves who is speaking, once, though Pipecat
        # pushes each edge both ways. Follow-up listening belongs where the speech was delivered.
        match was, self.hands_speaking:
            case False, True:
                self._spoken.publish(HandsStartedSpeaking())
            case True, False:
                destination = self._delivered_to
                self._delivered_to = "undelivered"
                if destination == "desk" and self._deaf():
                    destination = "deaf desk"
                self._spoken.publish(HandsStoppedSpeaking(self._clock.now(), destination))
            case _:
                pass
        await super().push_frame(frame, direction)

    @override
    async def write_audio_frame(self, frame: OutputAudioRawFrame) -> bool:
        synthesis = self._of(frame)
        if synthesis is None or self._receipt is None:
            return await self._write_audio(frame, synthesis)
        # A receipt is restored only after the addressed output accepted this chunk. Losing even one is audible.
        receipt, self._receipt = self._receipt, None
        sent = await self._write_audio(frame, synthesis)
        if sent and self._writing is synthesis:
            self._receipt = receipt
        return sent

    async def _write_audio(self, frame: OutputAudioRawFrame, synthesis: Synthesis | None) -> bool:
        # [LAW:no-ambient-temporal-coupling] a queued reply still belongs to the desk or call that opened the turn.
        # Unsolicited room audio and the shared conversation page follow the floor.
        match synthesis:
            case Synthesis(reply_to=ClientCall() as destination):
                length = seconds(len(frame.audio), frame.sample_rate, frame.num_channels)
                if await self._phone.play_for(destination, frame.audio):
                    self._delivered_to = "phone"
                    self.syntheses.phoned(synthesis, length)
                    if any(frame.audio):
                        self.sounded_at = self._clock.now()
                    return True
                self._delivered_to = "undelivered"
                self.syntheses.undelivered(synthesis, length)
                return False
            case Synthesis(reply_to="desk"):
                return await self._write_here(frame, synthesis)
            case _:
                pass
        match self._floor_control.gate.place:
            case "phone":
                if frame.audio.count(0) != len(frame.audio):
                    self.sounded_at = self._clock.now()
                sent = await self._phone.play(frame.audio)
                if synthesis is not None:
                    duration = seconds(len(frame.audio), frame.sample_rate, frame.num_channels)
                    if sent:
                        self._delivered_to = "phone"
                        self.syntheses.phoned(synthesis, duration)
                    else:
                        self._delivered_to = "undelivered"
                        self.syntheses.undelivered(synthesis, duration)
                return sent
            case "desk":
                return await self._write_here(frame, synthesis)

    def _of(self, frame: OutputAudioRawFrame) -> Synthesis | None:
        """Whose `frame` is: the synthesis being written for a chunk of TTS audio, none for the silence and padding the
        transport writes of its own."""
        match frame:
            case TTSAudioRawFrame():
                return self._writing
            case _:
                return None

    async def _write_here(self, frame: OutputAudioRawFrame, synthesis: Synthesis | None) -> bool:
        # [LAW:dataflow-not-control-flow] every frame is written; one that comes while the transport reopens waits for
        # the new stream, so a reply carries on over the move instead of losing its middle.
        await self._attached.wait()
        opened = cast(Attached, self.opened)

        def write() -> None:
            # [LAW:no-ambient-temporal-coupling] on the writer thread, behind a turn's cue queued ahead of it. An
            # interruption cancels the await, but the chunk already handed to that thread plays out all the same.
            if frame.audio.count(0) != len(frame.audio):
                self.sounded_at = self._clock.now()
            opened.stream.write(frame.audio, synthesis)

        await opened.writes.run(write)
        if synthesis is not None:
            if isinstance(opened.device, Off):
                self._delivered_to = "undelivered"
                return False
            self._delivered_to = "desk"
        return True

    @overload
    def cue(self, cue: Cue, reply_to: None = None) -> Played: ...

    @overload
    def cue(self, cue: Cue, reply_to: ReplyTo | None = None) -> Played | asyncio.Future[bool]: ...

    def cue(self, cue: Cue, reply_to: ReplyTo | None = None) -> Played | asyncio.Future[bool]:
        """Hand a turn's cue to the stream attached now, ahead of the pipeline's next chunk, and not wait for it to play.

        [LAW:no-ambient-temporal-coupling] a turn's edge calls this, and the gate's next move never waits on the
        speaker, which a reopen holds for seconds. A cue belongs to the moment of its edge: with no stream attached
        there is nothing to play it on, and a tone that fails to play loses only the tone.

        It moves `sounded_at`, since it is sound given to the speaker, and the canceller is given it as the device plays
        it, like all the speaker's sound, so a word said over the tone that opens a turn reaches Whisper without the tone.
        """
        if isinstance(reply_to, ClientCall):
            written = self._phone.play_for(reply_to, sound(cue, self.sample_rate, 1))
            if written.done() and not written.result():
                return "undelivered"
            self.sounded_at = self._clock.now()
            return written
        place = "desk" if reply_to == "desk" else self._floor_control.gate.place
        match place, self._attached.is_set():
            case "phone", _:
                self.sounded_at = self._clock.now()
                # Not waited for, as a cue given to the desk's writer thread is not.
                self._phone.play(sound(cue, self.sample_rate, 1))
                return "phone"
            case "desk", False:
                logger.warning(f"no speaker is attached; the tone for {cue.line!r} is not played")
                return "unattached"
            case "desk", True:
                opened = cast(Attached, self.opened)
                audio = sound(cue, self.sample_rate, self._params.audio_out_channels)

                def write() -> None:
                    # A stream a reopen has stopped refuses the write; the writer thread says so and carries on.
                    self.sounded_at = self._clock.now()
                    opened.stream.write(audio, None)

                opened.writes.give(write)
                return "desk"


class GatedMicrophone(LocalAudioInputTransport):
    """The pipeline's audio input: the local microphone, through the echo canceller and silent while the gate is up, or
    the phone's microphone while hands is at the phone, delivered in order with the gate writes."""

    def __init__(
        self,
        py_audio: pyaudio.PyAudio,
        params: LocalAudioTransportParams,
        floor_control: FloorControl,
        echo: Echo,
        record: Record,
        clock: Clock,
        choice: Choice,
    ) -> None:
        # [LAW:parse-dont-validate] `_forward` pushes the gate's stream as it is, never through Pipecat's audio task, so a
        # param that configures that task is refused here rather than ignored.
        if params.audio_in_filter is not None or not params.audio_in_passthrough:
            raise ValueError("the gated microphone forwards the gate's stream unfiltered, and always passes it through")
        super().__init__(py_audio, params)
        self._clock = clock
        self._floor_control = floor_control
        self._choice = choice
        # The canceller the first stream is opened with; each stream after it is opened with its own.
        self._echo = echo
        self._record = record
        self._forwarding: asyncio.Task[None] | None = None
        # What the attached stream was opened on; None until setup opens the first.
        self.opened: Input | None = None
        # Who hears the desk whatever the gate says. [LAW:no-shared-mutable-globals] published to on the event loop
        # alone: the capture thread hands each buffer over to it.
        self._overheard: Fanout[bytes] = Fanout()

    @override
    async def setup(self, setup: FrameProcessorSetup) -> None:
        # As for the speaker: the base's setup, then the one way the stream is opened.
        await BaseInputTransport.setup(self, setup)
        py_audio = cast(PortAudio, self._py_audio)
        self.attach(py_audio, self.open_stream(py_audio, self._echo))

    def open_stream(self, py_audio: PortAudio, echo: Echo) -> Input:
        """A new stream on the input config.toml chooses, not yet the microphone's; a NoInput where there is no device
        to open. Blocking: PortAudio talks to the device."""
        match _opening(self._choice, py_audio, "maxInputChannels"):
            case Off():
                return Input(NoInput(), Off(), echo)
            case Found(index=index, name=name):
                return Input(self._open(py_audio, echo, index), name, echo)
            case Absent(name=name):
                return self._on_default(py_audio, echo, name)
            case Auto():
                return self._on_default(py_audio, echo, None)

    def _on_default(self, py_audio: PortAudio, echo: Echo, missing: str | None) -> Input:
        """A stream on the default input, in place of the device `missing` that config.toml names, if it names one."""
        match default_input(py_audio), missing:
            case None, None:
                return Input(NoInput(), None, echo)
            case None, str(missing):
                return Input(NoInput(), Missing(missing), echo)
            case str(heard), None:
                return Input(self._open(py_audio, echo, None), heard, echo)
            case str(heard), str(missing):
                return Input(self._open(py_audio, echo, None), Instead(missing, heard), echo)

    def _open(self, py_audio: PortAudio, echo: Echo, index: int | None) -> Stream:
        return py_audio.open(
            format=py_audio.get_format_from_width(2),
            channels=self._params.audio_in_channels,
            rate=self._sample_rate,
            frames_per_buffer=int(self._sample_rate / 100) * 2,  # 20 ms, as Pipecat opens it
            # [LAW:single-enforcer] a stream's buffers are heard through its own canceller alone: one still calling
            # back after a reopen has attached the next never touches the new one from a second thread.
            stream_callback=partial(self._captured, echo),
            input=True,
            input_device_index=self._params.input_device_index if index is None else index,
        )

    def attach(self, py_audio: PortAudio, opened: Input) -> None:
        self._py_audio = cast(pyaudio.PyAudio, py_audio)
        self.opened = opened
        self._in_stream = opened.stream

    def detach(self) -> Input:
        opened = self._held()
        assert opened is not None, "the microphone stream opens in setup"
        self._in_stream = None
        return opened

    def _held(self) -> Input | None:
        # Pipecat's start reads `_in_stream`, so it is what says a stream is attached; `opened` outlives a detach.
        return None if self._in_stream is None else self.opened

    async def let_go(self, opened: Input) -> None:
        """Stop and close a detached stream. Measured at 2.7 to 3.7 s when its device is gone."""

        def stop_and_close() -> None:
            _letting_go(opened.stream.stop_stream)
            opened.stream.close()

        # [LAW:nothing-unseen] one event for each stream let go of, carrying what its canceller did over its life.
        with unit("microphone.let_go", self._record, begun(self._clock), COUNTS):
            annotate(device=opened.device)
            try:
                await off_loop(stop_and_close, "closing the microphone")
            finally:
                count(**opened.echo.counts())

    def overheard(self) -> AbstractAsyncContextManager[AsyncIterator[bytes]]:
        """Every buffer the desk's microphone captures while open, heard through the echo canceller whatever the gate
        says, and silent while hands is at the phone: what a trigger listens to for when to open and close the turn."""
        return self._overheard.subscribed()

    @override
    async def start(self, frame: StartFrame) -> None:
        await super().start(frame)
        self._forwarding = task_of(self, self._forward(), "the pipeline's input")

    @override
    async def set_transport_ready(self, frame: StartFrame) -> None:
        # [LAW:single-enforcer] `_forward` is the pipeline's one audio input path, so Pipecat's audio task, which this
        # hook starts as the transport starts, is not started: no queue sits unfed beside the gate's stream for a later
        # change to push into. Pipecat's pause on a StopFrame would start one; hands sends no StopFrame.
        pass

    async def _forward(self) -> None:
        # [LAW:no-ambient-temporal-coupling] one path for both inputs' frames and the gate writes, in the order floor
        # control enqueued them. Not Pipecat's audio queue: a gate write is not audio and cannot join it. The gate's stream
        # is consumed once, here, from its first write on.
        try:
            async with aclosing(self._floor_control.frames()) as frames:
                async for frame in frames:
                    await self.push_frame(frame)
        except Exception as error:
            # [LAW:no-silent-failure] this is the only path into the pipeline from either input: if it ended quietly,
            # hands would keep running with no audio input and no turn would end. The pipeline is ended instead, and the
            # run with it.
            await _end(self, "the microphone stopped: its input could not be forwarded", error)

    async def _stop_forwarding(self) -> None:
        """Push nothing more, as Pipecat stops its own audio task: after the pipeline's end, no processor would receive
        it. Returns once the task has ended, so a stop and a cancel together each return only then.

        [LAW:no-ambient-temporal-coupling] runs ahead of Pipecat's own stop, cancel and cleanup, so nothing is pushed
        into a transport they have taken down."""
        match self._forwarding:
            case asyncio.Task() as forwarding:
                await self.cancel_task(forwarding)  # (untyped in Pipecat)
                self._forwarding = None
            case None:
                # Never started, or stopped already.
                pass

    @override
    async def stop(self, frame: EndFrame) -> None:
        await self._stop_forwarding()
        await super().stop(frame)

    @override
    async def cancel(self, frame: CancelFrame) -> None:
        await self._stop_forwarding()
        await super().cancel(frame)

    @override
    async def cleanup(self) -> None:
        await self._stop_forwarding()
        # As for the speaker: off the loop, where closing a microphone whose device is gone takes seconds.
        await BaseInputTransport.cleanup(self)
        await _let_go_at_cleanup(self._clock, self._held(), self.let_go, lambda: None)

    def _captured(
        self, echo: Echo, in_data: bytes, frame_count: int, time_info: object, status: int
    ) -> tuple[None, int]:
        # [LAW:no-ambient-temporal-coupling] decided on the audio thread, not when the event loop gets to the frame.
        # [LAW:dataflow-not-control-flow] every buffer goes through the canceller, whatever the gate says and at either place:
        # it keeps learning the room, and takes the speaker's sound in step with it.
        try:
            cancelled = echo.cancel(in_data, self._sample_rate, self._params.audio_in_channels)
            # [LAW:single-enforcer] the gate alone decides which input the pipeline and the wake-word trigger receive:
            # while hands is at the phone, no desk frame enters the pipeline, so its input is the phone's unbroken, and
            # the trigger receives silence of the same length, so sound in the room opens nothing.
            match self._floor_control.captured(
                "desk", cancelled.audio, in_data, cancelled.reference, self._sample_rate, self._params.audio_in_channels
            ):
                case Framed():
                    overheard = cancelled.audio
                case None:
                    overheard = bytes(len(cancelled.audio))
            # What the room said once the loop has closed is let go of with the run.
            _ = tell(self.get_event_loop(), self._overheard.publish, overheard)
        except Exception as error:
            # [LAW:no-silent-failure] PyAudio would abort the stream on a raise and say so only on stderr, leaving
            # hands running deaf; the pipeline is ended instead, and the run with it.
            _ended(self, "the microphone stopped: its capture failed", error)
            return None, pyaudio.paAbort
        return None, pyaudio.paContinue


async def _end(processor: FrameProcessor, stopped: str, error: Exception) -> None:
    """End the pipeline `processor` is in, for the run to end with it, saying which device `stopped` and why.

    [LAW:one-source-of-truth] the one ending of the speaker's and the microphone's, whose error and end say the same
    words."""
    await processor.push_error(stopped, exception=error, force_treat_as_permanent=True)  # (untyped in Pipecat)
    await processor.push_frame(EndWorkerFrame(reason=stopped), FrameDirection.UPSTREAM)


def _ended(processor: FrameProcessor, stopped: str, error: Exception) -> None:
    """From a device's thread: the pipeline `processor` is in, ended on the loop, as a task of the processor's own, which
    Pipecat holds and whose failure it says; where the loop has closed, the run has ended, and the failure is said here.

    [LAW:single-enforcer] the one hop a device's failure takes to the pipeline, the speaker's and the microphone's."""
    if not tell(processor.get_event_loop(), _ending, processor, stopped, error):
        # [LAW:no-silent-failure] nothing is left to end, but why the device stopped is still said, with its exception.
        logger.opt(exception=error).error(f"{stopped}, after its loop had closed")


def _ending(processor: FrameProcessor, stopped: str, error: Exception) -> asyncio.Task[None]:
    """The task, on the loop, that ends the pipeline: its coroutine is made where it runs, and none for a loop already
    closed."""
    return task_of(processor, _end(processor, stopped, error), "ending the pipeline")


@dataclass(frozen=True)
class Devices:
    """The devices the transport is on, by the names the system gives them."""

    input: HeardOn
    output: PlayedOn

    @property
    def deaf(self) -> bool:
        return hears_nothing(self.input)


class GatedAudioTransport(LocalAudioTransport):
    """`LocalAudioTransport` with the gated microphone and the speaker, joined by the echo canceller of the streams open."""

    def __init__(
        self,
        clock: Clock,
        params: LocalAudioTransportParams,
        floor_control: FloorControl,
        phone: Phone,
        record: Record,
        echo: Echo,
        next_echo: Callable[[], Echo],
        portaudio: Callable[[], PortAudio] = lambda: cast(PortAudio, pyaudio.PyAudio()),
        hardware: Callable[[], Hardware] = coreaudio.hardware,
        built_ins: BuiltIns = coreaudio.BUILT_INS,
        choices: Choices = NO_CHOICES,
    ) -> None:
        # [LAW:one-source-of-truth] where the streams are is read where PortAudio lists the devices, just before it
        # does, here and at every reopen; a change after the read is one the follower sees. Read any later, it would
        # miss an unplug during the models' loads between this and the pipeline's start.
        self._choices = choices
        self._hardware = hardware
        self._built_ins = built_ins
        self.opened_on = self.wanted()
        # [LAW:single-enforcer] PortAudio is started by the one factory, here and at every reopen. LocalAudioTransport's
        # own init would start an instance of its own, and while two are alive, ending one lists no devices again.
        BaseTransport.__init__(self)
        self._clock = clock
        self._params = params
        self._pyaudio = cast(pyaudio.PyAudio, portaudio())
        # [LAW:one-source-of-truth] one canceller for the streams opened together: what the speaker plays is what it
        # takes out of what the microphone hears. The first pair's is made before the transport, with its model's load
        # (`hands.voice.pipeline.build_voice`); a reopen opens the next pair with a new one, which learns the new
        # devices' room from nothing and holds none of the old one's sound.
        self._next_echo = next_echo
        self._speaker = Speaker(
            self._pyaudio, params, floor_control, phone, echo, record, clock, choices.output, lambda: self.deaf
        )
        self._microphone = GatedMicrophone(self._pyaudio, params, floor_control, echo, record, clock, choices.input)
        self._portaudio = portaudio

    @override
    def input(self) -> GatedMicrophone:
        return self._microphone

    @override
    def output(self) -> Speaker:
        return self._speaker

    def wanted(self) -> Placement:
        """Where config.toml puts the streams on the devices there are now. Blocking: CoreAudio is asked."""
        return placed(self._choices, self._hardware())

    def built_in(self) -> bool:
        """Whether the streams are open on the Mac's own microphone and speakers, which hear each other through the room.
        Blocking: CoreAudio is asked."""
        # [LAW:one-source-of-truth] the devices the streams opened on, by CoreAudio's ids for them, as the follower reads them.
        return built_in(self.opened_on, self._built_ins)

    async def reopen(self) -> Devices:
        """Close both streams and PortAudio itself, and open them again where config.toml puts them on the devices as they are now."""
        # [LAW:no-ambient-temporal-coupling] the order is the mechanism. Detached first, so a write that comes
        # meanwhile finds no stream rather than the lost one. The speaker is let go of before the microphone,
        # because stopping it is what releases a write blocked on a lost device, and the microphone whatever became
        # of the speaker: a stream detached is held by nothing else, so one not let go of here never is. PortAudio is
        # ended before it is started again, because it lists the devices only when it starts, and while one instance
        # lives a new one still sees the device that is gone. Every step that talks to a device runs off the loop,
        # inside a deadline of its own, so a device that hangs stops neither the heartbeat nor the run's own stop.
        speaker, microphone, ending = self._speaker.detach(), self._microphone.detach(), self._audio_now()
        try:
            async with self._clock.timeout(REOPEN_DEADLINE.total_seconds()):
                await self._speaker.let_go(speaker)
        finally:
            async with self._clock.timeout(REOPEN_DEADLINE.total_seconds()):
                await self._microphone.let_go(microphone)
        async with self._clock.timeout(REOPEN_DEADLINE.total_seconds()):
            started = await off_loop(lambda: self._start_again(ending), "starting PortAudio again")
        self.opened_on = started.placement
        # [LAW:one-source-of-truth] one PortAudio handle, shared by the transport and both sides; the ended one is dropped everywhere.
        self._pyaudio = cast(pyaudio.PyAudio, started.portaudio)
        self._speaker.attach(started.portaudio, started.speaker)
        self._microphone.attach(started.portaudio, started.microphone)
        # A write that timed out on the lost device cost the speaker its usability; the new device has it back.
        await self._speaker.set_usable(True)
        return self.devices

    @property
    def devices(self) -> Devices:
        """The devices the streams are open on, as each was named when it was opened."""
        match (self._microphone.opened, self._speaker.opened):
            case (Input(device=heard), Output(device=played)):
                return Devices(heard, played)
            case _:
                raise AssertionError("the devices are known once the pipeline has set up its streams")

    @property
    def deaf(self) -> bool:
        """Whether there is no device for the microphone to open, so a press to talk hears nothing; never before setup
        opens it."""
        # [LAW:one-source-of-truth] the device the spoken warning names, read where `devices` reads it.
        return self._heard(hears_nothing)

    @property
    def microphone_lost(self) -> bool:
        """Whether there is no device for the microphone to open, though config.toml does not say so; never before setup
        opens it. `deaf` is also so where config.toml turned the microphone off."""
        return self._heard(lost_microphone)

    def _heard(self, judged: Callable[[HeardOn], bool]) -> bool:
        match self._microphone.opened:
            case Input(device=heard):
                return judged(heard)
            case None:
                return False

    def _audio_now(self) -> PortAudio:
        return cast(PortAudio, self._pyaudio)

    def _start_again(self, ending: PortAudio) -> "_Started":
        # [LAW:no-silent-failure] the canceller is made first, its model's parts built: one that fails fails the reopen
        # before PortAudio is ended, with nothing started to be let go of.
        cancelling = self._next_echo()
        ending.terminate()
        placement = self.wanted()
        portaudio = self._portaudio()
        opened: list[Stream] = []
        try:
            speaker = self._speaker.open_stream(portaudio, cancelling)
            opened.append(speaker.stream)
            microphone = self._microphone.open_stream(portaudio, cancelling)
            opened.append(microphone.stream)
            speaker.stream.start_stream()
            microphone.stream.start_stream()
        except BaseException:
            # [LAW:no-ambient-temporal-coupling] PyAudio starts a callback stream as it opens it, so each stream opened
            # here calls back into the canceller; each is stopped and closed, and no let_go will reach any of them.
            for stream in opened:
                _letting_go(stream.stop_stream)
                stream.close()
            raise
        return _Started(placement, portaudio, speaker, microphone)


@dataclass(frozen=True)
class _Started:
    """PortAudio started again, with both streams open and running on it, not yet the sides'."""

    placement: Placement
    portaudio: PortAudio
    speaker: Output
    microphone: Input


def _letting_go(step: Callable[[], None]) -> None:
    try:
        step()
    except OSError as error:
        # A stream on a device that is gone refuses to stop cleanly; it is let go of all the same, and said.
        logger.warning(f"letting go of an audio stream whose device is gone: {error}")


async def _let_go_at_cleanup[S](
    clock: Clock, held: S | None, let_go: Callable[[S], Awaitable[None]], detached: Callable[[], None]
) -> None:
    match held:
        case None:
            # Nothing is held: a reopen that failed part way through let go of the old stream and attached no new one.
            pass
        case stream:
            detached()
            async with clock.timeout(REOPEN_DEADLINE.total_seconds()):
                await let_go(stream)


@dataclass(frozen=True)
class Found:
    """The device config.toml names, at this index in PortAudio's list."""

    index: int
    name: str


@dataclass(frozen=True)
class Absent:
    """The device config.toml names, which PortAudio lists none of."""

    name: str


def _opening(choice: Choice, py_audio: PortAudio, channels: Channels) -> Found | Absent | Auto | Off:
    """What opening a side on `choice` comes to on the devices `py_audio` lists."""
    match choice:
        case Named(name=name):
            match device_index(py_audio, name, channels):
                case None:
                    return Absent(name)
                case index:
                    return Found(index, name)
        case Auto() | Off():
            return choice
