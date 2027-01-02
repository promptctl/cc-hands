"""The Mac's own microphone and speakers, deciding what the pipeline hears at the moment sound is captured.

PortAudio delivers the device timestamp and PCM. A worker for this input stream processes
every buffer, even during playback. Floor control excludes samples older than the user's
last gate change. Both the trigger and the pipeline hear the same processed microphone.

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
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Generator
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from datetime import timedelta
from typing import Protocol, cast, override

import pyaudio
from loguru import logger
from pipecat.frames.frames import (
    OutputAudioRawFrame,
)
from pipecat.processors.frame_processor import FrameProcessor, FrameProcessorSetup
from pipecat.transports.base_input import BaseInputTransport
from pipecat.transports.base_output import BaseOutputTransport
from pipecat.transports.base_transport import BaseTransport
from pipecat.transports.local.audio import (
    LocalAudioTransport,
    LocalAudioTransportParams,
)

from hands.clock import Clock
from hands.fanout import Fanout
from hands.sessions.audit import Played, Record
from hands.sessions.wide import annotate, begun, count, unit
from hands.threads import SerialThread, off_loop, tell
from hands.voice import coreaudio
from hands.voice.clips import Playhead, Synthesis, buffer
from hands.voice.cues import Cue, sound
from hands.voice.devicechoice import (
    Auto,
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
    hears_nothing,
    lost_microphone,
    placed,
)
from hands.voice.devicechoice import (
    Devices as Devices,
)
from hands.voice.echo import COUNTS, SAMPLE_BYTES, Echo, SampleClock, frame_bytes, seconds
from hands.voice.floorcontrol import Arming, FloorControl, Framed, Gate, Open
from hands.voice.gateinput import GateInput, end_input
from hands.voice.handsvoice import RoomAudio
from hands.voice.phone import Phone
from hands.voice.portaudio import Channels, Lists, default_input, device_index, name_of
from hands.voice.processortask import task_of
from hands.voice.routedspeaker import RoutedSpeaker
from hands.voice.synthesis import Ended, Piece, Taken

Instant = float  # seconds on the clock's `now`


@dataclass(frozen=True, eq=False)
class _Unmuted:
    """An uninterrupted stretch of local sound. Queued work belongs only to the stretch it started in."""

    since: Instant = float("-inf")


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


CaptureCallback = Callable[[bytes, int, object, int], tuple[None, int]]


class CaptureStream:
    """Keep inference off Core Audio's thread. A single worker owns each room in sample order."""

    def __init__(
        self,
        connect: Callable[[CaptureCallback], Stream],
        clock: Clock,
        process: Callable[[bytes, float], None],
        failed: Callable[[Exception], None],
    ) -> None:
        self._samples = SampleClock(clock)
        self._process = process
        self._failed = failed
        self._abort = False
        self.overruns = 0
        # Ten 20 ms callbacks. If the worker falls behind, the next ADC timestamp
        # exposes the gap to the processor instead of building up stale speech.
        self._pending: queue.Queue[tuple[bytes, float] | None] = queue.Queue(maxsize=10)
        self._stream = connect(self._capture)
        self._worker = threading.Thread(target=self._run, name="microphone processing", daemon=True)
        self._worker.start()

    def _capture(self, audio: bytes, _frames: int, time_info: object, _status: int) -> tuple[None, int]:
        if self._abort:
            return None, pyaudio.paAbort
        timing = cast(dict[str, float], time_info)
        at = self._samples.at(timing["current_time"], timing["input_buffer_adc_time"])
        try:
            self._pending.put_nowait((audio, at))
        except queue.Full:
            self.overruns += 1
        return None, pyaudio.paContinue

    def _run(self) -> None:
        while (item := self._pending.get()) is not None:
            if not self._abort:
                try:
                    self._process(*item)
                except Exception as error:
                    self._abort = True
                    self._failed(error)

    def start_stream(self) -> None:
        self._stream.start_stream()

    def stop_stream(self) -> None:
        self._stream.stop_stream()

    def close(self) -> None:
        try:
            self._stream.close()
        finally:
            self._pending.put(None)
            self._worker.join()


class Playback(Stream, Protocol):
    """A stream the speaker writes to."""

    def write(
        self, audio: bytes, synthesis: Synthesis | None, played: Callable[[Instant], None] | None = None,
        current: Callable[[], bool] = ..., /
    ) -> None:
        """Queue audio. Report a completed chunk's DAC time from the device callback, under the queue lock."""
        ...
    def cut(self, writing: Synthesis | None, /, *, cues: bool = False) -> bool: ...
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
        clock: Clock,
    ) -> None:
        self._echo = echo
        self._rate = sample_rate
        self._channels = channels
        self._frame_bytes = frame_bytes(sample_rate, channels)
        self._ahead_bytes = round(sample_rate * WRITE_AHEAD_SECS) * channels * SAMPLE_BYTES
        self._failed = failed
        self._samples = SampleClock(clock)
        # Bytes through the last audible frame in the queue, including whatever precedes it.
        self._remaining = 0
        self._played: Callable[[Instant], None] | None = None
        # Called on the device's thread with what each callback took of hands' speech.
        self._report = report
        # [LAW:no-shared-mutable-globals] written by the speaker's writer thread, taken by the device's callback, under
        # the one condition, which wakes a waiting write as the device takes sound and as the stream stops.
        self._waiting = bytearray()
        self._cut: Synthesis | None = None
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

    def write(
        self, audio: bytes, synthesis: Synthesis | None, played: Callable[[Instant], None] | None = None,
        current: Callable[[], bool] = lambda: True,
    ) -> None:
        """Queue sound behind what is waiting, as there is room for it, of `synthesis` or of none. A stopped stream refuses
        it, as PortAudio's does."""
        # The callback belongs to the last audible sample of this write, even if
        # the writer still has to wait for room for trailing padding.
        width = self._channels * SAMPLE_BYTES
        audible = (len(audio.rstrip(b"\x00")) + width - 1) // width * width if synthesis is not None else 0
        with self._room:
            while audio:
                self._room.wait_for(
                    lambda: self._stopped or not current() or len(self._waiting) < self._ahead_bytes
                    or (synthesis is not None and synthesis is self._cut)
                )
                # [LAW:no-ambient-temporal-coupling] A mute also retires a write still on the serial
                # writer, or waiting here for room. Check under the lock shared with cut().
                if not current() or (synthesis is not None and synthesis is self._cut):
                    return
                if self._stopped:
                    raise OSError("the speaker stream is stopped")
                room = self._ahead_bytes - len(self._waiting)
                portion = audio[:room]
                # The chunker's trailing silence still goes to the device and echo reference.
                # Only sound in a synthesis can extend the follow-up clock.
                if audible > 0:
                    self._remaining = len(self._waiting) + min(audible, len(portion))
                    audible -= len(portion)
                    self._played = played if audible <= 0 else None
                self._waiting += portion
                self._voiced.append((len(portion), synthesis))
                audio = audio[room:]

    def cut(self, writing: Synthesis | None, /, *, cues: bool = False) -> bool:
        """An interruption leaves cues in place. A mute also drops cues. Both keep every accounting marker."""
        with self._room:
            # A sender cancelled on the loop can still have a write queued or asleep here.
            # The corresponding end marker follows it on the same serial writer.
            if writing is not None:
                self._cut = writing
            dropped = self._remaining > 0 or writing is not None
            waiting = bytearray()
            kept: deque[tuple[int, Synthesis | None] | Ended] = deque()
            offset = 0
            for part in self._voiced:
                if isinstance(part, Ended):
                    kept.append(part)
                else:
                    length, synthesis = part
                    if synthesis is None and not cues:
                        waiting.extend(self._waiting[offset : offset + length])
                        kept.append(part)
                    offset += length
            self._waiting, self._voiced = waiting, kept
            self._remaining = 0
            self._played = None
            self._room.notify_all()
            return dropped

    def end(self, end: Ended) -> None:
        """Queue the end of a synthesis behind what is waiting: it comes out as its last byte is taken. Never waits, so a
        stopped stream takes it too, and lets go of it as it closes."""
        with self._room:
            if self._cut is end.synthesis:
                self._cut = None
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
        timing = cast(dict[str, float], time_info)
        render_at = self._samples.at(timing["current_time"], timing["output_buffer_dac_time"])
        with self._room:
            taken = bytes(self._waiting[:size])
            del self._waiting[:size]
            pieces, ends = self._taken(len(taken))
            if 0 < self._remaining <= size:
                played, self._played = self._played, None
                if played is not None:
                    # [LAW:no-ambient-temporal-coupling] Publish the position while
                    # holding the same lock that an interruption takes to cut the queue.
                    played(render_at + seconds(self._remaining, self._rate, self._channels))
            self._remaining = max(0, self._remaining - size)
            self._room.notify_all()
        output = taken + bytes(size - len(taken))
        try:
            self._echo.add_reference(output, self._rate, self._channels, self._playheads(pieces, ends), render_at)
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
        pieces: list[Piece] = []
        ends: list[Ended] = []
        while self._voiced and (taken or isinstance(self._voiced[0], Ended)):
            match self._voiced.popleft():
                case Ended() as end:
                    ends.append(end)
                case (length, synthesis):
                    piece = min(length, taken)
                    duration = seconds(piece, self._rate, self._channels)
                    if synthesis is not None:
                        pieces.append((synthesis, duration))
                    if length > piece:
                        self._voiced.appendleft((length - piece, synthesis))
                    taken -= piece
        return tuple(pieces), tuple(ends)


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
        # [LAW:one-source-of-truth] whether the stream is stopped, which a write waiting out its time waits on.
        self._stopped = False
        self._stopping = threading.Condition()

    def write(
        self, audio: bytes, _synthesis: Synthesis | None, _played: Callable[[Instant], None] | None = None,
        current: Callable[[], bool] = lambda: True,
    ) -> None:
        """Take `audio`; a stopped stream refuses it, as PortAudio's does, and releases every write waiting out its time."""
        with self._stopping:
            if not current():
                return
            now = self._clock.now()
            self._plays_until = max(self._plays_until, now) + seconds(len(audio), self._rate, self._channels)
            if self._clock.wait_on(
                self._stopping, lambda: self._stopped, max(0.0, self._plays_until - WRITE_AHEAD_SECS - now)
            ):
                raise OSError("the speaker stream is stopped")

    def cut(self, _writing: Synthesis | None, /, *, cues: bool = False) -> bool:
        _ = cues
        return False

    def end(self, end: Ended) -> None:
        # Nothing written to it plays, so a synthesis ends as its end is written.
        self._report(Taken((), (end,), 0.0, 0))

    def counts(self) -> dict[str, int]:
        return dict.fromkeys(PLAYOUT_COUNTS, 0)

    def start_stream(self) -> None:
        pass

    def stop_stream(self) -> None:
        with self._stopping:
            self._stopped = True
            self._stopping.notify_all()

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


class Speaker(RoutedSpeaker):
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
        super().__init__(params, floor_control, phone, record, clock)
        self._py_audio = py_audio
        self._device_index = params.output_device_index
        self._out_stream: Playback | None = None
        self._choice = choice
        self._echo = echo
        self._deaf = deaf
        # What the attached stream was opened on; None until setup opens the first.
        self.opened: Attached | None = None
        # Set while a stream is attached; a write waits on it through a reopen.
        self._attached = asyncio.Event()
        self._audible: _Unmuted | None = _Unmuted()
        self._desk_sentence: tuple[Synthesis, _Unmuted | None] | None = None
        self._desk_active = False
        self.on_desk_sentence: Callable[[Synthesis], None] = lambda _: None
        self.on_desk_quiet: Callable[[], None] = lambda: None

    @property
    def muted(self) -> bool:
        return self._audible is None

    @property
    def available(self) -> bool:
        opened = self._held()
        return opened is not None and self.is_usable and not isinstance(opened.device, Off)

    def mute(self, muted: bool) -> None:
        if muted == self.muted:
            return
        self._audible = None if muted else _Unmuted(self._clock.now())
        if muted:
            if (opened := self._held()) is not None:
                opened.stream.cut(None, cues=True)
            # A question cut short can't open a follow-up window after a later, audible sentence.
            self._said.clear()
            self.desk_detached()

    @override
    def _stopped(self, at: float) -> None:
        super()._stopped(at)
        if self._desk_active:
            self._desk_active = False
            self.on_desk_quiet()

    @override
    def desk_deaf(self) -> bool:
        return self._deaf()

    @override
    def _start_output(self) -> None:
        if self._out_stream is not None:
            self._out_stream.start_stream()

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
                output_device_index=self._device_index if index is None else index,
                stream_callback=pull,
            ),
            echo,
            self.sample_rate,
            self._params.audio_out_channels,
            self._failed,
            self._report,
            self._clock,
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
        self.desk_detached()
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
    def _cut_desk(self, writing: Synthesis | None, /) -> bool:
        opened = self._held()
        return opened is not None and opened.stream.cut(writing)

    @override
    def _end(self, end: Ended) -> None:
        if self._desk_sentence is not None and self._desk_sentence[0] is end.synthesis:
            self._desk_sentence = None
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
    async def write_desk_audio(self, frame: OutputAudioRawFrame, synthesis: Synthesis | None) -> bool:
        # [LAW:single-enforcer] This is the first point where the destination is known. A muted
        # sentence still reaches the display, but never earns a playback receipt.
        audible_since = self._audible
        if synthesis is not None:
            if self._desk_sentence is None or self._desk_sentence[0] is not synthesis:
                # The sender can already hold a whole reply when the user unmutes.
                if audible_since is not None and synthesis.begun.began < audible_since.since:
                    audible_since = None
                self._desk_sentence = synthesis, audible_since
                self._desk_active = True
                self.on_desk_sentence(synthesis)
            else:
                _, audible_since = self._desk_sentence
        if audible_since is None or audible_since is not self._audible:
            return self._undelivered(frame, synthesis)

        def current() -> bool:
            return audible_since is self._audible

        # An unmuted reply carries on over a device change.
        await self._attached.wait()
        if not current():
            return self._undelivered(frame, synthesis)
        opened = cast(Attached, self.opened)

        loop = asyncio.get_running_loop()
        audible = frame.audio.count(0) != len(frame.audio)
        enabled = self.available
        tail = self.desk_chunk(synthesis) if audible and synthesis is not None and enabled else None

        played: Callable[[Instant], None] | None = None
        if tail is not None:
            def reached(at: Instant) -> None:
                tail.due = at
                _ = tell(loop, self.played_through, tail, at)

            played = reached

        def write() -> None:
            if audible and current():
                self.sounded_at = self._clock.now()
            opened.stream.write(frame.audio, synthesis, played, current)

        await opened.writes.settles(write)
        if synthesis is not None and (not enabled or not current() or opened is not self._held()):
            self._delivered_to = "undelivered"
            return False
        return True

    @override
    def _desk_cue(self, cue: Cue, owed_at: float | None, /) -> Played:
        audible_since = self._audible
        if audible_since is None or (owed_at is not None and owed_at < audible_since.since):
            return "undelivered"
        if not self._attached.is_set():
            logger.warning(f"no speaker is attached; the tone for {cue.line!r} is not played")
            return "unattached"
        opened = cast(Attached, self.opened)
        audio = sound(cue, self.sample_rate, self._params.audio_out_channels)

        def current() -> bool:
            return audible_since is self._audible

        def write() -> None:
            if current():
                self.sounded_at = self._clock.now()
                opened.stream.write(audio, None, None, current)

        opened.writes.give(write)
        return "desk"


class GatedMicrophone(GateInput):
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
        super().__init__(params, floor_control, "the microphone stopped: its input could not be forwarded")
        self._py_audio = py_audio
        self._input_index = params.input_device_index
        self._in_stream: Stream | None = None
        self._clock = clock
        self._choice = choice
        # The canceller the first stream is opened with; each stream after it is opened with its own.
        self._echo = echo
        self._record = record
        # What the attached stream was opened on; None until setup opens the first.
        self.opened: Input | None = None
        # Who hears the desk whatever the gate says. [LAW:no-shared-mutable-globals] published to on the event loop
        # alone: the capture thread hands each buffer over to it.
        self._listening: _Unmuted | None = _Unmuted()
        self._overheard: Fanout[tuple[_Unmuted, RoomAudio]] = Fanout()
        self._changed: Callable[[bool], None] | None = None

    @property
    def muted(self) -> bool:
        return self._listening is None

    def mute(self, muted: bool) -> None:
        if muted == self.muted:
            return
        self._listening = None if muted else _Unmuted(self._clock.now())
        self._input_changed()

    def _input_changed(self) -> None:
        # [LAW:single-enforcer] Use the same desk transition as an unplug. It abandons a
        # recording, retires pending detector results, and keeps the chosen listening mode.
        ready = self._held() is not None and not self.muted
        self._floor_control.desk_source(self._listening if ready and not isinstance(self._in_stream, NoInput) else None)
        if self._changed is not None:
            self._changed(ready)

    @contextmanager
    def watching(self, changed: Callable[[bool], None]) -> Generator[None]:
        """Tell the desk synchronously, before waiting for either stream to stop."""
        self._changed = changed
        try:
            if self._held() is None or self.muted:
                changed(False)
            yield
        finally:
            self._changed = None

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
        def connect(capture: CaptureCallback) -> Stream:
            return py_audio.open(
                format=py_audio.get_format_from_width(2),
                channels=self._params.audio_in_channels,
                rate=self._sample_rate,
                frames_per_buffer=buffer(self._sample_rate),
                stream_callback=capture,
                input=True,
                input_device_index=self._input_index if index is None else index,
            )

        def failed(error: Exception) -> None:
            if self._current(echo):
                _ended(self, "the microphone stopped: its capture failed", error)

        return CaptureStream(connect, self._clock, lambda data, at: self._captured(echo, data, at), failed)

    def _current(self, echo: Echo) -> bool:
        return self.opened is None or (not self.detached and self.opened.echo is echo)

    def attach(self, py_audio: PortAudio, opened: Input) -> None:
        self._py_audio = cast(pyaudio.PyAudio, py_audio)
        self.opened = opened
        self._in_stream = opened.stream
        self._input_changed()

    def detach(self) -> Input:
        opened = self._held()
        assert opened is not None, "the microphone stream opens in setup"
        self._in_stream = None
        if self._listening is not None:
            self._listening = _Unmuted(self._listening.since)
        self._input_changed()
        return opened

    def input_lost(self) -> None:
        if self._changed is not None:
            self._changed(False)

    @property
    def detached(self) -> bool:
        return self.opened is not None and self._in_stream is None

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
                if isinstance(opened.stream, CaptureStream) and opened.stream.overruns:
                    annotate(capture_overruns=opened.stream.overruns)
                count(**opened.echo.counts())

    @asynccontextmanager
    async def overheard(self) -> AsyncGenerator[AsyncIterator[RoomAudio]]:
        """Every buffer the desk's microphone captures while open, heard through the echo canceller whatever the gate
        says, and silent while hands is at the phone: what a trigger listens to for when to open and close the turn."""
        async with self._overheard.subscribed() as captured:
            async def current() -> AsyncIterator[RoomAudio]:
                async for listening, audio in captured:
                    if listening is self._listening:
                        yield audio

            yield current()

    @override
    def _start_source(self) -> None:
        if self._in_stream is not None:
            self._in_stream.start_stream()

    @override
    async def cleanup(self) -> None:
        # As for the speaker: off the loop, where closing a microphone whose device is gone takes seconds.
        await super().cleanup()
        await _let_go_at_cleanup(self._clock, self._held(), self.let_go, lambda: None)

    def _captured(self, echo: Echo, in_data: bytes, at: float) -> None:
        # [LAW:no-ambient-temporal-coupling] A callback can wait on the capture worker and
        # the canceller can return earlier samples. Both timestamps must be after unmute.
        listening = self._listening
        if listening is None or at < listening.since or not self._current(echo):
            return
        cancelled = echo.cancel(in_data, self._sample_rate, self._params.audio_in_channels, at)
        if cancelled is None or cancelled.at < listening.since or listening is not self._listening:
            return
        # [LAW:single-enforcer] the gate alone decides which input the pipeline and the wake-word trigger receive:
        # while hands is at the phone, no desk frame enters the pipeline, so its input is the phone's unbroken, and
        # the trigger receives silence of the same length, so sound in the room opens nothing.
        match self._floor_control.captured(
            "desk", cancelled.audio, cancelled.capture, cancelled.reference, self._sample_rate, self._params.audio_in_channels,
            at=cancelled.at, source=listening,
        ):
            case Framed(gate=Gate(position=Arming(by="push-to-talk") | Open(by="push-to-talk"))) | None:
                # [LAW:no-ambient-temporal-coupling] while held, speech belongs to the key's clip. If the
                # trigger reads it only after release, it still cannot start another turn on the same words.
                skip = len(cancelled.audio)
            case Framed(offset=offset):
                skip = offset
        # Keep the detector's timeline while silencing samples that belonged to the key's clip.
        overheard = bytes(skip) + cancelled.audio[skip:]
        # What the room said once the loop has closed is let go of with the run.
        _ = tell(self.get_event_loop(), self._overheard.publish, (listening, RoomAudio(overheard, cancelled.at)))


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
    # [LAW:no-ambient-temporal-coupling] reporting the error can block. A release during
    # that wait must find the same retired recording as a physical unplug.
    if isinstance(processor, GatedMicrophone):
        processor.input_lost()
    return task_of(processor, end_input(processor, stopped, error), "ending the pipeline")


class GatedAudioTransport(LocalAudioTransport):
    """`LocalAudioTransport` with the gated microphone and the speaker, joined by the echo canceller of the streams open."""

    def __init__(
        self,
        clock: Clock,
        params: LocalAudioTransportParams,
        floor_control: FloorControl,
        phone: Phone,
        record: Record,
        make_echo: Callable[[], Echo],
        portaudio: Callable[[], PortAudio] = lambda: cast(PortAudio, pyaudio.PyAudio()),
        hardware: Callable[[], Hardware] = coreaudio.hardware,
        choices: Choices = NO_CHOICES,
    ) -> None:
        # [LAW:one-source-of-truth] where the streams are is read where PortAudio lists the devices, just before it
        # does, here and at every reopen; a change after the read is one the follower sees. Read any later, it would
        # miss an unplug during the models' loads between this and the pipeline's start.
        self._choices = choices
        self._hardware = hardware
        self.opened_on = self.wanted()
        # [LAW:single-enforcer] PortAudio is started by the one factory, here and at every reopen. LocalAudioTransport's
        # own init would start an instance of its own, and while two are alive, ending one lists no devices again.
        BaseTransport.__init__(self)
        self._clock = clock
        self._params = params
        self._pyaudio = cast(pyaudio.PyAudio, portaudio())
        # [LAW:one-source-of-truth] one canceller for the streams opened together: what the speaker plays is what it
        # takes out of what the microphone hears. The same factory starts each room from silence.
        self._make_echo = make_echo
        echo = make_echo()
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

    @property
    def mic_muted(self) -> bool:
        return self._microphone.muted

    @property
    def output_muted(self) -> bool:
        return self._speaker.muted

    @property
    def mic_available(self) -> bool:
        return self._microphone.opened is not None and self._microphone.is_usable and not self._heard(hears_nothing)

    @property
    def output_available(self) -> bool:
        return self._speaker.available

    def mute_mic(self, muted: bool) -> None:
        self._microphone.mute(muted)

    def mute_output(self, muted: bool) -> None:
        self._speaker.mute(muted)

    def wanted(self) -> Placement:
        """Where config.toml puts the streams on the devices there are now. Blocking: CoreAudio is asked."""
        return placed(self._choices, self._hardware())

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
        """Whether a press to talk would hear nothing, including an intentional mute."""
        return self.mic_muted or self._heard(hears_nothing)

    @property
    def microphone_lost(self) -> bool:
        """Whether there is no device for the microphone to open, though config.toml does not say so; never before setup
        opens it. `deaf` is also so where config.toml turned the microphone off."""
        return self._heard(lost_microphone)

    def _heard(self, judged: Callable[[HeardOn], bool]) -> bool:
        if self._microphone.detached:
            return True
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
        cancelling = self._make_echo()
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
