"""One room per device pair. The capture thread owns the processor and all three sample rate converters."""

from array import array
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from itertools import batched
from typing import Protocol, cast

import soxr

from hands.clock import Clock
from hands.voice.clips import RATE, Playhead, Reference, Samples, decoded, slot

SAMPLE_BYTES = 2
COUNTS = ("frames", "reference_underruns", "dropped", "resets")
PERIOD = 0.010


def frame_bytes(sample_rate: int, channels: int) -> int:
    """Bytes in 10 ms of interleaved PCM."""
    return slot(sample_rate) * channels * SAMPLE_BYTES


def seconds(length: int, sample_rate: int, channels: int) -> float:
    return length / (sample_rate * channels * SAMPLE_BYTES)


@dataclass(frozen=True)
class Cancelled:
    audio: bytes
    capture: bytes
    reference: tuple[Reference | None, ...]
    at: float


class Echo(Protocol):
    def add_reference(
        self, audio: bytes, sample_rate: int, channels: int, playheads: tuple[Playhead, ...], at: float
    ) -> None: ...
    def cancel(self, audio: bytes, sample_rate: int, channels: int, at: float) -> Cancelled | None: ...
    def counts(self) -> dict[str, int]: ...


class SampleClock:
    """Translate one PortAudio stream's sample times to local time."""

    def __init__(self, clock: Clock) -> None:
        self._clock = clock
        self._offset: float | None = None

    def at(self, current: float, sample: float) -> float:
        # [LAW:one-source-of-truth] Subsequent timestamps advance on the device clock. Scheduling
        # jitter between PortAudio and Python must not repeatedly reset the room's learned delay.
        if self._offset is None:
            self._offset = self._clock.now() - current
        return sample + self._offset


class Processor(Protocol):
    @property
    def delay_slots(self) -> int: ...
    def reset(self) -> None: ...
    def process(self, mic: bytes, speaker: bytes, /) -> bytes: ...


def _processor() -> Processor:
    # The headless hub shares PCM utilities with the desk, but has no local device pair.
    from hands.voice.localvqe import Room

    return Room()


class _Stream(Protocol):
    def resample_chunk(self, x: Samples, /) -> Samples: ...


def _convert(source: int, target: int) -> Callable[[bytes], bytes]:
    if source == target:
        return lambda frame: frame
    stream = cast(_Stream, soxr.ResampleStream(source, target, 1, dtype="float32", quality="QQ"))
    size = frame_bytes(target, 1)

    def convert(frame: bytes) -> bytes:
        # Cubic interpolation keeps up to two input samples for the next callback. Pad the
        # initial latency once, preserving the phase and history of the stream thereafter.
        samples = stream.resample_chunk(decoded(frame)) * 32768
        return array("h", map(int, samples.round().clip(-32768, 32767))).tobytes().rjust(size, b"\x00")

    return convert


class _Frames:
    """Pack one device's callbacks into whole 10 ms slots. Keep time with the first pending sample."""

    def __init__(self) -> None:
        self._tail = b""
        self._next = 0.0
        self._observed_end = 0.0
        self.segment = object()
        self.timeline = object()
        self._format: tuple[int, int] | None = None

    @property
    def partial(self) -> bool:
        return bool(self._tail)

    def pack(self, audio: bytes, rate: int, channels: int, at: float) -> tuple[float, bytes, bool]:
        size = frame_bytes(rate, channels)
        # [LAW:no-ambient-temporal-coupling] Only a break between adjacent observations
        # can interrupt PCM. The slot grid follows the device clock gradually, without
        # passing callback jitter into the pairing or moving a partially packed slot.
        step = at - self._observed_end
        gap = self._format is not None and (self._format != (rate, channels) or abs(step) > PERIOD / 2)
        if self._format is None or gap:
            if gap and step < -PERIOD / 2:
                self.timeline = object()
            self._next = at
            self._tail = b""
            if gap:
                self.segment = object()
        elif not self._tail:
            self._next += (at - self._next) / 32
        self._observed_end = at + seconds(len(audio), rate, channels)
        self._format = rate, channels
        first = self._next - seconds(len(self._tail), rate, channels)
        joined = self._tail + audio
        self._next = first + seconds(len(joined), rate, channels)
        end = len(joined) // size * size
        self._tail = joined[end:]
        return first, joined[:end], gap


@dataclass(frozen=True)
class _Rendered:
    at: float
    reference: Reference
    segment: object
    timeline: object


class EchoCanceller:
    def __init__(self, processor: Callable[[], Processor] = _processor) -> None:
        self._speaker = _Frames()
        self._mic = _Frames()
        self._pending: tuple[Playhead, ...] = ()
        self._render_segment = self._speaker.segment
        self._played: deque[_Rendered] = deque(maxlen=50)  # Bound outstanding playback to half a second.
        self._ahead: _Rendered | None = None
        self._counts = dict.fromkeys(COUNTS, 0)
        self._render: Callable[[bytes], bytes] | None = None
        self._input: Callable[[bytes], bytes] | None = None
        self._output: Callable[[bytes], bytes] | None = None
        self._history: deque[tuple[bytes, Reference | None]] = deque()
        self._processor = processor()

    def add_reference(
        self, audio: bytes, sample_rate: int, channels: int, playheads: tuple[Playhead, ...], at: float
    ) -> None:
        first, whole, gap = self._speaker.pack(audio, sample_rate, channels, at)
        size = frame_bytes(sample_rate, channels)
        # A fragment and the callback completing it can belong to different sentences.
        heads = playheads if gap or not self._pending else tuple(dict.fromkeys((*self._pending, *playheads)))
        for index, start in enumerate(range(0, len(whole), size)):
            reference = Reference(whole[start : start + size], sample_rate, channels, heads)
            heads = playheads
            if len(self._played) == self._played.maxlen:
                self._counts["dropped"] += 1
            self._played.append(
                _Rendered(first + index * PERIOD, reference, self._speaker.segment, self._speaker.timeline)
            )
        self._pending = heads if self._speaker.partial else ()

    def _next(self, at: float) -> _Rendered | None:
        # [LAW:one-source-of-truth] Pair by DAC and ADC time. The callback can deliver
        # several future slots before the mic catches up. LocalVQE estimates the acoustic lag.
        while self._ahead is not None or self._played:
            frame = self._ahead or self._played.popleft()
            self._ahead = None
            # A future gap leaves earlier sound valid. Only a clock rewind invalidates
            # queued samples at or beyond the new origin.
            if frame.timeline is not self._speaker.timeline or frame.at < at - PERIOD / 2 - 1e-9:
                self._counts["dropped"] += 1
                continue
            if frame.at <= at + PERIOD / 2 + 1e-9:
                return frame
            self._ahead = frame
            break
        self._counts["reference_underruns"] += 1
        return None

    def _speaker_slot(self, frame: _Rendered | None) -> tuple[bytes, Reference | None]:
        if frame is None:
            return bytes(frame_bytes(RATE, 1)), None
        if frame.segment is not self._render_segment:
            # [LAW:locality-or-seam] A render gap breaks the speaker converter's input.
            # The microphone and processor still receive a continuous stream.
            self._render_segment = frame.segment
            self._render = None
        ref = frame.reference
        if self._render is None:
            self._render = _convert(ref.rate, RATE)
        mono = ref.audio
        if ref.channels > 1:
            samples = array("h", mono)
            mono = array("h", (sum(group) // ref.channels for group in batched(samples, ref.channels))).tobytes()
        return self._render(mono), ref if ref.playheads else None

    def cancel(self, audio: bytes, sample_rate: int, channels: int, at: float) -> Cancelled | None:
        if channels != 1:
            raise ValueError("The desk microphone must be mono")
        first, whole, gap = self._mic.pack(audio, sample_rate, channels, at)
        if gap:
            self._reset()
        if not whole:
            return None
        size = frame_bytes(sample_rate, channels)
        heard, raw = bytearray(), bytearray()
        references: list[Reference | None] = []
        for index, start in enumerate(range(0, len(whole), size)):
            speaker, ref = self._speaker_slot(self._next(first + index * PERIOD))
            if self._input is None or self._output is None:
                self._input = _convert(sample_rate, RATE)
                self._output = _convert(RATE, sample_rate)
            block = whole[start : start + size]
            heard.extend(self._output(self._processor.process(self._input(block), speaker)))
            self._history.append((block, ref))
            if len(self._history) > self._processor.delay_slots:
                block, ref = self._history.popleft()
                raw.extend(block)
                references.append(ref)
            else:
                raw.extend(bytes(size))
                references.append(None)
        self._counts["frames"] += len(references)
        return Cancelled(bytes(heard), bytes(raw), tuple(references), first - self._processor.delay_slots * PERIOD)

    def _reset(self) -> None:
        self._processor.reset()
        self._counts["resets"] += 1
        self._history.clear()
        self._render = self._input = self._output = None

    def counts(self) -> dict[str, int]:
        return self._counts.copy()
