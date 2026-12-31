"""Desk microphone input and the speaker frames recorded alongside it."""

from collections import deque
from dataclasses import dataclass
from typing import Protocol

from hands.voice.clips import Playhead, Reference

SAMPLE_BYTES = 2
COUNTS = ("frames", "reference_underruns", "dropped")


def frame_bytes(sample_rate: int, channels: int) -> int:
    """Bytes in 10 ms of interleaved PCM."""
    return sample_rate // 100 * channels * SAMPLE_BYTES


def seconds(length: int, sample_rate: int, channels: int) -> float:
    return length / (sample_rate * channels * SAMPLE_BYTES)


@dataclass(frozen=True)
class Cancelled:
    audio: bytes
    reference: tuple[Reference | None, ...]


class Echo(Protocol):
    def add_reference(self, audio: bytes, sample_rate: int, channels: int, playheads: tuple[Playhead, ...]) -> None: ...
    def cancel(self, audio: bytes, sample_rate: int, channels: int) -> Cancelled: ...
    def counts(self) -> dict[str, int]: ...


class EchoCanceller:
    def __init__(self) -> None:
        self._played: deque[Reference | None] = deque(maxlen=100)
        self._counts = dict.fromkeys(COUNTS, 0)

    def add_reference(self, audio: bytes, sample_rate: int, channels: int, playheads: tuple[Playhead, ...]) -> None:
        size = frame_bytes(sample_rate, channels)
        for start in range(0, len(audio), size):
            data = audio[start : start + size]
            if len(self._played) == self._played.maxlen:
                self._counts["dropped"] += 1
            self._played.append(Reference(data, sample_rate, channels, playheads) if playheads else None)

    def cancel(self, audio: bytes, sample_rate: int, channels: int) -> Cancelled:
        slots = len(audio) // frame_bytes(sample_rate, channels)
        self._counts["frames"] += slots
        references = tuple(self._played.popleft() for _ in range(min(slots, len(self._played))))
        missing = slots - len(references)
        self._counts["reference_underruns"] += missing
        return Cancelled(audio, (*references, *(None,) * missing))

    def counts(self) -> dict[str, int]:
        return self._counts.copy()
