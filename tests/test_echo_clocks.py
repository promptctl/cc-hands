"""Where the echo canceller lines its reference up against the microphone, between a speaker and a microphone that keep
time on clocks of their own, simulated to the tick.

Each device calls back every 20 ms at a phase of its own. The speaker's sound reaches its converter a fixed latency after
the callback that took it, and its echo reaches the microphone a room's flight after that; the microphone's buffers reach
their callback a fixed latency after they were captured. Readings are written with silences between, each first write
placed against the speaker's callback. All of it runs on one virtual clock, through hands' own playout and canceller.

What is measured is each reading's delay: how long after the microphone was matched with the reading's first frame of
reference that frame's echo reached the microphone, the delay the echo path reads and DTLN-aec reads the reference back
by. The microphone hears silence, so the echo path is never read there and the model never runs: how the path reads the
delay is tests/test_echo.py's, and how DTLN-aec is lined up by it tests/test_dtln.py's.
"""

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import Protocol

import numpy as np
import pytest
from fakedtln import pass_through
from test_microphone import Device, unfailing, unreported

from hands.core.playback import Own
from hands.sessions.wide import begun
from hands.virtualclock import VirtualClock
from hands.voice.clips import Playhead
from hands.voice.dtln import MAX_DELAY, SAMPLE_RATE
from hands.voice.echo import Echo, EchoCanceller, frame_bytes, seconds
from hands.voice.microphone import Playout
from hands.voice.synthesis import Synthesis

REFERENCE_RATE, CAPTURE_RATE = 24000, 16000
TICKS = 48000  # the clock's ticks a second: a whole number of them to every sample at either rate
PERIOD = TICKS // 50  # 20 ms, both devices' callback period
FRAME = TICKS // 100  # 10 ms, the canceller's frame
CHUNK = TICKS // 25  # 40 ms, the pipeline's chunk
# Callback to converter and converter to callback. 76 ms is PortAudio's low-latency output on a MacBook's speakers; with
# 40 ms in, they put a reading's echo about 120 ms behind the sound the canceller is given, short of the 177 ms measured
# live on that Mac, where a blocking stream held 50 ms more.
SPEAKER_LATENCY = 76 * TICKS // 1000
MICROPHONE_LATENCY = 40 * TICKS // 1000
FLIGHT = 3 * TICKS // 1000  # the speaker's sound to the microphone: a metre of air
SILENCE = TICKS  # from the end of one reading to the next one's first write, as the device drains
# The furthest the echo path reads an echo behind its reference.
REACH = MAX_DELAY * TICKS // SAMPLE_RATE
# A reading, in the pipeline's chunks: 0.4 s of sound with no sample of silence in it, so the first sample of its first
# frame is its first sound.
_SOUND = np.full(int(0.4 * REFERENCE_RATE), 1000, np.int16).tobytes()
_CHUNK_BYTES = CHUNK // FRAME * frame_bytes(REFERENCE_RATE, 1)
CHUNKS = tuple(_SOUND[at : at + _CHUNK_BYTES] for at in range(0, len(_SOUND), _CHUNK_BYTES))
# What the microphone captures, a callback's buffer at a time: silence. Which reference a frame of it is matched with is
# not up to what it heard (`hands.voice.echo.EchoCanceller.cancel`).
SILENT_CAPTURE = bytes(PERIOD // FRAME * frame_bytes(CAPTURE_RATE, 1))
# Where each reading's first write falls after a speaker callback, in ticks: with it, which takes it; just after it and
# just before the next, both taken by the next; and between.
FIRSTS = (0, 1, PERIOD - 1, PERIOD // 2)
# Where the microphone's callback falls between the speaker's, in ticks, on a whole microphone sample: just before the
# next, and halfway.
BETWEEN = (PERIOD - 3, PERIOD // 2)
# ...and with it.
MICROPHONES = (0, *BETWEEN)


class Speaker(Protocol):
    """Hands' side of a speaker device: written to by the pipeline, taken from by the device's callback."""

    def write(self, audio: bytes, synthesis: Synthesis) -> None: ...
    def take(self, frames: int) -> bytes: ...


class Playing:
    """Hands' playout as the device drives it."""

    def __init__(self, echo: Echo) -> None:
        self._device = Device()
        self._playout = Playout(self._device.open, echo, REFERENCE_RATE, 1, unfailing, unreported, VirtualClock())

    def write(self, audio: bytes, synthesis: Synthesis) -> None:
        self._playout.write(audio, synthesis)

    def take(self, frames: int) -> bytes:
        return self._device.take(frames)[0]


class Written:
    """The speaker before the canceller's reference was what the device takes (5cacbb1e), the control that shows the
    measure sees what the first test guards: the canceller is told what is written, as it is written, and the device
    takes it behind what was written before, then silence."""

    def __init__(self, echo: Echo) -> None:
        self._echo = echo
        self._waiting = bytearray()
        self._into = 0.0

    def write(self, audio: bytes, synthesis: Synthesis) -> None:
        self._waiting += audio
        self._echo.add_reference(audio, REFERENCE_RATE, 1, (Playhead(synthesis, self._into),))
        self._into += seconds(len(audio), REFERENCE_RATE, 1)

    def take(self, frames: int) -> bytes:
        taken = bytes(self._waiting[: 2 * frames])
        del self._waiting[: 2 * frames]
        return taken + bytes(2 * frames - len(taken))


@dataclass(frozen=True)
class Reading:
    """A reading the pipeline writes: the tick of its first write, and the synthesis it is."""

    first: int
    synthesis: Synthesis


@dataclass(frozen=True)
class Write:
    """A chunk of a reading, as the pipeline writes it."""

    audio: bytes
    synthesis: Synthesis


class Callback(Enum):
    """A device calling back."""

    SPEAKER = "speaker"
    MICROPHONE = "microphone"


def _samples(ticks: int, rate: int) -> int:
    return ticks * rate // TICKS


def _readings(start: int) -> list[Reading]:
    """A reading for each first write of FIRSTS, the first at or after tick `start`, each after the silence the last left."""
    readings: list[Reading] = []
    for first in FIRSTS:
        tick = -(-start // PERIOD) * PERIOD + first
        readings.append(Reading(tick, Synthesis("charles", "Hands here.", begun(VirtualClock()), line=Own("Hands here."))))
        start = tick + CHUNK * len(CHUNKS) + SILENCE
    return readings


def run_room(speaker: Callable[[Echo], Speaker], microphone: int, microphone_late: int = 0) -> list[int]:
    """Each reading's delay, in ticks, with the speaker's callbacks on tick 0 and every period after; the microphone's
    `microphone` ticks after the speaker's, started `microphone_late` ticks after it; and the first reading two seconds
    after the microphone."""
    canceller = EchoCanceller(pass_through())
    playing = speaker(canceller)
    readings = _readings(2 * TICKS + microphone_late)
    end = readings[-1].first + CHUNK * len(CHUNKS) + SILENCE
    # The microphone's first buffer is captured over the period from its start, and handed over a latency after it ends.
    heard_from = microphone_late + microphone + PERIOD + MICROPHONE_LATENCY
    # At one tick a write comes first, so the speaker's callback there takes it, and the microphone's callback last.
    steps = sorted(
        [
            (reading.first + CHUNK * n, 0, Write(chunk, reading.synthesis))
            for reading in readings
            for n, chunk in enumerate(CHUNKS)
        ]
        + [(tick, 1, Callback.SPEAKER) for tick in range(0, end, PERIOD)]
        + [(tick, 2, Callback.MICROPHONE) for tick in range(heard_from, end, PERIOD)],
        key=lambda step: step[:2],
    )
    played = np.zeros(
        _samples(end + SPEAKER_LATENCY + PERIOD, REFERENCE_RATE), np.int16
    )  # what the speaker's converter plays
    # Where each reading's first frame of reference was matched: the tick the microphone's frame matched with it was
    # captured at.
    matched: dict[Synthesis, int] = {}
    for tick, _, step in steps:
        match step:
            case Write(audio, synthesis):
                playing.write(audio, synthesis)
            case Callback.SPEAKER:
                at = _samples(tick + SPEAKER_LATENCY, REFERENCE_RATE)
                buffer = np.frombuffer(playing.take(_samples(PERIOD, REFERENCE_RATE)), np.int16)
                played[at : at + len(buffer)] = buffer
            case Callback.MICROPHONE:
                captured = tick - MICROPHONE_LATENCY - PERIOD
                for index, reference in enumerate(canceller.cancel(SILENT_CAPTURE, CAPTURE_RATE, 1).reference):
                    # A frame matched with silence is of no synthesis.
                    for playhead in () if reference is None else reference.playheads:
                        matched.setdefault(playhead.synthesis, captured + FRAME * index)
    return [_sounded(reading.first, played) + FLIGHT - matched[reading.synthesis] for reading in readings]


def _sounded(after: int, played: np.ndarray) -> int:
    """The tick the converter played its first sound at, from tick `after` on."""
    start = _samples(after, REFERENCE_RATE)
    return (start + int(np.flatnonzero(played[start:])[0])) * TICKS // REFERENCE_RATE


@pytest.mark.parametrize("microphone", MICROPHONES)
def test_every_reading_meets_its_echo_where_the_last_did_wherever_its_first_write_falls(microphone: int) -> None:
    """The canceller's reference keeps the speaker device's time through each silence, so a reading's opening meets its
    echo at the delay the last reading's did, one the echo path reads and DTLN-aec is lined up by. Given to the canceller
    as it was written instead (`Written`), the reference moved against its echo by where the first write fell between the
    two devices' callbacks, and openings came through."""
    delays = run_room(Playing, microphone)
    assert len(set(delays)) == 1, delays
    assert 0 < delays[0] <= REACH, delays


@pytest.mark.parametrize("microphone", MICROPHONES)
def test_a_microphone_started_after_the_speaker_meets_each_echo_where_one_started_with_it_does(microphone: int) -> None:
    """PyAudio starts a stream as it opens it, and a reopen opens the speaker first, so the speaker's sound is held for
    the microphone for as long as the microphone takes to open. Held for good, that reference was matched with the
    microphone half a second after its echo came, where the echo path finds none: an echo never comes before its sound."""
    assert run_room(Playing, microphone, microphone_late=600 * TICKS // 1000) == run_room(Playing, microphone)


@pytest.mark.parametrize("microphone", BETWEEN)
def test_a_reference_given_as_it_was_written_moves_against_its_echo_by_where_the_first_write_fell(
    microphone: int,
) -> None:
    """What the first test asserts is false of the speaker before it, so it sees what it guards. A write is taken at the
    speaker's next callback and matched at the microphone's, so where it falls between the two moves its reference
    against its echo by a period; with the callbacks on one tick there is no between, and nothing to see."""
    delays = run_room(Written, microphone)
    assert {delay - min(delays) for delay in delays} == {0, PERIOD}, delays
