"""Where the echo canceller's reference meets its echo, between a speaker and a microphone that keep time on clocks of
their own, simulated to the tick.

Each device calls back every 20 ms at a phase of its own. The speaker's sound reaches its converter a fixed latency
after the callback that took it, and the microphone's buffers a fixed latency before the callback that hands them over.
Readings are written with silences between, each first write placed against the speaker's callback. All of it runs on
one virtual clock, through hands' own playout and canceller, with a model that does no inference: how the reference is
lined up with its echo is the one thing DTLN-aec depends on (`hands.voice.dtln`), and it is what these tests measure, as
a whole number of ticks.
"""

import heapq
from collections.abc import Callable
from typing import Protocol

import numpy as np
import pytest
from fakedtln import passing

from hands.sessions.wide import begun
from hands.virtualclock import VirtualClock
from hands.voice.clips import Playhead
from hands.voice.echo import Echo, EchoCanceller, seconds
from hands.voice.microphone import Playout, Pull
from hands.voice.synthesis import Synthesis, Taken

PLAYED_RATE, HEARD_RATE = 24000, 16000
TICKS = 48000  # the clock's ticks a second: a whole number of them to every sample at either rate
PERIOD = TICKS // 50  # 20 ms, both devices' callback period
CHUNK = TICKS // 25  # 40 ms, the pipeline's chunk
# Callback to converter and converter to callback. 76 ms is PortAudio's low-latency output on a MacBook's speakers; with
# 40 ms in, they put a reading's echo about 120 ms behind the sound the canceller is given, short of the 177 ms measured
# live on that Mac, where a blocking stream held 50 ms more.
SPEAKER_LATENCY = 76 * TICKS // 1000
MICROPHONE_LATENCY = 40 * TICKS // 1000
SILENCE = TICKS  # between one reading's last write and the next one's first, as the device drains
# A reading: 0.4 s of sound with no sample of silence in it, so the first sample of its first frame is its first sound.
READING = np.full(int(0.4 * PLAYED_RATE), 1000, np.int16).tobytes()
# What the microphone captures: silence. Which reference a frame of it is matched with is not up to what it heard
# (`hands.voice.echo.EchoCanceller.heard`), and its echo reaches it a fixed flight after the converter played it.
QUIET = bytes(PERIOD // 3 * 2)
# Where each reading's first write falls after a speaker callback, in ticks: with it, which takes it; just after it and
# just before the next, both taken by the next; and between.
FIRSTS = (0, 1, PERIOD - 1, PERIOD // 2)
# Where the microphone's callback falls after the speaker's, in ticks, on a whole microphone sample: with it, just before
# the next, and between.
MICROPHONES = (0, PERIOD - 3, PERIOD // 2)


class Speaker(Protocol):
    """Hands' side of a speaker device: written to by the pipeline, taken from by the device's callback."""

    def write(self, audio: bytes, synthesis: Synthesis) -> None: ...
    def take(self, frames: int) -> bytes: ...


class Playing:
    """Hands' playout as the device drives it."""

    def __init__(self, echo: Echo) -> None:
        self._pull: Pull | None = None
        self.playout = Playout(self._opened, echo, PLAYED_RATE, 1, _unfailing, _unreported)

    def _opened(self, pull: Pull) -> "Playing":
        self._pull = pull
        return self

    def write(self, audio: bytes, synthesis: Synthesis) -> None:
        self.playout.write(audio, synthesis)

    def take(self, frames: int) -> bytes:
        assert self._pull is not None
        return self._pull(None, frames, {}, 0)[0]

    def start_stream(self) -> None: ...
    def stop_stream(self) -> None: ...
    def close(self) -> None: ...


class Written:
    """The speaker before the canceller's reference was what the device takes (5cacbb1e): the canceller is told what is
    written, as it is written, and the device takes it behind what was written before, then silence."""

    def __init__(self, echo: Echo) -> None:
        self._echo = echo
        self._waiting = bytearray()
        self._into = 0.0

    def write(self, audio: bytes, synthesis: Synthesis) -> None:
        self._waiting += audio
        self._echo.played(audio, PLAYED_RATE, 1, (Playhead(synthesis, self._into),))
        self._into += seconds(len(audio), PLAYED_RATE, 1)

    def take(self, frames: int) -> bytes:
        taken = bytes(self._waiting[: 2 * frames])
        del self._waiting[: 2 * frames]
        return taken + bytes(2 * frames - len(taken))


def _unreported(taken: Taken) -> None:
    pass


def _unfailing(error: Exception) -> None:
    raise AssertionError(f"the playout failed: {error}")


def run_room(speaker: Callable[[Echo], Speaker], microphone: int, microphone_late: int = 0) -> list[int]:
    """A reading with each first write of FIRSTS, the speaker's callbacks on tick 0 and every period after; the
    microphone's callback `microphone` ticks after the speaker's, started `microphone_late` ticks after it, and the first
    reading two seconds after the microphone. Each reading's lag: how many ticks after the canceller matched its first
    frame against the microphone that frame reached the speaker's converter, which its echo trails by the room's flight."""
    canceller = EchoCanceller(passing())
    playing = speaker(canceller)
    # The pipeline's writes: each reading a synthesis of its own in 40 ms chunks, the first `first` ticks after the
    # speaker's callback at or after the silence before it.
    readings: list[tuple[int, Synthesis]] = []
    writes: list[tuple[int, bytes, Synthesis]] = []
    at = 2 * TICKS + microphone_late
    size = CHUNK // 2 * 2  # bytes in a 40 ms chunk: 960 samples at 24 kHz
    for first in FIRSTS:
        said = Synthesis("charles", "Hands here.", begun(VirtualClock()))
        start = -(-at // PERIOD) * PERIOD + first
        readings.append((start, said))
        writes += [(start + CHUNK * n, READING[byte : byte + size], said) for n, byte in enumerate(range(0, len(READING), size))]
        at = start + CHUNK * (len(READING) // size + 1) + SILENCE
    end = at + TICKS
    # (tick, order at one tick, what, the write it is)
    events = [(tick, 0, "write", n) for n, (tick, _, _) in enumerate(writes)]
    events += [(tick, 1, "speaker", 0) for tick in range(0, end, PERIOD)]
    events += [(tick, 2, "microphone", 0) for tick in range(microphone_late + microphone + PERIOD + MICROPHONE_LATENCY, end, PERIOD)]
    heapq.heapify(events)
    played = np.zeros(end // 2 + PLAYED_RATE, np.int16)  # what the speaker's converter plays, at 24 kHz
    # The tick each reading's first frame was matched at: the first microphone frame matched with a frame of it.
    matched: dict[Synthesis, int] = {}
    while events:
        tick, _, what, n = heapq.heappop(events)
        match what:
            case "write":
                _, chunk, said = writes[n]
                playing.write(chunk, said)
            case "speaker":
                buffer = np.frombuffer(playing.take(PERIOD // 2), np.int16)
                start = (tick + SPEAKER_LATENCY) // 2
                played[start : start + len(buffer)] = buffer
            case "microphone":
                last = (tick - MICROPHONE_LATENCY) // 3  # 16 kHz sample just past the buffer's end
                for index, reference in enumerate(canceller.heard(QUIET, HEARD_RATE, 1).played):
                    # A frame matched with silence is of no synthesis.
                    for playhead in () if reference is None else reference.playheads:
                        matched.setdefault(playhead.synthesis, 3 * (last - PERIOD // 3 + HEARD_RATE // 100 * index))
            case _:
                raise AssertionError(what)
    # Where each reading's first sound reached the converter.
    return [2 * (start // 2 + int(np.flatnonzero(played[start // 2 :])[0])) - matched[said] for start, said in readings]


@pytest.mark.parametrize("microphone", MICROPHONES)
def test_every_reading_meets_its_echo_where_the_last_did_wherever_its_first_write_falls(microphone: int) -> None:
    """The canceller's reference keeps the speaker device's time through each silence, so a reading's opening meets its
    echo at the lag the last reading's did, the lag DTLN-aec is lined up by. Given to the canceller as it was written
    instead (`Written`), the reference moved against its echo by where the first write fell between the two devices'
    callbacks, and openings came through."""
    lags = run_room(Playing, microphone)
    assert len(set(lags)) == 1, lags


@pytest.mark.parametrize("microphone", MICROPHONES)
def test_a_microphone_started_after_the_speaker_meets_each_echo_where_one_started_with_it_does(microphone: int) -> None:
    """PyAudio starts a stream as it opens it, and a reopen opens the speaker first, so the speaker's sound is held for
    the microphone for as long as the microphone takes to open. Held for good, that reference reached the canceller 0.6 s
    before its echo, which the echo path reads as that much more lag."""
    assert run_room(Playing, microphone, microphone_late=600 * TICKS // 1000) == run_room(Playing, microphone)


def test_a_reference_given_as_it_was_written_moves_against_its_echo_by_where_the_first_write_fell() -> None:
    """What the first test asserts is false of the speaker before it, so it sees what it guards. A write is taken at the
    speaker's next callback and matched at the microphone's, so where it falls between the two moves its reference
    against its echo, here by a period: with the callbacks on one tick there is no between, and nothing to see."""
    assert len(set(run_room(Written, PERIOD // 2))) > 1
