"""Only the speaker reference changes between the two rooms."""

import math
from array import array
from collections import deque

import pytest

from echoes import LONG_AND_SLOW, NO_ECHO_OPENING, double_talk_onset, replayed, take

from hands.core.playback import Own
from hands.sessions.wide import begun
from hands.virtualclock import VirtualClock
from hands.voice.clips import RATE, SLOT, Playhead, Reference, Synthesis
from hands.voice.echo import EchoCanceller


def test_rendered_sound_cancels_its_own_delayed_return() -> None:
    # Use speech. A noise suppressor can erase synthetic noise even in the blind control.
    _, output, _ = take(LONG_AND_SLOW)
    speaker = array("h", output[: RATE * 5].tobytes())
    mic = array("h", bytes(2 * 1047))
    mic.extend(round(speaker[i - 960] * 0.57 + speaker[i - 1047] * 0.16) for i in range(1047, len(speaker)))

    def energy(reference: bytes) -> int:
        room = EchoCanceller()
        heard = bytearray()
        for start in range(0, len(mic), SLOT * 2):
            stop = start + SLOT * 2
            at = start / RATE
            room.add_reference(reference[start * 2 : stop * 2], RATE, 1, (), at + 0.050)
            cleaned = room.cancel(mic[start:stop].tobytes(), RATE, 1, at)
            assert cleaned is not None
            heard.extend(cleaned.audio)
        assert len(heard) == len(mic) * 2
        return sum(value**2 for value in array("h", heard)[-2 * RATE :])

    blind = energy(bytes(len(speaker) * 2))
    assert blind > 0
    assert energy(speaker.tobytes()) < blind / 10  # at least 10 dB attributable to the reference alone


def test_the_opening_of_the_second_voice_survives_and_stays_on_the_microphone_clock() -> None:
    # Use the independent microphone from a headphone recording. It contains no
    # copy of this reference. Passing the render alone must never erase that voice.
    mic, reference, positions = take(NO_ECHO_OPENING)
    sound = replayed(mic, reference, positions)
    assert sound.capture == mic[: len(sound.capture) // 2].tobytes()
    first = round(double_talk_onset(NO_ECHO_OPENING) * RATE)
    interval = slice(first * 2, (first + RATE // 4) * 2)
    original = array("h", sound.capture[interval])
    heard = array("h", sound.cancelled[interval])
    energy = sum(sample**2 for sample in original)
    assert energy > 0
    product = sum(a * b for a, b in zip(original, heard, strict=True))
    assert product > 0.5 * math.sqrt(energy * sum(sample**2 for sample in heard))
    assert sum(sample**2 for sample in heard) > energy / 10


class DelayedMic:
    """The native processor's frame delay with the microphone samples unchanged."""

    delay_slots = 3

    def __init__(self) -> None:
        self.pending: deque[bytes] = deque()
        self.reset()

    def reset(self) -> None:
        self.pending = deque([bytes(2 * SLOT)] * self.delay_slots)

    def process(self, mic: bytes, _speaker: bytes) -> bytes:
        self.pending.append(mic)
        return self.pending.popleft()


@pytest.mark.parametrize(
    ("mic_ppm", "speaker_ppm", "missed_render"),
    [(50, 0, None), (-50, 0, None), (0, 50, None), (0, -50, None), (0, 0, 2)],
)
def test_drift_and_speaker_gaps_preserve_captured_audio(
    mic_ppm: int, speaker_ppm: int, missed_render: int | None
) -> None:
    room = EchoCanceller(DelayedMic)
    pcm = bytearray()
    heard = bytearray()
    raw = bytearray()
    # 102 seconds crosses the former 5 ms discontinuity threshold at 50 ppm.
    for index in range(5100 if missed_render is None else 6):
        at = index * 0.020
        if index != missed_render:
            room.add_reference(bytes(4 * SLOT), RATE, 1, (), at * (1 + speaker_ppm / 1e6))
        block = array("h", [index * 2 + 1] * SLOT + [index * 2 + 2] * SLOT).tobytes()
        pcm.extend(block)
        result = room.cancel(block, RATE, 1, at * (1 + mic_ppm / 1e6))
        assert result is not None
        raw.extend(result.capture)
        heard.extend(result.audio)
    delay = 3 * 2 * SLOT
    assert heard == raw == bytes(delay) + pcm[:-delay]
    assert room.counts()["resets"] == 0
    if missed_render is not None:
        assert room.counts()["reference_underruns"] == 2


class Probe:
    delay_slots = 0

    def __init__(self) -> None:
        self.frames: list[tuple[bytes, bytes]] = []
        self.resets = 0

    def reset(self) -> None:
        self.frames.clear()
        self.resets += 1

    def process(self, mic: bytes, speaker: bytes) -> bytes:
        self.frames.append((mic, speaker))
        return mic


def test_split_callbacks_keep_pcm_order_and_device_delay_through_small_jitter() -> None:
    probe = Probe()
    room = EchoCanceller(lambda: probe)
    output = array("h", range(320)).tobytes()
    mic = array("h", range(-320, 0)).tobytes()
    room.add_reference(output[:160], RATE, 1, (), 2.040)
    assert room.cancel(mic[:160], RATE, 1, 2.000) is None
    room.add_reference(output[160:], RATE, 1, (), 2.046)
    result = room.cancel(mic[160:], RATE, 1, 2.006)
    assert result is not None
    assert result.at == 2.0
    assert result.audio == result.capture == mic
    silence = bytes(2 * SLOT)
    assert probe.frames == [(mic[:320], silence), (mic[320:], silence)]
    _ = room.cancel(bytes(640), RATE, 1, 2.020)
    _ = room.cancel(bytes(640), RATE, 1, 2.040)
    assert probe.frames[2:] == [
        (silence, silence),
        (silence, silence),
        (silence, output[:320]),
        (silence, output[320:]),
    ]


def test_a_gap_discards_the_pending_partial_input_and_the_old_render() -> None:
    probe = Probe()
    room = EchoCanceller(lambda: probe)
    room.add_reference(b"\x01\x00" * 480, 48000, 1, (), 1.02)
    assert room.cancel(b"\x02\x00" * 80, RATE, 1, 1.0) is None
    fresh = b"\x03\x00" * SLOT
    result = room.cancel(fresh, RATE, 1, 3.0)
    assert result is not None
    assert (result.at, result.audio, result.capture, result.reference) == (3.0, fresh, fresh, (None,))
    assert probe.frames == [(fresh, bytes(320))]
    assert room.counts() == {"frames": 1, "reference_underruns": 1, "dropped": 1, "resets": 1}


def test_stereo_speaker_and_mono_microphone_keep_independent_rates() -> None:
    probe = Probe()
    room = EchoCanceller(lambda: probe)
    output = array("h", [3000, -1000] * 882).tobytes()
    mic = array("h", [2000] * 320).tobytes()
    room.add_reference(output, 44100, 2, (), 0.020)
    result = room.cancel(mic, RATE, 1, 0.020)
    assert result is not None
    assert len(probe.frames) == 2
    assert probe.frames[1] == (mic[320:], array("h", [1000] * SLOT).tobytes())
    assert result.audio == mic


def test_speech_completed_by_silence_keeps_its_playhead_only_on_the_spoken_slot() -> None:
    room = EchoCanceller(Probe)
    word = Playhead(Synthesis("alba", "Hello", begun(VirtualClock()), line=Own("Hello")), 0.0)
    spoken = b"\x01\x00" * 240
    room.add_reference(spoken, 48000, 1, (word,), 1.000)
    room.add_reference(bytes(1440), 48000, 1, (), 1.005)
    result = room.cancel(bytes(1920), 48000, 1, 1.0)
    assert result is not None
    assert result.reference == (Reference(spoken + bytes(480), 48000, 1, (word,)), None)


def test_a_render_break_survives_a_partial_callback_and_an_expired_first_slot() -> None:
    after = Probe()
    rooms = iter((after,))
    room = EchoCanceller(lambda: next(rooms))
    room.add_reference(bytes(480), 24000, 1, (), 1.0)
    _ = room.cancel(bytes(960), 48000, 1, 1.0)
    # New output arrives in fragments. The first complete slot is too old by the next capture.
    room.add_reference(bytes(160), RATE, 1, (), 0.999)
    fresh = b"\x03\x00" * SLOT
    room.add_reference(bytes(160) + fresh, RATE, 1, (), 1.004)
    _ = room.cancel(bytes(960), 48000, 1, 1.01)
    assert after.resets == 0
    assert after.frames[-1] == (bytes(320), fresh)


def test_jitter_across_a_half_slot_does_not_skip_or_repeat_audio() -> None:
    probe = Probe()
    room = EchoCanceller(lambda: probe)
    for index in range(6):
        at = 1 + index * 0.020
        render = at + 0.005 + (0.000005 if index % 2 else -0.000005)
        room.add_reference(bytes([index + 1]) * 640, RATE, 1, (), render)
        _ = room.cancel(bytes(640), RATE, 1, at)
    assert [ref[0] for _, ref in probe.frames] == [1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6]
    assert probe.resets == 0


def test_a_future_playback_gap_keeps_the_reference_already_playing() -> None:
    probe = Probe()
    room = EchoCanceller(lambda: probe)
    for index, at in enumerate((1.0, 1.02, 1.06), start=1):
        room.add_reference(bytes([index]) * 640, RATE, 1, (), at)
    for at in (1.0, 1.02, 1.04):
        _ = room.cancel(bytes(640), RATE, 1, at)
    assert [ref[0] for _, ref in probe.frames] == [1, 1, 2, 2, 0, 0]
    assert probe.resets == 0
    _ = room.cancel(bytes(640), RATE, 1, 1.06)
    assert probe.resets == 0
    assert [ref[0] for _, ref in probe.frames] == [1, 1, 2, 2, 0, 0, 3, 3]
