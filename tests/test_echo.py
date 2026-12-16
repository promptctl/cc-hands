"""The echo canceller against a room made of arithmetic and against the desk's recorded takes: on DTLN-aec as pinned where
the test is of what the model takes out, and on parts of no inference (tests/fakedtln.py) where it is of what is around
the model."""

import numpy as np
import pytest
from echoes import CANCELLED, NO_ECHO, OPENING, double_talk_onset, replayed, take
from fakedtln import pass_through, silencing

from hands.core.playback import Own
from hands.sessions.wide import begun
from hands.virtualclock import VirtualClock
from hands.voice.clips import RATE, SLOT, Playhead, Reference, Sound, Synthesis
from hands.voice.dtln import Dtln, pretrained
from hands.voice.echo import Cancelled, EchoCanceller, EchoPath, Reading, echo_path

CAPTURE_RATE, REFERENCE_RATE = 16000, 24000

# Two sentences of hands', in two voices, as the speaker played some of each.
ALBA = Playhead(Synthesis("alba", "Hands here.", begun(VirtualClock()), line=Own("Hands here.")), 0.0)
MARY = Playhead(Synthesis("mary", "Turn ended.", begun(VirtualClock()), line=Own("Turn ended.")), 0.5)


def _power_db(audio: bytes) -> float:
    samples = np.frombuffer(audio, np.int16).astype(np.float64)
    return float(10 * np.log10(np.mean(samples**2) + 1e-9))


def _noise(seconds: float, rate: int, seed: int) -> np.ndarray:
    """Noise held below about 4 kHz, as speech through a speaker is: none of it folds over on the way to 16 kHz."""
    white = np.random.default_rng(seed).normal(0, 6000, int(seconds * rate))
    return np.convolve(white, np.ones(6) / 6, mode="same").clip(-32768, 32767).astype(np.int16)


@pytest.mark.outside
def test_the_echo_of_what_the_speaker_played_is_taken_out_of_what_the_microphone_hears() -> None:
    canceller = EchoCanceller(pretrained().stages())
    reference = _noise(6.0, REFERENCE_RATE, seed=1)
    # The room: the speaker's sound 120 ms later at half strength, at the microphone's rate.
    at_microphone = (
        np.interp(np.arange(0, len(reference), REFERENCE_RATE / CAPTURE_RATE), np.arange(len(reference)), reference)
        * 0.5
    )
    echo = np.concatenate([np.zeros(int(0.12 * CAPTURE_RATE)), at_microphone])[: len(at_microphone)].astype(np.int16)
    heard_raw, heard_clean = b"", b""
    # 20 ms buffers on both sides, as the transport writes and captures; the speaker's chunks straddle its frames,
    # 3 samples over and then 3 under, as a cue of any length leaves them.
    reference_bytes, chunk = reference.tobytes(), 2 * int(0.02 * REFERENCE_RATE)
    for index in range(len(echo) // 320):
        start, end = index * chunk + (6 if index % 2 else 0), (index + 1) * chunk + (0 if index % 2 else 6)
        # hands' TTS, whose echo the path is read for: the canceller's output is heard once it is read there.
        canceller.add_reference(reference_bytes[start:end], REFERENCE_RATE, 1, (ALBA,))
        buffer = echo[index * 320 : (index + 1) * 320].tobytes()
        cleaned = canceller.cancel(buffer, CAPTURE_RATE, 1).audio
        assert len(cleaned) == len(buffer)
        if index >= 100:  # after two seconds to learn the room
            heard_raw, heard_clean = heard_raw + buffer, heard_clean + cleaned
    assert _power_db(heard_raw) - _power_db(heard_clean) > 15  # nothing taken out is 0


def test_a_voice_with_nothing_playing_is_heard_as_it_was_said() -> None:
    canceller = EchoCanceller(pass_through())
    voice = _noise(2.0, CAPTURE_RATE, seed=2).tobytes()
    cleaned = b"".join(
        canceller.cancel(voice[start : start + 640], CAPTURE_RATE, 1).audio for start in range(0, len(voice), 640)
    )
    assert abs(_power_db(cleaned[16000:]) - _power_db(voice[16000:])) < 3


def test_a_voice_after_the_speaker_stops_being_written_to_is_heard_as_it_was_said() -> None:
    """The pipeline writes nothing once a reply is interrupted; the canceller's reference goes on, as silence."""
    canceller = EchoCanceller(pass_through())
    reference = _noise(3.0, CAPTURE_RATE, seed=1)
    for index in range(len(reference) // 320):  # the reply, and its echo straight back
        buffer = reference[index * 320 : (index + 1) * 320].tobytes()
        canceller.add_reference(buffer, CAPTURE_RATE, 1, ())
        canceller.cancel(buffer, CAPTURE_RATE, 1)
    voice = _noise(2.0, CAPTURE_RATE, seed=2).tobytes()  # then the user, with nothing more written
    cleaned = b"".join(
        canceller.cancel(voice[start : start + 640], CAPTURE_RATE, 1).audio for start in range(0, len(voice), 640)
    )
    assert abs(_power_db(cleaned[16000:]) - _power_db(voice[16000:])) < 3


def _delayed(capture: bytes) -> bytes:
    """What the canceller passes on of `capture` where it takes nothing out: the same sound, `Dtln.LATENCY` samples later."""
    return (bytes(Dtln.LATENCY * 2) + capture)[: len(capture)]


def test_a_microphone_buffer_of_part_of_a_frame_is_refused() -> None:
    with pytest.raises(ValueError, match="not whole 10 ms frames"):
        EchoCanceller(pass_through()).cancel(bytes(330), CAPTURE_RATE, 1)


def test_a_stereo_microphone_is_refused() -> None:
    with pytest.raises(ValueError, match="2 channels"):
        EchoCanceller(pass_through()).cancel(bytes(1280), CAPTURE_RATE, 2)


def test_the_canceller_counts_frames_heard_with_nothing_playing_and_sound_it_had_to_drop() -> None:
    canceller = EchoCanceller(pass_through())
    canceller.cancel(bytes(640), CAPTURE_RATE, 1)  # two frames, nothing reference
    canceller.add_reference(bytes(320 * 102), CAPTURE_RATE, 1, ())  # 102 frames played to a microphone that takes none
    canceller.cancel(bytes(320), CAPTURE_RATE, 1)
    assert canceller.counts() == {
        "frames": 3,
        "reference_underruns": 2,
        "dropped": 2,
        "slipped": 0,
        "unreached": 0,
        "unread": 0,
    }


def test_reference_held_through_a_whole_second_that_never_needed_it_is_slipped_but_for_one_buffer() -> None:
    """As a speaker started before the microphone leaves it: 30 frames ahead, then one played for every one heard."""
    canceller = EchoCanceller(pass_through())
    canceller.add_reference(bytes(320 * 30), CAPTURE_RATE, 1, ())
    for _ in range(50):  # one second of 20 ms buffers
        canceller.add_reference(bytes(640), CAPTURE_RATE, 1, ())
        canceller.cancel(bytes(640), CAPTURE_RATE, 1)
    assert canceller.counts() == {
        "frames": 100,
        "reference_underruns": 0,
        "dropped": 0,
        "slipped": 28,
        "unreached": 0,
        "unread": 0,
    }
    for _ in range(50):  # the next second holds only the spare buffer, and slips nothing more
        canceller.add_reference(bytes(640), CAPTURE_RATE, 1, ())
        canceller.cancel(bytes(640), CAPTURE_RATE, 1)
    assert canceller.counts() == {
        "frames": 200,
        "reference_underruns": 0,
        "dropped": 0,
        "slipped": 28,
        "unreached": 0,
        "unread": 0,
    }


def test_each_microphone_buffer_comes_with_what_the_speaker_played_against_each_of_its_frames_as_it_was_played() -> (
    None
):
    """What hands keeps of what it said over a clip: the reference frame each 10 ms of the microphone was matched with,
    in the speaker's own format, untouched on the capture thread, where it was hands' TTS; None for anything else."""
    canceller = EchoCanceller(pass_through())
    tone = (
        (8000 * np.sin(2 * np.pi * 440 * np.arange(int(0.02 * REFERENCE_RATE)) / REFERENCE_RATE))
        .astype(np.int16)
        .tobytes()
    )
    canceller.add_reference(tone, REFERENCE_RATE, 1, (ALBA,))
    cancelled = canceller.cancel(bytes(640), CAPTURE_RATE, 1)
    half = len(tone) // 2
    assert cancelled.reference == (
        Reference(tone[:half], REFERENCE_RATE, 1, (ALBA,), True),
        Reference(tone[half:], REFERENCE_RATE, 1, (ALBA,), True),
    )
    # Nothing more played: no TTS. Nor is a cue, nor silence the TTS's voice is on: none of it is hands speaking.
    assert canceller.cancel(bytes(320), CAPTURE_RATE, 1).reference == (None,)
    canceller.add_reference(tone[:half], REFERENCE_RATE, 1, ())
    canceller.add_reference(bytes(half), REFERENCE_RATE, 1, (ALBA,))
    assert canceller.cancel(bytes(640), CAPTURE_RATE, 1).reference == (None, None)


def test_a_frame_made_of_two_buffers_carries_the_syntheses_of_both() -> None:
    canceller = EchoCanceller(pass_through())
    canceller.add_reference(b"\x01\x00" * 150, CAPTURE_RATE, 1, (ALBA,))  # short of a frame: carried
    canceller.add_reference(b"\x01\x00" * 170, CAPTURE_RATE, 1, (MARY,))  # completes it, and the next
    references = canceller.cancel(bytes(640), CAPTURE_RATE, 1).reference
    assert [None if reference is None else reference.playheads for reference in references] == [(ALBA, MARY), (MARY,)]
    assert [None if reference is None else reference.voices for reference in references] == [
        ("alba", "mary"),
        ("mary",),
    ]


def _room(reference: np.ndarray, gain: float) -> np.ndarray:
    """What of `reference`, at REFERENCE_RATE, the microphone hears at CAPTURE_RATE: 68 ms later, spread over the room's taps."""
    at_microphone = np.interp(
        np.arange(0, len(reference), REFERENCE_RATE / CAPTURE_RATE), np.arange(len(reference)), reference
    )
    taps = np.zeros(800)
    taps[[0, 90, 230, 500]] = [1.0, 0.6, -0.4, 0.25]
    room = np.convolve(at_microphone, taps)[: len(at_microphone)]
    return np.concatenate([np.zeros(int(0.068 * CAPTURE_RATE)), room])[: len(at_microphone)] * gain


def _dbfs(level: float, seconds: float, seed: int) -> np.ndarray:
    """Sound at the microphone that is no echo of hands', at `level` dBFS: the room, or a person."""
    noise = _noise(seconds, CAPTURE_RATE, seed).astype(np.float64)
    return noise / np.sqrt(np.mean(noise**2)) * 32768 * 10 ** (level / 20)


def _path_over(path: EchoPath, capture: np.ndarray, reference: np.ndarray | None) -> list[Reading]:
    """Each 10 ms of `capture` at CAPTURE_RATE and `reference` at REFERENCE_RATE, None for no TTS, through `path`, and what it
    read of the echo path after each second. A frame of `reference` that is all silence is no TTS, as `referenced` has it."""
    after: list[Reading] = []
    for frame in range(len(capture) // 160):
        tts = None if reference is None else reference[frame * 240 : (frame + 1) * 240] / 32768
        path.observe(capture[frame * 160 : (frame + 1) * 160] / 32768, None if tts is None or not tts.any() else tts)
        if frame % 100 == 99:
            after.append(path.reading)
    return after


def test_an_echo_of_what_hands_played_reads_as_one_at_another_rate_with_no_resampling() -> None:
    reference = _noise(2.0, REFERENCE_RATE, seed=3).astype(np.float64)
    assert echo_path(_room(reference, 0.1) / 32768, CAPTURE_RATE, reference / 32768).score > 40
    assert echo_path(_dbfs(-50, 2.0, seed=4) / 32768, CAPTURE_RATE, reference / 32768).score < 10


def test_hands_heard_through_the_room_is_an_echo_path_even_quiet_and_a_person_over_it_leaves_it_unread() -> None:
    reference = _noise(6.0, REFERENCE_RATE, seed=3).astype(np.float64)
    echo = _room(reference, 10 ** (-40 / 20))  # the speaker turned well down
    assert _path_over(EchoPath(), echo, reference) == ["there"] * 6
    # A person 25 dB over it hides it (a reading of 7, as low as none): hands' voice is taken to be maybe in what is
    # heard, never none.
    assert _path_over(EchoPath(), echo + _dbfs(-30, 6.0, seed=5), reference) == ["unread"] * 6


def test_the_delay_is_the_echos_lag_while_the_path_is_read_there_and_none_while_it_is_not() -> None:
    reference = _noise(6.0, REFERENCE_RATE, seed=3).astype(np.float64)
    path = EchoPath()
    assert path.delay is None  # unread
    _path_over(path, _room(reference, 0.3), reference)
    assert path.reading == "there"
    assert path.delay is not None
    assert abs(path.delay - round(0.068 * CAPTURE_RATE)) < 0.002 * CAPTURE_RATE
    # The headphones go on: the delay of a path since lost is not the path's.
    _path_over(path, _dbfs(-62, 3.0, seed=6), reference[: 3 * REFERENCE_RATE])
    assert path.reading == "none"
    assert path.delay is None


def test_hands_heard_by_no_microphone_is_no_echo_path_once_two_seconds_of_it_are_read() -> None:
    # In headphones: the microphone hears the room alone while hands plays. A second of it is too short to say so.
    reference = _noise(4.0, REFERENCE_RATE, seed=3).astype(np.float64)
    assert _path_over(EchoPath(), _dbfs(-62, 4.0, seed=6), reference) == ["unread", "none", "none", "none"]


def test_a_person_speaking_over_hands_in_headphones_says_nothing_of_the_echo_path() -> None:
    # Under double talk an echo well down reads as low as none: a loud stretch with a low reading leaves the path as it was.
    reference = _noise(4.0, REFERENCE_RATE, seed=3).astype(np.float64)
    assert _path_over(EchoPath(), _dbfs(-30, 4.0, seed=7), reference) == ["unread"] * 4
    path = EchoPath()
    _path_over(path, _dbfs(-62, 3.0, seed=6), reference[: 3 * REFERENCE_RATE])
    assert _path_over(path, _dbfs(-30, 4.0, seed=7), reference) == ["none"] * 4


def test_the_echo_path_is_read_again_when_hands_is_heard_through_the_room_again() -> None:
    reference = _noise(6.0, REFERENCE_RATE, seed=3).astype(np.float64)
    path = EchoPath()
    _path_over(path, _dbfs(-62, 3.0, seed=6), reference[: 3 * REFERENCE_RATE])
    assert path.reading == "none"
    # The headphones come off mid-reply: the first stretch the room carries hands in says so.
    assert _path_over(path, _room(reference, 0.3), reference) == ["there"] * 6


def test_short_replies_through_the_room_say_there_is_an_echo_path_though_too_short_to_say_there_is_none() -> None:
    reference = _noise(6.0, REFERENCE_RATE, seed=3).astype(np.float64)
    path = EchoPath()
    _path_over(path, _dbfs(-62, 3.0, seed=6), reference[: 3 * REFERENCE_RATE])
    assert path.reading == "none"
    # The speaker unmuted, and hands says the last half second of each two, never three seconds apart: no stretch is
    # half hands, but each carries it through the room.
    short = np.where(np.arange(len(reference)) % (2 * REFERENCE_RATE) >= 3 * REFERENCE_RATE // 2, reference, 0)
    assert _path_over(path, _room(short, 0.3), short) == ["none"] + ["there"] * 5


def test_the_echo_path_is_unread_again_after_hands_plays_nothing_for_three_seconds() -> None:
    reference = _noise(3.0, REFERENCE_RATE, seed=3).astype(np.float64)
    path = EchoPath()
    _path_over(path, _dbfs(-62, 3.0, seed=6), reference)
    assert _path_over(path, _dbfs(-62, 4.0, seed=6), None) == ["none", "none", "unread", "unread"]


def test_with_no_echo_path_read_the_microphone_is_heard_as_it_captured_and_each_reference_says_whether_it_reached() -> (
    None
):
    canceller = EchoCanceller(pass_through())
    reference = _noise(4.0, REFERENCE_RATE, seed=3)
    room = _dbfs(-62, 4.0, seed=6).astype(np.int16)
    voice = (_dbfs(-30, 4.0, seed=8)).astype(np.int16)  # a person, over hands, in headphones
    frames: list[tuple[bytes, Cancelled]] = []
    for index in range(len(room) // 320):
        canceller.add_reference(reference[index * 480 : (index + 1) * 480].tobytes(), REFERENCE_RATE, 1, (ALBA,))
        # Far-end single-talk for 3 s, then the person speaks.
        capture = (room if index < 150 else voice)[index * 320 : (index + 1) * 320].tobytes()
        frames.append((capture, canceller.cancel(capture, CAPTURE_RATE, 1)))
    reached = [
        reference.reached for _, cancelled in frames for reference in cancelled.reference if reference is not None
    ]
    # Unread, hands' voice may be in the microphone; read none, a whole stretch in, it is not.
    assert reached[:200] == [True] * 200
    assert not any(reached[200:])
    # Unread or read none, the person is heard as the microphone captured them, not ducked under hands.
    assert b"".join(cancelled.audio for _, cancelled in frames) == _delayed(b"".join(capture for capture, _ in frames))
    assert (canceller.counts()["unread"], canceller.counts()["unreached"]) == (200, 200)


def _unreached(sound: Sound) -> int:
    return sum(reference is not None and not reference.reached for reference in sound.reference or ())


# The takes below are replayed on parts that take all of the microphone out: what they hold is where the echo path lets the
# canceller cancel, and how much the model takes out is the test above's, and tests/test_echoscore.py's on these takes.


def test_hands_through_the_desks_speaker_never_reads_as_reaching_nothing_and_is_cancelled_within_a_reply_s_opening() -> (
    None
):
    sound = replayed(silencing(), *take(CANCELLED))
    assert _unreached(sound) == 0
    # Unread until a stretch says there is an echo path: hands' first sentence, from 1.24 s, is heard uncancelled for
    # 0.26 s.
    assert _uncancelled_from(sound, 1.24, 4.0) <= 0.3


def test_a_reply_at_the_desk_after_a_pause_is_cancelled_within_its_opening() -> None:
    # Unread again over the 4 s pause, the path is read there 0.46 s into the next reply, at 9.54 s, a person over it: their
    # voice peaks at -133 ms 0.21 s in, higher than the echo, and says nothing of the path.
    sound = replayed(silencing(), *take(OPENING))
    assert _uncancelled_from(sound, double_talk_onset(OPENING), len(sound.cancelled) / 2 / RATE) <= 0.5


def _uncancelled_from(sound: Sound, onset: float, end: float) -> float:
    """How long `sound` is heard as the microphone captured it from `onset`, in seconds, where from then to `end` it is
    heard through the canceller."""
    buffer, per_second = 4 * SLOT, RATE // (2 * SLOT)
    delayed = _delayed(sound.capture)
    cancelled = [
        sound.cancelled[at : at + buffer] != delayed[at : at + buffer] for at in range(0, len(sound.cancelled), buffer)
    ]
    after = cancelled[round(onset * per_second) : round(end * per_second)]
    opened = after.index(True)
    assert all(after[opened:])
    return opened / per_second


def test_hands_echo_20_db_down_under_a_person_never_reads_as_reaching_nothing() -> None:
    # Under double talk an echo well down reads as low as none: the person is loud, so it says nothing of the path.
    echo, reference, playheads = take(CANCELLED)
    person, _, _ = take(NO_ECHO)
    length = min(len(echo), len(person))
    mixed = (echo[:length].astype(np.float64) / 10 + person[:length]).clip(-32768, 32767).astype(np.int16)
    assert _unreached(replayed(silencing(), mixed, reference, playheads)) == 0


def test_hands_in_headphones_is_heard_as_captured_and_reaches_nothing_once_a_stretch_of_it_is_read() -> None:
    sound = replayed(silencing(), *take(NO_ECHO))
    reached = [reference.reached for reference in sound.reference or () if reference is not None]
    # The microphone is heard as captured throughout, the person's lines over hands with it; hands' voice may be in it
    # until a whole stretch shows no echo path, 1.01 s of hands in, and is not from then on.
    assert sound.cancelled == _delayed(sound.capture)
    assert all(reached[:100])
    assert not any(reached[102:])
