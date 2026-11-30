"""Acoustic echo cancellation: the speaker's sound taken back out of what the Mac's microphone hears.

With speakers on, the room carries every reply to the microphone. DTLN-aec (`hands.voice.dtln`) is told what the speaker
plays, the far-end or reference signal, delayed by how long after it the echo reaches the microphone, and takes the echo
of it out of every microphone buffer, the near-end signal, while a person's voice over it stays. On the twelve takes of
tests/fixtures (scripts/measure-echo.py) it leaves a person's words where WebRTC's AEC3, the canceller it replaced,
ducked 7 of 101 of them under hands' voice.
"""

import threading
from collections import deque
from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np
import soxr
from livekit import rtc

from hands.voice.clips import Playhead, Reference
from hands.voice.dtln import MAX_DELAY, SAMPLE_RATE, Dtln, Stages

# The canceller works on 10 ms frames, in both directions.
_FRAMES_PER_SECOND = 100

SAMPLE_BYTES = 2  # 16-bit, as the transport opens both streams

# The most reference held for the microphone to take, in 10 ms frames: a ring buffer's capacity, for a microphone that
# has stopped taking frames, as on a Mac with no input device.
_HELD_FRAMES = 100

# How often the reference held is trimmed back to what the microphone needs, in microphone frames: once a second.
_SLIP_WINDOW = 100

# Reference kept spare at the tightest moment of a window, in frames: one 20 ms buffer of either device, for a callback
# that comes late.
_SPARE_FRAMES = 2


# The stretch the echo path is read over, in 10 ms frames, and how often: 2 s, four times a second. Over one 2 s stretch
# hands played in, the reading below was 42.9 to 81.6 at the desk with its speaker on
# (tests/fixtures/hands_cancelled_and_another.flac) and 4.2 to 7.8 in headphones (hands_no_echo_and_another.flac); over
# 1 s, the speaker's dipped to 9.1. Read every 0.25 s, the desk's speaker reads there 0.46 s into a reply after a pause
# (hands_over_an_opening.flac), hands' voice heard uncancelled until then.
_PATH_FRAMES = 200
_PATH_HOP = 25

# The shortest stretch read, in 10 ms frames, as a canceller starts: 1 s, the most the reference and its echo may be
# apart (`_MAX_PATH_DELAY_SECONDS`). It can say there is an echo path, 0.28 s into a canceller's first reply at the desk where a whole
# stretch took 0.78 s; only a whole stretch, as fitted, says there is none. In headphones, every stretch of 1 to 2 s on
# both takes read 6.0 at most, far under `_ECHO_PATH`. A canceller made mid-reply, at a reopen,
# hears that reply uncancelled for this second at least.
_LEAST_FRAMES = 100

# The reading at least, where hands' voice reached the microphone: the GCC-PHAT of what the microphone captured against
# what the speaker played, its peak over its RMS. Between the two takes' 7.8 and 42.9; with the echo 30 dB down, far-end
# single-talk still read 49 to 73. Fitted on one room, 13 stretches of each.
_ECHO_PATH = 20.0

# Where the echo path is looked for, in Hz, where speech carries; and how far apart in time, in seconds, the reference
# and its echo may be, either way: 68 ms at the desk, and at a reopen the reference can come as late as all of it the
# canceller holds (`_HELD_FRAMES`).
_PATH_BAND = (200.0, 4000.0)
_MAX_PATH_DELAY_SECONDS = MAX_DELAY / SAMPLE_RATE

# How loud the microphone is, at most, over far-end single-talk, a stretch whose low reading says no echo reached it: hands in
# headphones -60 to -61.5 dBFS, the room alone -63, a person speaking -26 to -34. Under double talk an echo 20 dB down
# reads 7 to 9, as low as none, so a stretch a person spoke in says nothing either way.
_SINGLE_TALK_MAX_DBFS = -45.0

# How long, in 10 ms frames, hands plays nothing before the echo path is unread again, as it is when the canceller is
# made: 3 s, so a speaker unmuted or turned up between replies is read again, not taken for headphones, and one muted or
# headphones put on are not taken for the desk: a path kept there over the pause ducks a person under hands' voice, and,
# a person loud over it, is never read none, so they never cut hands off. The desk pays the opening of each reply after
# a pause, heard uncancelled until a stretch reads there.
_FORGET_FRAMES = 300

# [LAW:types-are-the-program] what is known of the echo path: unread, no stretch of hands' voice since the canceller was
# made or since hands last played nothing for `_FORGET_FRAMES`; there; or none.
type Reading = Literal["unread", "there", "none"]

# What a canceller counts over its life: microphone frames through it; of those, the ones that found no reference held,
# matched with silence; frames the speaker's device took, silence included, dropped unheard because the
# microphone had stopped taking them (how much of the device's sound was silence is the speaker's own `unwritten`);
# frames slipped, held through a whole window that never needed them; and frames hands' TTS played in that were passed on
# as captured, with the echo path read as none, or unread: hands' voice heard uncancelled, if it reached the microphone.
COUNTS = ("frames", "reference_underruns", "dropped", "slipped", "unreached", "unread")


def frame_bytes(sample_rate: int, channels: int) -> int:
    """The size of one 10 ms frame, the canceller's unit in both directions."""
    return sample_rate // _FRAMES_PER_SECOND * channels * SAMPLE_BYTES


def seconds(length: int, sample_rate: int, channels: int) -> float:
    """How long `length` bytes of 16-bit sound at `sample_rate` over `channels` play."""
    return length / (sample_rate * channels * SAMPLE_BYTES)


@dataclass(frozen=True)
class Cancelled:
    """A microphone buffer through the canceller: `audio`, with the speaker's echo taken out, `Dtln.LATENCY` behind the
    microphone; and `reference`, the reference each of its 10 ms frames was matched with, as the canceller was given it, the
    microphone's own moment. They are the same length, frame for frame, but `audio` is the sound from that far before."""

    audio: bytes
    reference: tuple[Reference | None, ...]


class Echo(Protocol):
    """What the transport asks of an echo canceller: told what the speaker plays, it cleans what the microphone hears."""

    def add_reference(self, audio: bytes, sample_rate: int, channels: int, playheads: tuple[Playhead, ...]) -> None: ...
    def cancel(self, audio: bytes, sample_rate: int, channels: int) -> Cancelled: ...
    def counts(self) -> dict[str, int]: ...


def referenced(reference: rtc.AudioFrame, playheads: tuple[Playhead, ...], reached: bool) -> Reference | None:
    """The frame of reference as hands' TTS, kept as given, where it carries TTS audio: a synthesis it is of, and sound;
    None for silence, a cue, or the speaker's own padding. Only a frame of TTS is copied, on the capture thread."""
    match playheads:
        case ():
            return None
        case _:
            audio = bytes(reference.data.cast("B"))
            return (
                None
                if audio.count(0) == len(audio)
                else Reference(audio, reference.sample_rate, reference.num_channels, playheads, reached)
            )


def mono(audio: bytes, channels: int) -> np.ndarray:
    """16-bit audio over `channels` as one channel of samples from -1 to 1."""
    return np.frombuffer(audio, np.int16).reshape(-1, channels).mean(axis=1) / 32768


@dataclass(frozen=True)
class Peak:
    """Where the echo of the speaker's sound is in the microphone's: how far above chance (`score`), and how long after
    the speaker played it (`delay`, in seconds, from one sample to `_MAX_PATH_DELAY_SECONDS`)."""

    score: float
    delay: float


def echo_path(capture: np.ndarray, rate: int, reference: np.ndarray) -> Peak:
    """Where the echo of `reference` is in `capture`, at `rate`, the same stretch of time each at its own
    rate: the GCC-PHAT of the two in `_PATH_BAND`, within `_MAX_PATH_DELAY_SECONDS` either way, its peak over its RMS. The phase
    transform weighs every frequency alike, so the room, which spreads an echo over many delays, still leaves one peak.
    Zero-padded to twice the stretch, so no delay wraps round onto another, each side's bin k is the same frequency at
    either rate, and the two spectra are multiplied bin by bin with no resampling."""
    size = 2 * len(capture)
    capture_spectrum, reference_spectrum = np.fft.rfft(capture, size), np.fft.rfft(reference, 2 * len(reference))
    bins = min(len(capture_spectrum), len(reference_spectrum))
    cross = np.zeros(len(capture_spectrum), complex)
    cross[:bins] = capture_spectrum[:bins] * np.conj(reference_spectrum[:bins])
    frequency = np.fft.rfftfreq(size, 1 / rate)
    band = (frequency >= _PATH_BAND[0]) & (frequency <= _PATH_BAND[1]) & (np.abs(cross) > 0)
    gcc = np.fft.irfft(np.where(band, cross / np.where(band, np.abs(cross), 1), 0), size)
    max_delay = round(_MAX_PATH_DELAY_SECONDS * rate)
    # Chance is read over the delays either way, the echo's peak over those it can have: an echo trails what the speaker
    # played, never leads it or lands with it, so a higher peak at delay 0 or before, as a person speaking read 33.5 at
    # -133 ms over hands' opening (hands_over_an_opening.flac), is not the path, and must not hide the one that is.
    spread = float(np.sqrt(np.mean(np.concatenate((gcc[: max_delay + 1], gcc[size - max_delay :])) ** 2)))
    at = 1 + int(np.abs(gcc[1 : max_delay + 1]).argmax())
    # Nothing in the band on either side, as digital silence captured: no higher above chance than nothing.
    return Peak(float(np.abs(gcc[at])) / spread if spread else 0.0, at / rate)


class EchoPath:
    """Whether hands' voice reaches the microphone, read off the last `_PATH_FRAMES` of what it captured and what the
    speaker played, every `_PATH_HOP`: a fact of the speaker and the room, not of any clip, so it is read wherever hands
    plays, not only in the stretch a clip holds.

    A reading is evidence about the stretch it read, so a canceller starts unread, and is unread again once hands has
    played nothing for `_FORGET_FRAMES`: whatever was read before the pause, a speaker may have been unmuted or
    headphones put on in it. The evidence is asymmetric as the costs are: a path taken for none sends hands' own words as
    a person's, one taken for there ducks a person under hands'. So any stretch hands played in that reads `_ECHO_PATH`
    or more says there is one, and only far-end single-talk says there is none: a whole stretch hands played at least half of
    reading under it, the microphone under `_SINGLE_TALK_MAX_DBFS` over it. Any other, a person speaking over hands, says nothing. A
    path that comes while it is read as none, a speaker unmuted mid-reply, is read at the next hop, up to `_PATH_HOP` of
    hands heard as captured. The capture thread alone touches it."""

    def __init__(self) -> None:
        self.reading: Reading = "unread"
        # How long after the speaker played it hands' voice was last read in the microphone, in samples at `SAMPLE_RATE`.
        self._delay_samples = 0
        self._capture: deque[np.ndarray] = deque(maxlen=_PATH_FRAMES)
        # Each frame the speaker played TTS in; None where it played none, made silence at the TTS's rate when read.
        self._reference: deque[np.ndarray | None] = deque(maxlen=_PATH_FRAMES)
        self._frames = 0
        self._frames_without_reference = 0

    def observe(self, capture: np.ndarray, reference: np.ndarray | None) -> None:
        """Take one 10 ms frame of the microphone, mono, and what the speaker played of hands' TTS with it, mono, or None
        where it played none."""
        self._capture.append(capture)
        self._reference.append(reference)
        self._frames += 1
        self._frames_without_reference = 0 if reference is not None else self._frames_without_reference + 1
        # [LAW:dataflow-not-control-flow] every hop is read once the shortest stretch (`_LEAST_FRAMES`) is heard; a stretch
        # hands played none of reads as saying nothing.
        if self._frames % _PATH_HOP == 0 and len(self._capture) >= _LEAST_FRAMES:
            peak, single_talk = self._read()
            echoed = peak.score >= _ECHO_PATH
            self.reading = _verdict(self.reading, echoed, single_talk)
            self._delay_samples = round(peak.delay * SAMPLE_RATE) if echoed else self._delay_samples
        self.reading = "unread" if self._frames_without_reference >= _FORGET_FRAMES else self.reading

    @property
    def delay(self) -> int | None:
        """Where the reference is lined up with its echo, in samples: the delay the last stretch that read there put it at.
        [LAW:one-source-of-truth] None whenever the path is not read there, so it is never the delay of a path since lost."""
        return self._delay_samples if self.reading == "there" else None

    def _read(self) -> tuple[Peak, bool]:
        """The stretch's reading, nothing above chance where hands played none of it, and whether it was far-end single-talk:
        the stretch whole, hands played at least half of it, and the microphone was quiet over it."""
        tts = [frame for frame in self._reference if frame is not None]
        if not tts:
            return Peak(0.0, 0.0), False
        capture = np.concatenate(self._capture)
        single_talk = (
            len(self._capture) == _PATH_FRAMES
            and 2 * len(tts) >= _PATH_FRAMES
            and float(np.mean(capture**2)) < 10 ** (_SINGLE_TALK_MAX_DBFS / 10)
        )
        silence = np.zeros(len(tts[0]))
        reference = np.concatenate([silence if frame is None else frame for frame in self._reference])
        return echo_path(capture, len(self._capture[0]) * _FRAMES_PER_SECOND, reference), single_talk


def _verdict(was: Reading, echoed: bool, single_talk: bool) -> Reading:
    """What is known of the echo path, given what was and a stretch: one that reads `_ECHO_PATH` at a delay an echo has says
    there is one; any other over far-end single-talk says there is none; any other leaves it as it was."""
    return "there" if echoed else "none" if single_talk else was


class EchoCanceller:
    """DTLN-aec, with its reference paced by the microphone's clock.

    The canceller expects one frame of reference for every frame of microphone, as a device that plays and records at once
    gives them. The speaker's device gives its every frame, silence included, as it takes it
    (`hands.voice.microphone.Playout`), on a clock of its own, so what it plays is held, and each microphone frame takes
    the next frame of it, or silence when there is none.

    How much is held is how far the reference delays its echo, and past the two devices' latencies it reaches the canceller
    after the echo it would cancel. DTLN-aec is told how far, the echo path's delay (`EchoPath.delay`), and reads the reference
    that far back. The speaker starts before the microphone at a reopen, and its clock may run fast against the
    microphone's, and either leaves frames held that no microphone frame needs. Held through a whole window, they are
    surplus, and are slipped: dropped, as a jitter buffer drops samples between two clocks.

    What it hears trails the microphone by `Dtln.LATENCY`, whichever it takes, cleaned or as captured, so the two never
    jump when the echo path's reading changes.

    The model is the `stages` it is given: at the desk the one pretrained (`hands.voice.dtln.pretrained`).
    """

    def __init__(self, stages: Stages) -> None:
        # [LAW:locality-or-seam] the canceller runs the model it is given and never reaches for one's files: the voice is
        # built with the model (`hands.voice.pipeline.build_voice`), and a test of what is around it gives one of no inference.
        self._dtln = Dtln(stages)
        # The microphone as captured, held back as far as DTLN-aec holds what it cleans, so that what is heard moves from
        # one to the other with the echo path's reading and neither jumps. Silence for the first of it.
        self._line = bytes(Dtln.LATENCY * SAMPLE_BYTES)
        # The last frames of the reference in the speaker's own rate, as many as `_sixteen` resamples round one.
        self._context: list[np.ndarray] = []
        # [LAW:single-enforcer] the one reading of whether hands' voice reaches the microphone; each reference says it.
        self._path = EchoPath()
        # The speaker's audio short of a whole frame, carried to its next buffer, with the syntheses in it. The speaker's
        # device callback alone touches them.
        self._remainder = b""
        self._remainder_playheads: tuple[Playhead, ...] = ()
        # [LAW:no-shared-mutable-globals] written by the speaker's device callback, taken by the microphone's capture
        # thread, under the one lock; a ring buffer, so the oldest goes first when nothing takes it.
        self._held: deque[tuple[rtc.AudioFrame, tuple[Playhead, ...]]] = deque(maxlen=_HELD_FRAMES)
        self._holding = threading.Lock()
        # The fewest frames left held after a microphone frame took one, over the window so far, and the frames taken
        # in it. The capture thread alone touches them, under the lock.
        self._least = _HELD_FRAMES
        self._taken = 0
        # The reference's format, from the speaker's first buffer; silence is made in it until then.
        self._format = (16000, 1)
        # [LAW:nothing-unseen] the canceller's own decisions, read onto the microphone's event as it is let go of.
        # Each is written by one thread: `frames` and `reference_underruns` by the capture thread, `dropped` and `slipped` under the lock.
        self._counts: dict[str, int] = dict.fromkeys(COUNTS, 0)

    def add_reference(self, audio: bytes, sample_rate: int, channels: int, playheads: tuple[Playhead, ...]) -> None:
        """Hold sound as the speaker's device takes it, silence included, for the microphone frames that hear its echo,
        each frame with the `playheads` of hands' TTS in the buffer it came from, and the first with those carried into
        it: each synthesis, where in it the buffer began, so a frame is placed in its synthesis to within one buffer."""
        size = frame_bytes(sample_rate, channels)
        pending = self._remainder + audio
        whole = len(pending) - len(pending) % size
        carried = tuple(dict.fromkeys((*self._remainder_playheads, *playheads))) if self._remainder else playheads
        frames = [
            (
                rtc.AudioFrame(pending[start : start + size], sample_rate, channels, sample_rate // _FRAMES_PER_SECOND),
                carried if start == 0 else playheads,
            )
            for start in range(0, whole, size)
        ]
        self._remainder = pending[whole:]
        self._remainder_playheads = carried if whole == 0 else playheads
        with self._holding:
            self._counts["dropped"] += max(0, len(self._held) + len(frames) - _HELD_FRAMES)
            self._held.extend(frames)
            self._format = (sample_rate, channels)

    def cancel(self, audio: bytes, sample_rate: int, channels: int) -> Cancelled:
        """A microphone buffer with the speaker's echo taken out, and what it was matched with; the same length, of whole
        10 ms frames."""
        size = frame_bytes(sample_rate, channels)
        # [LAW:no-silent-failure] the microphone is opened on 20 ms buffers; any other length is a stream opened wrong.
        if len(audio) % size:
            raise ValueError(f"a microphone buffer of {len(audio)} bytes is not whole 10 ms frames at {sample_rate} Hz")
        # DTLN-aec was trained on one channel of sound at `SAMPLE_RATE`, which is what Pipecat opens the microphone at.
        if (sample_rate, channels) != (SAMPLE_RATE, 1):
            raise ValueError(f"the microphone is {channels} channels at {sample_rate} Hz, not one at {SAMPLE_RATE} Hz")
        cleaned, references = bytearray(), list[Reference | None]()
        for start in range(0, len(audio), size):
            # [LAW:dataflow-not-control-flow] every microphone frame is matched with one frame of reference, and goes
            # through DTLN-aec at the echo path's delay, which runs the model only where there is one and restarts it
            # where it is read again (`hands.voice.dtln.Dtln`); the echo path says which of the two is heard.
            reference, playheads = self._next_reference()
            capture = audio[start : start + size]
            # The echo path as the frame came: read at a hop, it changes at a frame's edge, never within one, and the
            # delay is the one of that reading. Unread, hands' voice may be in the frame, so its reference says it reached.
            reading, delay = self._path.reading, self._path.delay
            tts = referenced(reference, playheads, reading != "none")
            sixteen = self._sixteen(reference)
            self._path.observe(mono(capture, channels), None if tts is None else sixteen)
            references.append(tts)
            # Only an echo path read there has anything to take out: a canceller told of an echo that is not there takes out
            # what it takes for one, and a person cutting in over a reply's opening in headphones keeps the path unread.
            # What the microphone captured is heard as it was.
            microphone = mono(capture, channels).astype(np.float32)
            without = self._dtln.cancel(microphone, sixteen, delay)
            line = self._line + capture
            as_captured, self._line = line[:size], line[size:]
            cleaned += (
                np.clip(np.rint(without * 32768), -32768, 32767).astype(np.int16).tobytes()
                if reading == "there"
                else as_captured
            )
            self._counts["unreached"] += tts is not None and reading == "none"
            self._counts["unread"] += tts is not None and reading == "unread"
        self._counts["frames"] += len(audio) // size
        return Cancelled(bytes(cleaned), tuple(references))

    def counts(self) -> dict[str, int]:
        """What the canceller has done so far, by the names in COUNTS."""
        return dict(self._counts)

    def _sixteen(self, reference: rtc.AudioFrame) -> np.ndarray:
        """The frame of reference at `SAMPLE_RATE`, one channel. A speaker at another rate (24 kHz for the TTS) is resampled
        with the frame before and the one after it round it, and what is given is the one before: 10 ms behind the speaker,
        where a streaming resampler gives its sound in bursts that move it against the microphone's by as much as 30 ms. At
        `SAMPLE_RATE` the frame is given as it is. Either way the echo path reads its delay off this stream, so the delay is
        the one that stream has.

        [LAW:single-enforcer] it is this stream the echo path reads its delay from and DTLN-aec is given, so the delay is the
        one the model needs."""
        samples = mono(bytes(reference.data.cast("B")), reference.num_channels).astype(np.float32)
        if reference.sample_rate == SAMPLE_RATE:
            return samples
        self._context = [*(frame for frame in self._context[-2:] if len(frame) == len(samples)), samples]
        window = np.concatenate([np.zeros(len(samples), np.float32)] * (3 - len(self._context)) + self._context)
        length = len(samples) * SAMPLE_RATE // reference.sample_rate
        return soxr.resample(window, reference.sample_rate, SAMPLE_RATE)[length : 2 * length].astype(np.float32)

    def _next_reference(self) -> tuple[rtc.AudioFrame, tuple[Playhead, ...]]:
        with self._holding:
            taken = self._held.popleft() if self._held else None
            self._slip()
            rate, channels = self._format
        match taken:
            case (rtc.AudioFrame(), _):
                return taken
            case None:
                self._counts["reference_underruns"] += 1
                return rtc.AudioFrame.create(rate, channels, rate // _FRAMES_PER_SECOND), ()

    def _slip(self) -> None:
        # [LAW:dataflow-not-control-flow] every window ends in a slip; with nothing surplus, it slips no frames.
        self._least = min(self._least, len(self._held))
        self._taken += 1
        if self._taken == _SLIP_WINDOW:
            surplus = max(0, self._least - _SPARE_FRAMES)
            for _ in range(surplus):
                self._held.popleft()
            self._counts["slipped"] += surplus
            self._least, self._taken = _HELD_FRAMES, 0
