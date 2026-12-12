"""Clips fed to the pair as hands' listener feeds them, for the real-pair tests and the measurements behind them
(scripts/measuring.py): [LAW:one-source-of-truth] what a test asserts and what a script measured are cut and heard alike."""

from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from recordings import Token

from hands.voice import deskdriver, mlxthread, streaming
from hands.voice.mlxthread import OnMLX
from hands.voice.streaming import RATE, Ended, Samples, Session, Spoken, steps, through

# A turn's clip opens LEAD before its first word and ends `after` past its last, in one of the two shapes a clip takes:
# push-to-talk, let go RELEASE after it, or conversation mode, closed on the STOP_SECS of silence after it.
LEAD = 0.1
RELEASE = 0.2
SHAPES = {"push-to-talk": RELEASE, "conversation-mode": deskdriver.STOP_SECS}
# 20 ms, as the microphone hands the clip owner each frame.
FRAME_SAMPLES = 320


def turn(audio: Samples, start: float, end: float, after: float) -> Samples:
    """The clip of a turn said from `start` to `end`, in seconds of `audio`, ending `after` past its last word."""
    first, last = int((start - LEAD) * RATE), int((end + after) * RATE)
    # [LAW:no-silent-failure] a slice past either end of the audio would be a shorter or empty clip, quietly; a sample
    # past the end is rounding.
    if first < 0 or last > len(audio) + 1:
        raise ValueError(
            f"a clip from {LEAD} s before its first word to {after} s past its last runs outside the audio's {len(audio) / RATE:.3f} s"
        )
    return audio[first:last]


class Live:
    """One stream of the real pair, fed clips as the listener feeds it: on the MLX thread, 20 ms at a time, each followed
    by the silence `through` says, and closed."""

    def __init__(self, paired: Session) -> None:
        self.stream = streaming.Stream(paired)
        self.fed = 0

    def spoken(self, samples: Samples) -> tuple[Spoken, Ended]:
        """A clip of `samples`: each speaker's words heard while it was open, and the clip as it ended."""
        return mlxthread.call(lambda on: self._spoken(on, samples))

    def _spoken(self, on: OnMLX, samples: Samples) -> tuple[Spoken, Ended]:
        self.stream.opened(on, np.zeros(0, np.float32), self.fed)
        for start in range(0, len(samples), FRAME_SAMPLES):
            self.stream.heard(on, samples[start : start + FRAME_SAMPLES])
        self.fed += len(samples)
        live = self.stream.said().added
        silence = through(self.fed) - self.fed
        self.stream.silence(on, silence)
        self.fed += silence
        return live, self.stream.ended()


@dataclass
class Overheard:
    """The real pair's stream, fed a clip 20 ms at a time as the listener feeds it and asked at every step of the diarizer's
    as a hearing asks: the same calls of the session as Live's, since asking moves only what the next asking counts from.

    Each cut is placed in the audio where it was asked for: how far into the clip the stream had heard, and when the
    speaker who cut was first heard. The stream is asked as it is fed, on the MLX thread the pair was loaded on, as the
    real pair's MLX streams must be, so the place is the same on every machine."""

    stream: streaming.Stream
    samples: int = 0
    barge_ins: list[tuple[float, float]] = field(default_factory=list[tuple[float, float]])

    def held(self, clip: Samples) -> Ended:
        """A clip of `clip`, heard to its end."""
        return mlxthread.call(lambda on: self._held(on, clip))

    def _held(self, on: OnMLX, clip: Samples) -> Ended:
        stream = self.stream
        self.barge_ins.clear()
        stream.opened(on, np.zeros(0, np.float32), self.samples)
        for start in range(0, len(clip), FRAME_SAMPLES):
            piece = clip[start : start + FRAME_SAMPLES]
            stream.heard(on, piece)
            self.samples += len(piece)
            if steps(self.samples) > steps(self.samples - len(piece)):
                since = stream.said()
                self.barge_ins += (
                    [] if since.barge_in_at is None else [((start + len(piece)) / RATE, since.barge_in_at)]
                )
        silence = through(self.samples) - self.samples
        stream.silence(on, silence)
        self.samples += silence
        return stream.ended()


@dataclass
class Timed:
    """The pair's mlx-audio session, keeping each token it decodes as it is fed since the run began, dated as
    tests/recordings.py's `Token` is."""

    session: Any
    tokens: list[Token] = field(default_factory=list[Token])

    def feed(self, samples: Samples) -> Any:
        decoded = self.session.feed(samples)
        self.tokens += [
            (streaming.speaker(delta.speaker), token.start, token.text) for delta in decoded for token in delta.tokens
        ]
        return decoded

    def __getattr__(self, name: str) -> Any:
        # Everything else the pair's close reaches is the session's own.
        return getattr(self.session, name)


@dataclass(frozen=True)
class Tapped:
    """The real pair, its session tapped, as tests/recordings.py's `Dated`: what it decodes, and the tokens dated in it."""

    pair: streaming.Paired
    tap: Timed

    def decoded(self, on: OnMLX, samples: Samples) -> streaming.Decoded:
        return self.pair.decoded(on, samples)

    def closed(self, on: OnMLX) -> streaming.Closed:
        return self.pair.closed(on)

    @property
    def tokens(self) -> Sequence[Token]:
        return self.tap.tokens


@contextmanager
def tapped(pair: streaming.Paired) -> Generator[Callable[[], Tapped]]:
    """What begins a run of the pair, restarted and its session tapped, for the length of the block; the session is put back
    after. Tapped in place: a copy of the pair (`dataclasses.replace`) wraps the session's step again, and only its first
    decode would carry the diarizer's frames."""
    tap = Timed(pair.session)
    pair.session = tap

    def begun() -> Tapped:
        mlxthread.call(pair.reset)
        tap.tokens.clear()
        return Tapped(pair, tap)

    try:
        yield begun
    finally:
        pair.session = tap.session
