"""Clips fed to the pair as hands' listener feeds them, for the real-pair tests and the measurements behind them
(scripts/measuring.py): [LAW:one-source-of-truth] what a test asserts and what a script measured are cut and heard alike."""

from collections.abc import Generator, Sequence
from concurrent.futures import Future
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

from recordings import Token

from hands.voice import clips, deskdriver, mlxthread, streaming
from hands.voice.clips import Samples
from hands.voice.mlxthread import OnMLX
from hands.voice.streaming import RATE, Closed, Decoded, Ended, Fed, Paired, Session, Since, Spoken

# A turn's clip opens LEAD before its first word and ends `after` past its last, in one of the two shapes a clip takes:
# push-to-talk, let go RELEASE after it, or conversation mode, closed on the STOP_SECS of silence after it.
LEAD = 0.1
RELEASE = 0.2
SHAPES = {"push-to-talk": RELEASE, "conversation-mode": deskdriver.STOP_SECS}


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


# What the microphone hands each listener of a clip at a time, at RATE.
BUFFER = clips.buffer(RATE)


@dataclass(frozen=True)
class Asked:
    """A hearing of the clip open, asked as the listener asks one, at each step of the diarizer's a buffer completes: how
    far into the clip it was asked, in seconds, and what the stream found since the last."""

    at: float
    since: Since


@dataclass(frozen=True)
class Overheard:
    """A clip as `Live` heard it: each hearing of it while it was open, and the clip as it ended."""

    asked: tuple[Asked, ...]
    ended: Ended

    @property
    def open(self) -> Spoken:
        """Every word the hearings found while the clip was open, in the order found, each as its hearing had it."""
        return tuple(said for ask in self.asked for said in ask.since.added)

    @property
    def barge_ins(self) -> list[tuple[float, float]]:
        """Each hearing that would cut hands off: how far into the clip it was asked, and when the speaker who cut was first
        heard there, each in seconds."""
        return [(ask.at, ask.since.barge_in_at) for ask in self.asked if ask.since.barge_in_at is not None]


class Live:
    """One stream of the real pair, fed clips as the listener feeds it, on a session as a run begins one: each buffer a
    call of its own on the MLX thread, as `StreamingRecognizer` gives it, asked at each step a buffer completes, as a
    hearing asks, then given the silence that closes the clip, by the listener's own count (`streaming.Fed`).
    [LAW:no-ambient-temporal-coupling] no call holds the MLX thread longer than one of the listener's, a buffer's decode
    or a clip's close, so a test whose bound fires leaves at most that behind it."""

    def __init__(self, paired: Session) -> None:
        self.stream = streaming.Stream(paired)
        self.fed = Fed()

    def spoken(self, samples: Samples) -> Overheard:
        """A clip of `samples`, heard as the listener hears one."""
        stream, start = self.stream, self.fed.samples
        # The clip opens with no pre-roll: nothing of it before its first buffer.
        mlxthread.call(lambda on: stream.opened(on, samples[:0], start))
        asked = list[Asked]()
        for offset in range(0, len(samples), BUFFER):
            buffer = samples[offset : offset + BUFFER]
            completed = self.fed.given(len(buffer))
            mlxthread.call(lambda on, buffer=buffer: stream.heard(on, buffer))
            asked += [Asked((offset + len(buffer)) / RATE, stream.said())] if completed else []
        silence = self.fed.closing()
        mlxthread.call(lambda on: stream.silence(on, silence))
        return Overheard(tuple(asked), stream.ended())


@dataclass
class Timed:
    """The pair's mlx-audio session, keeping each token it decodes as it is fed since the run began, dated as
    tests/recordings.py's `Token` is: mlx-audio's own alignment, which `Said` leaves out."""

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


@contextmanager
def tapped(pair: Paired) -> Generator[Timed]:
    """The pair restarted, as a run begins one, and its own session tapped in place for the length of the block, then put
    back. A copy of the pair (`dataclasses.replace`) would wrap the session's step again, and only its first decode would
    carry the diarizer's frames.

    [LAW:no-ambient-temporal-coupling] the session is the MLX thread's, so the tap goes on and comes off there, behind any
    feed given before it, and the restart and the tap are one piece: nothing is fed between them, so every token the tap
    dates is dated from the run's start. [LAW:dataflow-not-control-flow] the tap goes on and comes off every time, whatever
    becomes of this block, so the pair every later test uses is never left tapped: the tap is submitted, so a bound that
    breaks off the wait for it cancels nothing, and the untap is given behind it, taking off the tap its future holds, and
    the drain waits for both (tests/drain.py)."""
    tapping = mlxthread.submit(lambda on: _restarted_and_tapped(on, pair))
    try:
        yield tapping.result()
    finally:
        mlxthread.give(lambda _: _untapped(pair, tapping))


def _restarted_and_tapped(on: OnMLX, pair: Paired) -> Timed:
    pair.reset(on)
    tap = Timed(pair.session)
    pair.session = tap
    return tap


def _untapped(pair: Paired, tapping: Future[Timed]) -> None:
    # Behind the tap, so its future is done: a tap that failed fails this too, said as its failure is (`give`).
    tap = tapping.result()
    pair.session = tap.session


@dataclass(frozen=True)
class Tapped:
    """The real pair, its session tapped, as tests/recordings.py's `Dated`: what it decodes, and the tokens dated in it."""

    pair: Paired
    tap: Timed

    def decoded(self, on: OnMLX, samples: Samples) -> Decoded:
        return self.pair.decoded(on, samples)

    def closed(self, on: OnMLX) -> Closed:
        return self.pair.closed(on)

    @property
    def tokens(self) -> Sequence[Token]:
        return self.tap.tokens


def begun(pair: Paired, tap: Timed) -> Tapped:
    """A run of the tapped pair begun anew, as a run begins one: the pair restarted, and the tap's tokens with it, on the
    MLX thread behind anything fed before, so every token the tap dates is dated from this run's start."""
    mlxthread.call(lambda on: _restarted(on, pair, tap))
    return Tapped(pair, tap)


def _restarted(on: OnMLX, pair: Paired, tap: Timed) -> None:
    pair.reset(on)
    tap.tokens.clear()
