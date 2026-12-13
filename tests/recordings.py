"""What the real pair decoded for a run, kept and served again: the fake of `streaming.Session`, so the logic that reads the
pair (`streaming.Stream`) is tested without it. [LAW:one-source-of-truth] a recording is made one way, by `Recorder` on the
real pair in a `real` case that passed (`pytest --record-decodes`), and read one way, by `Replay`.

A recording is the pair's answers by the run's position, in samples fed: what each feed that decoded something returned, with
the tokens mlx-audio dated in it, and what each close returned, with the loudness of the audio fed since the close before it.
It holds no samples, so a run fed other audio than it was made from (a changed fixture, a clip cut elsewhere, a canceller that
cleans a take otherwise) fails naming the recording at its next close, and a run fed the same audio in other feeds than it was
made from fails too: a feed ending where none did, with a decode recorded before it, would be served nothing it should have.

A recording is made under the tree's `key`, all that the pair's answers depend on but the audio, and served only under it: a
pin, a lock or a setting of the session's moved makes every recording made before it fail naming the command that makes it
again, never a pass on what the pair answered before."""

import functools
import json
import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Protocol, TypedDict, cast

from numpy import concatenate, float32, zeros

from hands.voice import hub, streaming
from hands.voice.mlxthread import OnMLX
from hands.voice.streaming import Active, Closed, Decoded, Said, Samples, Session

RECORDINGS = Path(__file__).parent / "fixtures" / "decodes"
# A close holds the audio fed since the close before it as the loudness of each WINDOW of it: the RMS of its samples, in steps
# of the 16-bit sample the microphone gives.
WINDOW = streaming.RATE // 10
# How far a window's loudness may move and still be the audio a recording was made from. The desk's canceller runs on TFLite,
# whose float output moves with the OS's maths library: macOS 27.2.1 moved it off what the same Mac gave on 2026-12-08, where
# a CI runner gave the same. TFLite's other kernels (XNNPACK off) moved a 20 ms buffer's loudness by up to 12.7 steps over
# three takes, and the real pair decoded every word and barge-in of them the same. A changed fixture, clip or canceller moves
# it by far more.
DRIFT = 32
# No samples, the audio of a stretch nothing was fed in.
NOTHING: Samples = zeros(0, float32)
# The libraries that run the pair, each at the version the run has installed.
RUN_BY = ("mlx", "mlx-metal", "mlx-audio")
MAKE_AGAIN = "pytest --record-decodes"

# A token the pair decoded: its speaker, when it starts in seconds of the run, and its text. mlx-audio's own alignment,
# which `Said` leaves out and hands does not read: the harness of tests/echoscore.py dates words by it.
type Token = tuple[int, float, str]


class Dated(Session, Protocol):
    """A run's session that also says the tokens it has decoded since the run began, dated."""

    @property
    def tokens(self) -> Sequence[Token]: ...


@functools.cache
def key() -> tuple[str, ...]:
    """What the pair answers depends on besides the audio fed, as the tree has it: the weights, the libraries that run them, and
    what hands makes the session with, each read where it is set. [LAW:one-source-of-truth] the tests' pair is loaded with
    these settings (conftest's `pair`)."""
    return (
        *(pin.what for pin in hub.GROUPS["streaming"]),
        *(f"{library} {version(library)}" for library in RUN_BY),
        f"preset {streaming.PRESET}",
        f"lookahead {streaming.LOOKAHEAD}",
        f"hangover_chunks {streaming.HANGOVER_CHUNKS}",
    )


@dataclass(frozen=True)
class Feed:
    """What the feed that ended `end` samples into the run decoded, and the tokens dated in it."""

    end: int
    decoded: Decoded
    tokens: tuple[Token, ...]


@dataclass(frozen=True)
class Close:
    """What the close `end` samples into the run returned, and the loudness of each WINDOW of the audio fed since the close
    before it."""

    end: int
    loudness: tuple[int, ...]
    closed: Closed


@dataclass(frozen=True)
class Recording:
    """Every feed that decoded anything and every close of a run, how many samples the run was fed in all, and the `key` it
    was made under."""

    key: tuple[str, ...]
    feeds: tuple[Feed, ...]
    closes: tuple[Close, ...]
    total: int

    def text(self) -> str:
        """One line a feed or a close, so a change to a recording is a change to a line."""
        feeds = [
            [
                feed.end,
                [[said.speaker, said.text] for said in feed.decoded.words],
                [[active.speaker, active.frame] for active in feed.decoded.active],
                [list(token) for token in feed.tokens],
            ]
            for feed in self.feeds
        ]
        closes = [
            [
                close.end,
                list(close.loudness),
                sorted(close.closed.speakers),
                [[said.speaker, said.text] for said in close.closed.words],
            ]
            for close in self.closes
        ]
        feeds_text, closes_text = ",\n".join(map(json.dumps, feeds)), ",\n".join(map(json.dumps, closes))
        return f'{{"key": {json.dumps(self.key)},\n"total": {self.total},\n"feeds": [\n{feeds_text}\n],\n"closes": [\n{closes_text}\n]}}\n'

    @staticmethod
    def parsed(text: str) -> "Recording":
        # (json types what it read as Any: the text `text` wrote)
        raw = cast(Kept, json.loads(text))
        feeds = tuple(
            Feed(
                end,
                Decoded(tuple(Said(*said) for said in words), tuple(Active(*active) for active in active)),
                tuple((speaker, start, text) for speaker, start, text in tokens),
            )
            for end, words, active, tokens in raw["feeds"]
        )
        closes = tuple(
            Close(end, tuple(loudness), Closed(frozenset(speakers), tuple(Said(*said) for said in words)))
            for end, loudness, speakers, words in raw["closes"]
        )
        return Recording(tuple(raw["key"]), feeds, closes, raw["total"])


class Kept(TypedDict):
    """A recording as `Recording.text` writes it."""

    key: list[str]
    total: int
    feeds: list[tuple[int, list[tuple[int, str]], list[tuple[int, int]], list[tuple[int, float, str]]]]
    closes: list[tuple[int, list[int], list[int], list[tuple[int, str]]]]


def loudness(samples: Samples) -> tuple[int, ...]:
    """The RMS of each WINDOW of `samples`, the last as long as is left, in 16-bit steps."""
    windows = [samples[at : at + WINDOW] for at in range(0, len(samples), WINDOW)]
    return tuple(round(math.sqrt(float(window @ window) / len(window)) * 32768) for window in windows)


class Audio:
    """The samples fed since the last close, taken as their loudness at the next."""

    def __init__(self) -> None:
        self._fed: list[Samples] = []

    def add(self, samples: Samples) -> None:
        self._fed.append(samples.copy())

    def taken(self) -> tuple[int, ...]:
        fed, self._fed = self._fed, list[Samples]()
        return loudness(concatenate([*fed, NOTHING]))


class Recorder:
    """The real pair's session, as the run is fed it, remembered."""

    def __init__(self, session: Dated) -> None:
        self._session = session
        self._total = 0
        self._audio = Audio()
        self._feeds: list[Feed] = []
        self._closes: list[Close] = []

    def decoded(self, on: OnMLX, samples: Samples) -> Decoded:
        self._total += len(samples)
        self._audio.add(samples)
        before = len(self._session.tokens)
        decoded = self._session.decoded(on, samples)
        tokens = tuple(self._session.tokens[before:])
        if decoded.words or decoded.active or tokens:
            self._feeds.append(Feed(self._total, decoded, tokens))
        return decoded

    def closed(self, on: OnMLX) -> Closed:
        closed = self._session.closed(on)
        self._closes.append(Close(self._total, self._audio.taken(), closed))
        return closed

    @property
    def tokens(self) -> Sequence[Token]:
        return self._session.tokens

    def recording(self) -> Recording:
        return Recording(key(), tuple(self._feeds), tuple(self._closes), self._total)


class Replay:
    """A recording served as the real pair's session: each feed that decoded something gets what it decoded and its tokens,
    every other feed nothing, and each close what it returned. A run fed up to a point serves the recording up to it; a
    recording made under another key than the tree's, or a run fed past the end of it, or any other audio or feed than it
    was made from, fails naming `name`."""

    def __init__(self, name: str, recording: Recording) -> None:
        self._name = name
        self._recording = recording
        self._feeds = deque(recording.feeds)
        self._closes = deque(recording.closes)
        self._total = 0
        self._audio = Audio()
        self._tokens: list[Token] = []
        if recording.key != key():
            made, tree = (
                [line for line in recording.key if line not in key()],
                [line for line in key() if line not in recording.key],
            )
            raise self._stale(f"it was made under {made}, where the tree has {tree}")

    def _stale(self, why: str) -> AssertionError:
        return AssertionError(
            f"the recording {self._name!r} is not of this run: {why}; run `{MAKE_AGAIN}` to make it again"
        )

    def decoded(self, on: OnMLX, samples: Samples) -> Decoded:
        self._total += len(samples)
        self._audio.add(samples)
        if self._total > self._recording.total:
            raise self._stale(f"the run is fed {self._total} samples, the recording ends at {self._recording.total}")
        if self._feeds and self._feeds[0].end < self._total:
            raise self._stale(
                f"a feed ended at {self._total} samples, with the decode recorded at {self._feeds[0].end} before it"
            )
        if self._feeds and self._feeds[0].end == self._total:
            feed = self._feeds.popleft()
            self._tokens += feed.tokens
            return feed.decoded
        return Decoded((), ())

    @property
    def tokens(self) -> Sequence[Token]:
        return self._tokens

    def closed(self, on: OnMLX) -> Closed:
        if not self._closes:
            raise self._stale(f"the run closes at {self._total} samples, past the recording's last close")
        close = self._closes.popleft()
        if close.end != self._total:
            raise self._stale(f"the run closes at {self._total} samples, the recording at {close.end}")
        moved = [abs(fed - kept) for fed, kept in zip(self._audio.taken(), close.loudness, strict=True)]
        if (most := max(moved, default=0)) > DRIFT:
            raise self._stale(
                f"the audio fed up to the close at {self._total} samples is not the audio recorded: its loudness moved by {most} 16-bit steps over a {WINDOW / streaming.RATE:.1f} s window {moved.index(most) * WINDOW / streaming.RATE:.1f} s after the close before it, past the {DRIFT} a canceller's float drift moves it"
            )
        return close.closed


def path(name: str) -> Path:
    return RECORDINGS / f"{name}.json"


def read(name: str) -> Replay:
    """The recording `name`, served."""
    return Replay(name, Recording.parsed(path(name).read_text()))


def write(name: str, recording: Recording) -> None:
    RECORDINGS.mkdir(parents=True, exist_ok=True)
    path(name).write_text(recording.text())
