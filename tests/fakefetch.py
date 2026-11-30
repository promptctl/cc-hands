"""The download of a pinned file (`hands.voice.pinnedfile.Download`) as a test answers it: no socket opens. What hands does
with the bytes, holds them to the pin and keeps them, is its own, run as it runs."""

import io
import threading
from collections.abc import Mapping
from dataclasses import replace

import pytest

from hands.voice.pinnedfile import Contents, Pin
from hands.voice.wakemodels import EMBEDDING, MELSPECTROGRAM, PRETRAINED, Release


def answer(name: str) -> bytes:
    """What a test's download answers for a file it was given no bytes for: bytes that say which file it is."""
    return f"the contents of {name}".encode()


def pinned(name: str, at: str = "release 2") -> Pin:
    """A file held to the digest of what a test's download answers for it."""
    return Pin(name, f"https://example.test/{name}", Contents(answer(name)).digest, at)


def like(pin: Pin) -> Pin:
    """`pin`'s file, from where hands has it, held to the digest of what a test's download answers for it."""
    return replace(pin, digest=pinned(pin.name).digest)


# openWakeWord's release as a test's download answers it.
OPENWAKEWORD = Release(like(MELSPECTROGRAM), like(EMBEDDING), {phrase: like(pin) for phrase, pin in PRETRAINED.items()})


class Downloads:
    """Each download asked for, and what it answers: the bytes in `answers` for the file's name, or `answer`'s, or what
    the test says to raise."""

    def __init__(self, answers: Mapping[str, bytes] | None = None) -> None:
        self.asked = list[Pin]()
        # The event each download was given, which is set once it is given up on.
        self.stops = list[threading.Event]()
        self.failure: Exception | None = None
        self.answers = dict(answers or {})
        # Set as a download begins, which ends only once `release` is: so a test holds one open. A download runs on a
        # thread of its own, as `PinnedCache` runs it.
        self.begun, self.release = threading.Event(), threading.Event()
        self.release.set()

    @property
    def names(self) -> list[str]:
        return [pin.name for pin in self.asked]

    def __call__(self, pin: Pin, stop: threading.Event) -> bytes:
        self.asked.append(pin)
        self.stops.append(stop)
        self.begun.set()
        self.release.wait()
        if self.failure is not None:
            raise self.failure
        return self.answers.get(pin.name, answer(pin.name))


class Whole(io.BytesIO):
    """A response that arrives whole: it owes no bytes (`length`, as an HTTP response's own says what it still owes)."""

    length = 0


class Network:
    """What a file's server answers `urllib.request.urlopen`, and every URL asked for: the network as
    `hands.voice.pinnedfile.downloaded` reads it, replaced where it reads it."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, body: bytes) -> None:
        self.asked = list[str]()
        self._body = body
        monkeypatch.setattr("urllib.request.urlopen", self._open)

    def _open(self, url: str, timeout: float) -> Whole:
        self.asked.append(url)
        return Whole(self._body)
