"""A file hands fetches whole from a URL and holds to the sha256 digest it pins it to: DTLN-aec's models
(`hands.voice.dtln`), ONNX Runtime Web's files (`hands.voice.ortweb`) and openWakeWord's (`hands.voice.wakemodels`) are
fetched this way.
"""

import asyncio
import hashlib
import os
import threading
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from functools import cached_property, partial
from http.client import HTTPException, IncompleteRead
from pathlib import Path
from typing import Literal

from hands.clock import Clock
from hands.threads import off_loop

# How long a read of the file's server may wait for bytes, in seconds, before the download fails.
FETCH_TIMEOUT = 30
# How long a whole fetch is given, in seconds, however steadily the server sends: long enough for 15 MB on a slow
# connection; a stalled one fails the ask rather than hang it.
FETCH_DEADLINE = 180
_CHUNK = 1 << 16


@dataclass(frozen=True)
class Contents:
    """A file's bytes as hands read them."""

    data: bytes

    @cached_property
    def digest(self) -> str:
        """[LAW:parse-dont-validate] the bytes' own sha256, in hex: no digest is given beside them, so none is another's."""
        return hashlib.sha256(self.data).hexdigest()


def contents_of(path: Path) -> Contents:
    return Contents(path.read_bytes())


@dataclass(frozen=True)
class Pin:
    """A file and the one thing it must be: where it is fetched from, and the sha256 digest its bytes are held to. `at`
    says which release or revision `url` names."""

    name: str
    url: str
    digest: str
    at: str

    def holds(self, contents: Contents) -> bool:
        """Whether `contents` are this file's: [LAW:single-enforcer] the one comparison of bytes with their pin."""
        return self.matches(contents.digest)

    def matches(self, sha256: str) -> bool:
        """Small files are held in memory, model weights are hashed as they pass through."""
        return sha256 == self.digest


class Mismatch(Exception):
    """Bytes that are not the file pinned."""


class Stopped(Exception):
    """A download that was told to give up and did."""


# How an ask came by a file: one already there with the digest, one fetched because none was, or one written over because
# the bytes there were not the pinned ones.
type How = Literal["kept", "fetched", "replaced"]


@dataclass(frozen=True)
class Kept:
    """A pinned file as an ask came by it: the directory it is kept in, its pin, how this ask came by it, and its contents
    as this ask read or downloaded them.

    [LAW:parse-dont-validate] its contents are its pin's, or there is no Kept: one made of other bytes raises Mismatch
    naming the file and both digests, so whatever is given a Kept is given the bytes pinned, however they were come by."""

    directory: Path
    pin: Pin
    how: How
    contents: Contents

    def __post_init__(self) -> None:
        if not self.pin.holds(self.contents):
            raise Mismatch(
                f"{self.pin.name} at {self.pin.at} is {self.contents.digest}, not the {self.pin.digest} pinned"
            )

    @property
    def path(self) -> Path:
        return self.directory / self.pin.name


def facts(how: Mapping[str, How]) -> dict[str, str]:
    """What a unit of work says of the pinned files it came by, by name: those it fetched, and those it wrote over."""
    return {
        "fetched": ", ".join(name for name, came in how.items() if came == "fetched"),
        "replaced": ", ".join(name for name, came in how.items() if came == "replaced"),
    }


class Unserved(Exception):
    """A file hands runs or serves that cannot be had, and why: it could not be fetched, is not the one pinned, or is not
    there. `transient` says whether asking again may change it: a download that failed on its way may come the next time,
    and bytes that are not the ones pinned, or a file that is not there, would be the same."""

    def __init__(self, why: str, transient: bool) -> None:
        super().__init__(why)
        self.transient = transient


def _unserved(pin: Pin, why: object, transient: bool) -> Unserved:
    return Unserved(f"hands cannot get {pin.at}'s {pin.name}: {why}", transient)


def downloaded(pin: Pin, stop: threading.Event) -> bytes:
    """`pin`'s bytes, whole, as its URL answers them. `stop`, once set, ends the download at the next bytes it reads
    (raising Stopped), which is how a download that cannot be cancelled is given up on."""
    received = bytearray()
    with urllib.request.urlopen(pin.url, timeout=FETCH_TIMEOUT) as response:
        # `read1`, so a server sending a few bytes at a time is heard between them, and not waited on for a whole chunk.
        while chunk := response.read1(_CHUNK):
            if stop.is_set():
                raise Stopped(f"the download of {pin.name} from {pin.url} was told to stop")
            received += chunk
        # `read1` ends quietly where the server closed early; the bytes a response still owed say it was cut short.
        if response.length:
            raise IncompleteRead(bytes(received), response.length)
    return bytes(received)


# A pin's bytes as a server gives them, and the event set once the download is given up on: the one step of a fetch that
# reaches past this machine.
type Download = Callable[[Pin, threading.Event], bytes]


def fetched(directory: Path, pin: Pin, stop: threading.Event, download: Download = downloaded) -> Kept:
    """`pin`'s file in `directory`, downloaded unless the file there is the pinned one; raises Unserved naming why it cannot
    be had.

    A download is held to its pin (`Kept`) before it is written beside its place, by a name of this process's and thread's
    own, and moved to it: a download cut short leaves none to be taken for the file, and two at once do not write the same
    one. A file there with other bytes is written over, and said to be, so a run that replaced one is not taken for one that
    only read it.

    [LAW:types-are-the-program] whether asking again may change a failure is the step's that failed, so no failure is
    judged by its class alone: the download's may pass, but for a server's refusal of the address; hands' own directory's,
    and bytes that are not the pin's, would be the same again.
    """
    path = directory / pin.name
    try:
        directory.mkdir(parents=True, exist_ok=True)
        there = contents_of(path) if path.is_file() else None
        how: How = "replaced" if path.exists() else "fetched"
    except OSError as error:
        raise _unserved(pin, error, transient=False) from error
    if there is not None and pin.holds(there):
        return Kept(directory, pin, "kept", there)
    try:
        data = download(pin, stop)
    except urllib.error.HTTPError as error:
        # A server's own failure, or a 429 that says to wait, may pass; its refusal of the address would be the same again.
        raise _unserved(pin, error, transient=error.code >= 500 or error.code == 429) from error
    except (OSError, HTTPException) as error:
        # The network's, a read cut short or that took too long, and an answer that is not HTTP: each may pass.
        raise _unserved(pin, error, transient=True) from error
    try:
        kept = Kept(directory, pin, how, Contents(data))
        beside = directory / f"{pin.name}.{os.getpid()}.{threading.get_ident()}.part"
        try:
            beside.write_bytes(data)
            beside.replace(path)
        finally:
            # A write or a move that failed leaves nothing beside the place; after a move there is nothing to remove.
            beside.unlink(missing_ok=True)
    except (Mismatch, OSError) as error:
        raise _unserved(pin, error, transient=False) from error
    return kept


async def bounded(directory: Path, pin: Pin, clock: Clock, download: Download, deadline: float) -> Kept:
    """One transfer bounded across addresses and redirects. Give up on a blocked worker without holding up quit."""
    stop = threading.Event()
    try:
        async with clock.timeout(deadline):
            return await off_loop(
                partial(fetched, directory, pin, stop, download), f"fetching {pin.name}"
            )
    except TimeoutError as error:
        # `fetched` raises none of its own, so this is the deadline's: one that took too long may come the next time.
        raise _unserved(pin, f"it took more than {deadline} s", transient=True) from error
    finally:
        # However it ended, a download still running is told to give up, so none outlives its ask.
        stop.set()


class PinnedCache:
    """Pinned files in `directory`, each handed out as its pin's bytes, and downloaded when the file there is not.

    [LAW:single-enforcer] the one way to a pinned file the daemon serves is `path`, which is asked for by the pin itself,
    so there is no name that is not a pin, and which hands out a `Kept`, so no bytes but the pin's. [LAW:parse-dont-validate]
    the contents an ask hands out are the ones it read, or downloaded, and held to the pin: the directory is the one copy,
    and what is served from it is what that ask proved. Asks that arrive together download a file once: one is in `fetched`
    at a time, though one given up on may still be ending, within a read's timeout, as it is told to.
    """

    def __init__(self, directory: Path, clock: Clock, download: Download = downloaded) -> None:
        self._directory = directory
        self._clock = clock
        self._download = download
        self._lock = asyncio.Lock()

    async def path(self, pin: Pin) -> Kept:
        """`pin`'s file, downloaded if it is not there with its digest, and how this ask came by it; raises Unserved naming
        why it cannot be had.

        [LAW:no-silent-failure] the whole of it is given one deadline, however steadily the server sends: the lock is held
        across it, so one that never ended would hold every ask behind it, with nothing said."""
        async with self._lock:
            return await bounded(self._directory, pin, self._clock, self._download, FETCH_DEADLINE)

    async def ensured(self, pins: Iterable[Pin]) -> None:
        """Every one of `pins`, fetched and held to its digest."""
        for pin in pins:
            await self.path(pin)
