"""The reader of the spool: each session's file read on from where hands left it, its records handed on in the order its
hooks ran, as soon as each is whole.

What a file held as hands started is past: hands was not there to hear it, and it is folded into what hands keeps of
the session (`catch_up`), never told as news. Each file's live records are handed on in order. The listener can defer
ordered admission behind a Stop while it continues to receive permission hooks. The checkpoint stays behind unfinished
records.
"""

import asyncio
import contextlib
import os
import select
import sys
from asyncio import to_thread, wait
from collections.abc import Awaitable, Callable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, override

from hands.kqueue import directory_watched
from hands.sessions.appended import Appended, Position, appended
from hands.sessions.payload import Rejected
from hands.sessions.spool import EVENTS, Spooled, parse_record, read_position, write_position


@dataclass(frozen=True)
class Torn:
    """A line of a session's file that is no record: one a killed hook left torn, or one whose payload was no JSON. It is
    passed, since every record after it is whole."""

    path: Path
    error: str
    line: bytes


# What one line of a session's file is read as.
type Read = Spooled | Torn
# Hear a line and return a receipt when its admission is deferred.
type Live = Callable[[Read, float], Awaitable[asyncio.Future[None] | None]]
# A line spooled before hands started, and when its file was last written as it was read. Called off the event loop.
type Past = Callable[[Read, float], None]
# A session's file gone while it was read: pruned by the script, a week unwritten.
type Ended = Callable[[Path], None]


class SpoolGone(Exception):
    """The spool's directory was removed or moved while hands read it: a hook's next `mkdir` makes another, which nothing
    here watches, so hands would go on deaf to every session."""


class Changes(Protocol):
    """Each time the spool's directory changed: a file in it began, ended, or was appended to. Raises SpoolGone once the
    directory itself is gone."""

    async def changed(self) -> None: ...


class _KqueueDirectory:
    def __init__(self, directory: Path) -> None:
        with contextlib.ExitStack() as opened:
            self._descriptor = os.open(directory, os.O_EVTONLY)
            _ = opened.callback(os.close, self._descriptor)
            self._queue = select.kqueue()
            _ = opened.callback(self._queue.close)
            directory_watched(self._queue, self._descriptor)
            self.fd = self._queue.fileno()
            _ = opened.pop_all()

    def removed(self) -> bool:
        return any(event.fflags & (select.KQ_NOTE_DELETE | select.KQ_NOTE_RENAME) for event in self._queue.control(None, 64, 0))

    def close(self) -> None:
        self._queue.close()
        os.close(self._descriptor)


class DirectoryChanges(Changes):
    """Watch the spool before its initial scan so every new record is subsequently heard."""

    def __init__(self, directory: Path) -> None:
        self._directory = directory
        self._changes = asyncio.Event()
        self._gone = False
        self._error: OSError | None = None
        self._loop = asyncio.get_running_loop()
        if sys.platform == "linux":
            from hands.inotify import Watch

            self._watch = Watch(directory)
        else:
            self._watch = _KqueueDirectory(directory)
        try:
            self._loop.add_reader(self._watch.fd, self._heard)
        except BaseException:
            self._watch.close()
            raise

    def _heard(self) -> None:
        try:
            self._gone |= self._watch.removed()
        except OSError as error:
            self._error = error
            _ = self._loop.remove_reader(self._watch.fd)
        self._changes.set()

    @override
    async def changed(self) -> None:
        await self._changes.wait()
        self._changes.clear()
        if self._error is not None:
            raise self._error
        if self._gone:
            # [LAW:no-silent-failure] said, and the hearing ends with it: a restart reads the spool made since.
            raise SpoolGone(f"{self._directory} was removed or moved while hands read it")

    def close(self) -> None:
        _ = self._loop.remove_reader(self._watch.fd)
        self._watch.close()


async def catch_up(spool: Path, past: Past) -> dict[Path, Position]:
    """Fold every line of every session's file that is whole as this begins, from where it was last read, and mark it
    read: where each file's reading goes on from. The files are read and folded off the event loop."""
    # [LAW:no-ambient-temporal-coupling] what was there as hands began is past: the bytes each file held when the spool
    # was listed, all folded before anything is heard live; what a hook appends while they are folded is live.
    positions: dict[Path, Position] = {}
    for path, size in _sizes(spool).items():
        try:
            positions[path] = await asyncio.to_thread(_fold, spool, path, size, past)
        except FileNotFoundError:
            # Pruned as hands began.
            continue
    return positions


def _fold(spool: Path, path: Path, size: int, past: Past) -> Position:
    try:
        at = read_position(spool, _session(path))
    except Rejected as error:
        # [LAW:no-silent-failure] where hands left off is lost, so the file is read again from its start, all of it as
        # past: said as a line of it that could not be read.
        past(Torn(path, f"how far it was read cannot be read, so it is read again from its start: {error}", b""), 0.0)
        at = Position()
    read = _read_on(path, at, size)
    for record in _records(spool, path, read, at):
        past(record, read.written_at)
    write_position(spool, _session(path), read.at)
    return read.at


@dataclass
class _File:
    """One session's file: its size when last seen, and the one task that reads it on."""

    size: int
    grown: asyncio.Event
    reader: "asyncio.Task[None]"


async def follow(spool: Path, changes: Changes, positions: Mapping[Path, Position], live: Live, ended: Ended) -> None:
    """Read every session's file in `spool` on, each from where `positions` says it was read to, or from its start for a
    file begun since, handing each line to `live`, and each file gone to `ended`, until cancelled.

    `changes` must be watching `spool` before the files were first read, so no append since goes unseen.
    """
    files: dict[Path, _File] = {}
    try:
        while True:
            present = _sizes(spool)
            for path in files.keys() - present.keys():
                # Pruned: the script removed a file a week unwritten.
                _ = files.pop(path).reader.cancel()
                ended(path)
            for path, size in present.items():
                match files.get(path):
                    case None:
                        grown = asyncio.Event()
                        reader = asyncio.create_task(
                            _read(spool, path, positions.get(path, Position()), grown, live),
                            name=f"the reader of {path.name}",
                        )
                        files[path] = _File(size, grown, reader)
                        grown.set()
                    case file if file.size != size:
                        file.size = size
                        file.grown.set()
                    case _:
                        pass
            changed = asyncio.ensure_future(changes.changed())
            try:
                _ = await asyncio.wait(
                    {changed, *(file.reader for file in files.values())}, return_when=asyncio.FIRST_COMPLETED
                )
            finally:
                _ = changed.cancel()
            if changed.done() and not changed.cancelled():
                changed.result()
            for file in files.values():
                if file.reader.done():
                    # [LAW:no-silent-failure] a reader ends only by being cancelled: one that did otherwise is raised.
                    file.reader.result()
                    raise AssertionError(f"{file.reader.get_name()} ended")
    finally:
        for file in files.values():
            _ = file.reader.cancel()
        _ = await asyncio.gather(*(file.reader for file in files.values()), return_exceptions=True)


def _sizes(spool: Path) -> dict[Path, int]:
    sizes: dict[Path, int] = {}
    try:
        listed = os.scandir(spool)
    except FileNotFoundError as error:
        raise SpoolGone(f"{spool} was removed or moved while hands read it") from error
    with listed as entries:
        for entry in entries:
            # A file pruned as it was listed is not there.
            if entry.name.endswith(EVENTS):
                with contextlib.suppress(FileNotFoundError):
                    sizes[Path(entry.path)] = entry.stat().st_size
    return sizes


class _Growth(Protocol):
    def wait(self) -> Awaitable[bool]: ...
    def is_set(self) -> bool: ...
    def clear(self) -> None: ...


async def _read(spool: Path, path: Path, at: Position, grown: _Growth, live: Live) -> None:
    """Read on when a file grows or a deferred record has finished."""
    committed = at
    pending: set[asyncio.Future[None]] = set()
    try:
        while True:
            if not grown.is_set():
                if pending:
                    growing = asyncio.ensure_future(grown.wait())
                    try:
                        await wait({growing, *pending}, return_when=asyncio.FIRST_COMPLETED)
                    finally:
                        _ = growing.cancel()
                else:
                    await grown.wait()

            done = {each for each in pending if each.done()}
            for receipt in done:
                receipt.result()
            pending -= done
            if grown.is_set():
                grown.clear()
                try:
                    read = await to_thread(_read_on, path, at)
                except FileNotFoundError:
                    continue  # The follower will retire the pruned file's reader.
                for record in _records(spool, path, read, at):
                    receipt = await live(record, read.written_at)
                    if receipt is not None:
                        pending.add(receipt)
                at = read.at

            if at != committed and not pending:
                # Cancelling a to_thread wait alone leaves its write racing the next reader.
                saved = asyncio.get_running_loop().run_in_executor(None, write_position, spool, _session(path), at)
                try:
                    await asyncio.shield(saved)
                except asyncio.CancelledError:
                    await saved
                    raise
                committed = at
    finally:
        for receipt in pending:
            _ = receipt.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)


def _session(path: Path) -> str:
    return path.name.removesuffix(EVENTS)


def _records(spool: Path, path: Path, read: Appended, at: Position) -> Iterator[Read]:
    offset = at.offset if read.restarted is None else 0
    for line in read.lines:
        if line:
            try:
                yield parse_record(spool, line, Position(offset, read.at.file))
            except Rejected as error:
                yield Torn(path, str(error), line[:200])
        # Empty separators count toward the position of the next hook too.
        offset += len(line) + 1


def _read_on(path: Path, at: Position, through: int | None = None) -> Appended:
    """What the file gained past `at`: a file not the one `at` names, a pruned file begun again by its session's next
    hook, is read from its start."""
    read = appended(path, at, through)
    match read.restarted:
        case "is shorter than what was read of it":
            # [LAW:no-silent-failure] the script only appends, and a pruned file is begun again as another: a file cut
            # short in place is one something else wrote, and what of it hands has heard is not known.
            raise ValueError(f"{path} is shorter than the {at.offset} bytes hands read of it")
        case "is not the file read so far" | None:
            return read
