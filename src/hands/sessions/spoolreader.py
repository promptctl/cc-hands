"""The reader of the spool: each session's file read on from where hands left it, its records handed on in the order its
hooks ran, as soon as each is whole.

What a file held as hands started is past: hands was not there to hear it, and it is folded into what hands keeps of
the session (`catch_up`), never told as news. What is appended after is live, and each session's is handed on in its own
order, one record done before the next begins (`follow`), while sessions go on beside each other.
"""

import asyncio
import contextlib
import os
import select
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, override

from hands.kqueue import directory_watched
from hands.sessions.payload import Rejected
from hands.sessions.spool import EVENTS, Position, Spooled, parse_record, read_position, whole_lines, write_position


@dataclass(frozen=True)
class Torn:
    """A line of a session's file that is no record: one a killed hook left torn, or one whose payload was no JSON. It is
    passed, since every record after it is whole."""

    path: Path
    error: str
    line: bytes


# What one line of a session's file is read as.
type Read = Spooled | Torn
# A line heard as its hook ran, and when its file was last written as it was read: each is applied before the next.
type Live = Callable[[Read, float], Awaitable[None]]
# A line spooled before hands started, and when its file was last written as it was read.
type Past = Callable[[Read, float], None]


class SpoolGone(Exception):
    """The spool's directory was removed or moved while hands read it: a hook's next `mkdir` makes another, which nothing
    here watches, so hands would go on deaf to every session."""


class Changes(Protocol):
    """Each time the spool's directory changed: a file in it began, ended, or was appended to. Raises SpoolGone once the
    directory itself is gone."""

    async def changed(self) -> None: ...


class DirectoryChanges(Changes):
    """The spool's changes, as the kernel's kqueue says them: the script stages each record in the spool's directory and
    removes it once the record is appended (hands.sessions.hookconfig.script), so every append changes the directory
    after it is whole, and the directory alone is watched. macOS's, as hands is."""

    def __init__(self, directory: Path) -> None:
        self._directory = directory
        self._descriptor = os.open(directory, os.O_EVTONLY)
        self._queue = select.kqueue()
        directory_watched(self._queue, self._descriptor)
        self._loop = asyncio.get_running_loop()
        self._changes = asyncio.Event()
        self._gone = False
        self._loop.add_reader(self._queue.fileno(), self._heard)

    def _heard(self) -> None:
        for event in self._queue.control(None, 64, 0):
            self._gone = self._gone or bool(event.fflags & (select.KQ_NOTE_DELETE | select.KQ_NOTE_RENAME))
        self._changes.set()

    @override
    async def changed(self) -> None:
        await self._changes.wait()
        self._changes.clear()
        if self._gone:
            # [LAW:no-silent-failure] said, and the hearing ends with it: a restart reads the spool made since.
            raise SpoolGone(f"{self._directory} was removed or moved while hands read it")

    def close(self) -> None:
        _ = self._loop.remove_reader(self._queue.fileno())
        self._queue.close()
        os.close(self._descriptor)


async def catch_up(spool: Path, past: Past) -> dict[Path, Position]:
    """Fold every line of every session's file that is whole as this begins, from where it was last read, and mark it
    read: where each file's reading goes on from."""
    # [LAW:no-ambient-temporal-coupling] what was there as hands began is past: the bytes each file held when it was
    # first seen, all folded before anything is heard live.
    positions: dict[Path, Position] = {}
    for path in _sizes(spool):
        try:
            read, lines, written_at = await asyncio.to_thread(_tail, path, _position(spool, path, past))
        except FileNotFoundError:
            # Pruned as hands began.
            continue
        for line, _end in lines:
            past(_parsed(spool, path, line), written_at)
        positions[path] = read
        await asyncio.to_thread(write_position, spool, _session(path), read)
    return positions


@dataclass
class _File:
    """One session's file: its size when last seen, and the one task that reads it on."""

    size: int
    grown: asyncio.Event
    reader: "asyncio.Task[None]"


async def follow(spool: Path, changes: Changes, positions: Mapping[Path, Position], live: Live) -> None:
    """Read every session's file in `spool` on, each from where `positions` says it was read to, or from its start for a
    file begun since, handing each line to `live`, until cancelled.

    `changes` must be watching `spool` before the files were first read, so no append since goes unseen.
    """
    files: dict[Path, _File] = {}
    try:
        while True:
            present = _sizes(spool)
            for path in files.keys() - present.keys():
                # Pruned: the script removed a file a week unwritten.
                _ = files.pop(path).reader.cancel()
            for path, size in present.items():
                match files.get(path):
                    case None:
                        grown = asyncio.Event()
                        reader = asyncio.create_task(
                            _read(spool, path, positions.get(path), grown, live), name=f"the reader of {path.name}"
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


async def _read(spool: Path, path: Path, position: Position | None, grown: asyncio.Event, live: Live) -> None:
    """Hand each line of the file to `live` as the file grows, one done before the next."""
    while True:
        await grown.wait()
        grown.clear()
        try:
            read, lines, written_at = await asyncio.to_thread(_tail, path, position)
        except FileNotFoundError:
            # Pruned before its reader got to it; the follower ends this reader as it sees it gone.
            continue
        for line, _end in lines:
            await live(_parsed(spool, path, line), written_at)
        if read != position:
            position = read
            await asyncio.to_thread(write_position, spool, _session(path), position)


def _session(path: Path) -> str:
    return path.name.removesuffix(EVENTS)


def _position(spool: Path, path: Path, past: Past) -> Position | None:
    try:
        return read_position(spool, _session(path))
    except Rejected as error:
        # [LAW:no-silent-failure] where hands left off is lost, so the file is read again from its start, all of it as
        # past: said as a line of it that could not be read.
        past(Torn(path, f"how far it was read cannot be read, so it is read again from its start: {error}", b""), 0.0)
        return None


def _parsed(spool: Path, path: Path, line: bytes) -> Read:
    try:
        return parse_record(spool, line)
    except Rejected as error:
        return Torn(path, str(error), line[:200])


def _tail(path: Path, position: Position | None) -> tuple[Position, list[tuple[bytes, int]], float]:
    """The whole lines of the file past `position`, each with where in the file it ends; where they end; and when the
    file was last written. A file not the one `position` names, a pruned file begun again by its session's next hook, is
    read from its start."""
    with path.open("rb") as file:
        stat = os.fstat(file.fileno())
        offset = position.offset if position is not None and position.inode == stat.st_ino else 0
        if offset > stat.st_size:
            # [LAW:no-silent-failure] the script only appends, and a pruned file is begun again as another: a file cut
            # short in place is one something else wrote, and what of it hands has heard is not known.
            raise ValueError(f"{path} is {stat.st_size} bytes, shorter than the {offset} hands read of it")
        _ = file.seek(offset)
        lines, taken = whole_lines(file.read())
    return Position(stat.st_ino, offset + taken), [(line, offset + end) for line, end in lines], stat.st_mtime
