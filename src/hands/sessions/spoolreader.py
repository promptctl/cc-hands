"""The reader of the spool: each session's file read on from where hands left it, its records handed on in the order its
hooks ran, as soon as each is whole.

What a file held as hands started is past: hands was not there to hear it, and it is folded into what hands keeps of
the session (`Past`), never told as news. What is appended after is live, and each session's is handed on in its own
order, one record done before the next begins (`Live`), while sessions go on beside each other.
"""

import asyncio
import contextlib
import os
import select
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, override

from loguru import logger

from hands.sessions.payload import Rejected
from hands.sessions.spool import EVENTS, Position, Spooled, parse_record, read_position, whole_lines, write_position

# A record heard as its hook ran, and when its file was last written as it was read: each is applied before the next.
type Live = Callable[[Spooled, float], Awaitable[None]]
# A record spooled before hands started, and when its file was last written as it was read.
type Past = Callable[[Spooled, float], None]


class Changes(Protocol):
    """Each time the spool's directory changed: a file in it began, ended, or was appended to."""

    async def changed(self) -> None: ...


class DirectoryChanges(Changes):
    """The spool's changes, as the kernel's kqueue says them: the script stages each record in the spool's directory and
    removes it once the record is appended (hands.sessions.hookconfig.script), so every append changes the directory
    after it is whole, and the directory alone is watched. macOS's, as hands is."""

    def __init__(self, directory: Path) -> None:
        self._directory = os.open(directory, os.O_EVTONLY)
        self._queue = select.kqueue()
        _ = self._queue.control(
            [
                select.kevent(
                    self._directory,
                    filter=select.KQ_FILTER_VNODE,
                    flags=select.KQ_EV_ADD | select.KQ_EV_CLEAR,
                    fflags=select.KQ_NOTE_WRITE,
                )
            ],
            0,
        )
        self._loop = asyncio.get_running_loop()
        self._changes = asyncio.Event()
        self._loop.add_reader(self._queue.fileno(), self._heard)

    def _heard(self) -> None:
        _ = self._queue.control(None, 64, 0)
        self._changes.set()

    @override
    async def changed(self) -> None:
        await self._changes.wait()
        self._changes.clear()

    def close(self) -> None:
        _ = self._loop.remove_reader(self._queue.fileno())
        self._queue.close()
        os.close(self._directory)


@dataclass
class _File:
    """One session's file, and its size when last seen: its reader is the one task that reads it on."""

    size: int
    grown: asyncio.Event


async def follow(spool: Path, changes: Changes, past: Past, live: Live, caught_up: asyncio.Event) -> None:
    """Read every session's file in `spool` on from where it was last read, until cancelled: what each held as this began
    folded by `past`, `caught_up` set once that is done, and everything after handed to `live`.

    `changes` must be watching `spool` before this is called, so no append between its first look and its first wait
    goes unseen.
    """
    # [LAW:no-ambient-temporal-coupling] what was there as hands began is past: the bytes each file held when it was
    # first seen, all folded before anything is heard live.
    for path, size in _sizes(spool).items():
        await asyncio.to_thread(_catch_up, spool, path, size, past)
    caught_up.set()
    files: dict[Path, _File] = {}
    readers: dict[Path, asyncio.Task[None]] = {}
    try:
        while True:
            present = _sizes(spool)
            for path in readers.keys() - present.keys():
                # Pruned: the script removed a file a week unwritten.
                _ = readers.pop(path).cancel()
                del files[path]
            for path, size in present.items():
                match files.get(path):
                    case None:
                        file = files[path] = _File(size, asyncio.Event())
                        readers[path] = asyncio.create_task(
                            _read(spool, path, file, live), name=f"the reader of {path.name}"
                        )
                        file.grown.set()
                    case file if file.size != size:
                        file.size = size
                        file.grown.set()
                    case _:
                        pass
            changed = asyncio.ensure_future(changes.changed())
            try:
                await asyncio.wait({changed, *readers.values()}, return_when=asyncio.FIRST_COMPLETED)
            finally:
                _ = changed.cancel()
            for reader in readers.values():
                if reader.done():
                    # [LAW:no-silent-failure] a reader ends only by being cancelled: one that did otherwise is raised.
                    reader.result()
                    raise AssertionError(f"{reader.get_name()} ended")
    finally:
        for reader in readers.values():
            _ = reader.cancel()
        await asyncio.gather(*readers.values(), return_exceptions=True)


def _sizes(spool: Path) -> dict[Path, int]:
    sizes: dict[Path, int] = {}
    with os.scandir(spool) as entries:
        for entry in entries:
            # A file pruned as it was listed is not there.
            if entry.name.endswith(EVENTS):
                with contextlib.suppress(FileNotFoundError):
                    sizes[Path(entry.path)] = entry.stat().st_size
    return sizes


def _catch_up(spool: Path, path: Path, size: int, past: Past) -> None:
    """Fold each record of the file that ends within its first `size` bytes, and mark them read."""
    session = path.name.removesuffix(EVENTS)
    try:
        read, records, written_at = _tail(path, _position(spool, path))
    except FileNotFoundError:
        # Pruned as hands began.
        return
    folded: Position | None = None
    for line, end in records:
        if end > size:
            break
        match _parsed(spool, path, line):
            case None:
                pass
            case record:
                past(record, written_at)
        folded = Position(read.inode, end)
    if folded is not None:
        write_position(spool, session, folded)


async def _read(spool: Path, path: Path, file: _File, live: Live) -> None:
    """Hand each record of the file to `live` as the file grows, one done before the next."""
    session = path.name.removesuffix(EVENTS)
    position = _position(spool, path)
    while True:
        await file.grown.wait()
        file.grown.clear()
        try:
            read, records, written_at = await asyncio.to_thread(_tail, path, position)
        except FileNotFoundError:
            # Pruned before its reader got to it; the follower ends this reader as it sees it gone.
            continue
        for line, _end in records:
            match _parsed(spool, path, line):
                case None:
                    pass
                case record:
                    await live(record, written_at)
        if read != position:
            position = read
            await asyncio.to_thread(write_position, spool, session, position)


def _position(spool: Path, path: Path) -> Position | None:
    try:
        return read_position(spool, path.name.removesuffix(EVENTS))
    except Rejected as error:
        # [LAW:no-silent-failure] where hands left off is lost, so the file is read again from its start.
        logger.error(f"cannot read how far {path} was read, so it is read again from its start: {error}")
        return None


def _parsed(spool: Path, path: Path, line: bytes) -> Spooled | None:
    try:
        return parse_record(spool, line)
    except Rejected as error:
        # [LAW:no-silent-failure] a line a killed hook left torn, or one whose payload was no JSON: said, and passed,
        # since every record after it is whole.
        logger.error(f"a record in {path} is unreadable, and is passed: {error}: {line[:200]!r}")
        return None


def _tail(path: Path, position: Position | None) -> tuple[Position, list[tuple[bytes, int]], float]:
    """The whole records of the file past `position`, each with where in the file it ends; where they end; and when the
    file was last written. A file not the one `position` names, or shorter than it, is read from its start."""
    with path.open("rb") as file:
        stat = os.fstat(file.fileno())
        offset = position.offset if position is not None and position.inode == stat.st_ino else 0
        offset = offset if offset <= stat.st_size else 0
        _ = file.seek(offset)
        lines, taken = whole_lines(file.read())
    return Position(stat.st_ino, offset + taken), [(line, offset + end) for line, end in lines], stat.st_mtime
