"""An append-only file of JSON lines read on from where it was last read, a whole line at a time: Claude Code's
transcripts, and the spool its hooks write.

[LAW:one-source-of-truth] the one reader of what such a file gained, and the one rule for whether it is still the file
that was being read.
"""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

# Why a file is read again from its start, in the words its warning says it in.
Restarted = Literal["is not the file read so far", "is shorter than what was read of it"]


@dataclass(frozen=True)
class Position:
    """How far a file has been read: an offset into one file, known by its device and inode, which a rename keeps (Claude
    Code's of a transcript into a worktree's project) and a new file under the same name does not (a pruned spool file
    begun again). No file before the first read: a file read from where it ends then is bound to that offset as it is
    first read."""

    offset: int = 0
    file: tuple[int, int] | None = None


@dataclass(frozen=True)
class Appended:
    """The whole lines a file gained since it was last read, and where it is read from next."""

    lines: list[bytes]
    at: Position
    # Why it was read again from its start, if it was.
    restarted: Restarted | None
    # Whether a line past the last whole one is half written.
    unfinished: bool
    # When the file was last written, as it was read.
    written_at: float


def appended(path: Path, at: Position, through: int | None = None) -> Appended:
    """What the file gained past `at`, up to byte `through` where one is given, else to its end. Raises OSError for one
    that cannot be read, one not written yet among them."""
    with path.open("rb") as file:
        found = os.fstat(file.fileno())
        identity = (found.st_dev, found.st_ino)
        size = file.seek(0, os.SEEK_END)
        restarted: Restarted | None = (
            "is not the file read so far"
            if at.file not in (None, identity)
            else "is shorter than what was read of it"
            if size < at.offset
            else None
        )
        start = at.offset if restarted is None else 0
        _ = file.seek(start)
        raw = file.read() if through is None else file.read(max(0, through - start))
        # Stamped as read: no byte read was written later than this.
        written_at = os.fstat(file.fileno()).st_mtime
    # [LAW:no-ambient-temporal-coupling] a line is whole only once its newline is written, so the bytes after the last
    # newline stay unread until the write that ends them.
    *complete, unfinished = raw.split(b"\n")
    return Appended(
        complete,
        Position(start + len(raw) - len(unfinished), identity),
        restarted,
        bool(unfinished),
        written_at,
    )
