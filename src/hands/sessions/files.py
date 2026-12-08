"""Files replaced whole: a reader sees the old contents or the new, never half, and a failed write leaves nothing behind;
and a file read that could not be."""

import os
import tempfile
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Unread:
    """A file, or a field of one, that is there and could not be read: why."""

    reason: str


@contextmanager
def _staged(path: Path, text: str, mode: int) -> Generator[Path]:
    """[LAW:one-source-of-truth] a file beside path holding text whole, with mode, for the block to put in place; taken
    away after it, so a failed write leaves nothing behind. The error still goes up."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, staged = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".partial")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as out:
            out.write(text)
        os.chmod(staged, mode)
        yield Path(staged)
    finally:
        Path(staged).unlink(missing_ok=True)


def replace_whole(path: Path, text: str, mode: int) -> None:
    """Atomically write text to a file beside path, give it mode, and rename it over path."""
    with _staged(path, text, mode) as staged:
        os.replace(staged, path)


def replace_stamped(path: Path, text: str, mode: int, modified: float) -> None:
    """Replace path whole, as `replace_whole` does, its modification time `modified` from the moment it is in place."""
    with _staged(path, text, mode) as staged:
        os.utime(staged, (modified, modified))
        os.replace(staged, path)


def place_new(path: Path, text: str, mode: int) -> bool:
    """Write text whole to a file beside path, give it mode, and link it in as path unless path is there already:
    whether it was placed. [LAW:one-source-of-truth] a link, unlike a rename, never replaces, so of two made at once
    the first stands."""
    with _staged(path, text, mode) as staged:
        try:
            os.link(staged, path)
        except FileExistsError:
            return False
        return True
