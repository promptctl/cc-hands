"""One owner of the global talk key per GUI account across independent Hands homes."""

import fcntl
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path


def directory() -> Path:
    return Path.home() / "Library/Application Support/Hands Client"


@contextmanager
def ownership(root: Path) -> Generator[bool]:
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (root / "talk-key.lock").open("ab") as holder:
        try:
            fcntl.flock(holder, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
        else:
            yield True
