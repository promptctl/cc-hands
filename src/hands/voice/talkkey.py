"""Exclusive access to desk audio and the global talk key across independent Hands homes."""

import asyncio
import fcntl
import os
from collections.abc import AsyncGenerator, Callable, Coroutine, Generator
from contextlib import AbstractAsyncContextManager, AbstractContextManager, asynccontextmanager, contextmanager
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from hands.clock import Clock
from hands.sessions.files import replace_whole


class Side(StrEnum):
    RIGHT = "right"
    LEFT = "left"


def side(root: Path) -> Side:
    try:
        return Side((root / "keyboard-side").read_text().strip())
    except FileNotFoundError:
        return Side.RIGHT


def select(root: Path, selection: Side) -> None:
    replace_whole(root / "keyboard-side", selection.value, 0o600)


def directory() -> Path:
    return Path.home() / "Library/Application Support/Hands Client"


@dataclass(frozen=True)
class DeskAudio:
    """A desk can own its microphone before acquiring Right Shift or while a client has the key."""

    root: Path

    @property
    def lock(self) -> Path:
        return self.root / "desk-audio.lock"


def key_file(root: Path) -> Path:
    return root / "talk-key.lock"


def claim(root: Path, inherited: int | None = None) -> int | None:
    """[LAW:single-enforcer] Each installation claims its own key lock. The source desk and Hands Client share theirs.
    A service exec has the original description, so a restart never releases the key between taps."""
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    descriptor = inherited if inherited is not None else os.open(key_file(root), os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(descriptor)
        return None
    except BaseException:
        os.close(descriptor)
        raise
    return descriptor


@contextmanager
def ownership(root: Path) -> Generator[bool]:
    descriptor = claim(root)
    try:
        yield descriptor is not None
    finally:
        if descriptor is not None:
            os.close(descriptor)


@asynccontextmanager
async def when_available(
    clock: Clock,
    granted: Callable[[], bool],
    claim: Callable[[], AbstractContextManager[bool]],
    listen: Callable[[], AbstractAsyncContextManager[None]],
    waiting: Callable[[str], None],
) -> AsyncGenerator[None]:
    async def acquire() -> None:
        last: str | None = None
        while True:
            reason = "Input Monitoring is unavailable"
            if granted():
                with claim() as owned:
                    if owned:
                        async with listen():
                            stopped: asyncio.Future[None] = asyncio.get_running_loop().create_future()
                            await stopped
                    reason = "Hands Client owns Right Shift"
            if reason != last:
                waiting(reason)
                last = reason
            await clock.sleep(1)

    async with asyncio.TaskGroup() as tasks:
        run: Coroutine[object, object, None] = acquire()
        listening = tasks.create_task(run)
        try:
            yield
        finally:
            _ = listening.cancel()
