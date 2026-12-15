"""Exclusive access to desk audio and the global talk key across independent Hands homes."""

import asyncio
import fcntl
from collections.abc import AsyncGenerator, Callable, Coroutine, Generator
from contextlib import AbstractAsyncContextManager, AbstractContextManager, asynccontextmanager, contextmanager
from dataclasses import dataclass
from pathlib import Path

from hands.clock import Clock


def directory() -> Path:
    return Path.home() / "Library/Application Support/Hands Client"


@dataclass(frozen=True)
class DeskAudio:
    """A desk can own its microphone before acquiring Right Shift or while a client has the key."""

    root: Path

    @property
    def lock(self) -> Path:
        return self.root / "desk-audio.lock"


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
