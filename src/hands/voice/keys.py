"""The keyboard edges: Right Shift and Right Command, from any app, reach the desk (`hands.voice.desk`); `q` typed in
hands' own terminal quits."""

import asyncio
import sys
import termios
import tty
from collections.abc import AsyncGenerator, Callable, Generator
from contextlib import asynccontextmanager, contextmanager
from functools import partial

from loguru import logger

from hands.clock import Clock
from hands.threads import tell
from hands.voice import eventtap, talkkey
from hands.voice.pushtotalk import KeyEvent, asked

QUIT = "q"


@asynccontextmanager
async def tapped(
    clock: Clock,
    into: Callable[[KeyEvent], None],
    tap: Callable[[Clock, Callable[[KeyEvent], None]], Callable[[], None]] = eventtap.tap,
) -> AsyncGenerator[None]:
    """Hand every keyboard event to `into` on the event loop while open, each press's LongPressed and TimedOut too: each
    event as `tap`, macOS's own unless another is given, hears it on a thread of its own."""
    loop = asyncio.get_running_loop()

    def arrived(event: KeyEvent) -> None:
        into(event)
        # [LAW:no-ambient-temporal-coupling] what each event asks to be told later is told at its instant on the clock the
        # press was stamped on; push-to-talk is the one owner of what that means, and ignores the
        # ones a release has made stale.
        for at, later in asked(event):
            clock.call_at(at, partial(into, later))

    def heard_on_the_tap(event: KeyEvent) -> None:
        # A key pressed once the loop has closed is let go of with the run.
        _ = tell(loop, arrived, event)

    stop = tap(clock, heard_on_the_tap)
    try:
        yield
    finally:
        stop()


@asynccontextmanager
async def desk_tapped(clock: Clock, into: Callable[[KeyEvent], None]) -> AsyncGenerator[None]:
    with talkkey.ownership(talkkey.directory()) as owned:
        if owned and eventtap.granted():
            async with tapped(clock, into):
                yield
        elif owned:
            logger.warning("The desk has no Input Monitoring grant. The hub is serving calls without a desk key.")
            yield
        else:
            logger.warning("Hands Client owns the global talk key. The hub is serving calls without a desk key.")
            yield


@contextmanager
def raw_terminal(fd: int) -> Generator[None]:
    """Put the terminal in cbreak mode for the duration and always restore it."""
    saved = termios.tcgetattr(fd)
    tty.setcbreak(fd)
    try:
        yield
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, saved)


async def drive_quit(quit: Callable[[], None]) -> None:
    """Read hands' own terminal until `q`, which is told to `quit`."""
    loop = asyncio.get_running_loop()
    fd = sys.stdin.fileno()
    typed: asyncio.Queue[str] = asyncio.Queue()
    loop.add_reader(fd, lambda: typed.put_nowait(sys.stdin.read(1)))
    try:
        with raw_terminal(fd):
            while await typed.get() != QUIT:
                pass
            quit()
    finally:
        loop.remove_reader(fd)
