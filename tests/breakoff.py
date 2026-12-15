"""A thread's wait broken off at a step a test names, by a signal whose handler raises, as pytest-timeout breaks off the
wait a test times out in: sent once the thread is inside the wait, which the thread itself rings as it enters it, so the
signal lands at that step, never by a bet or a poll on when the thread gets there."""

import concurrent.futures
import selectors
import signal
import sys
import threading
from collections.abc import Callable, Generator
from contextlib import contextmanager
from types import CodeType, FrameType


class BrokenOff(Exception):
    """What a signal's handler raised into a wait, as pytest-timeout's raises its failure."""


class Entered:
    """Whether a thread is inside the function `where` picks out, rung by the thread itself as it enters and leaves it
    (`sys.setprofile`): what lets another thread act at that step of it."""

    def __init__(self, where: Callable[[CodeType], bool]) -> None:
        self._where = where
        self._inside = False
        self._changed = threading.Condition()

    def profiled(self, frame: FrameType, event: str, _arg: object) -> None:
        match event:
            case "call" | "return" if self._where(frame.f_code):
                with self._changed:
                    self._inside = event == "call"
                    self._changed.notify_all()
            case _:
                pass

    def wait(self) -> None:
        """Until the thread is inside `where`: at once where it is now."""
        with self._changed:
            _ = self._changed.wait_for(lambda: self._inside)


@contextmanager
def entering(where: Callable[[CodeType], bool]) -> Generator[Entered]:
    """This thread's entries into `where`, rung for the length of the block."""
    entered, previous = Entered(where), sys.getprofile()
    sys.setprofile(entered.profiled)
    try:
        yield entered
    finally:
        sys.setprofile(previous)


@contextmanager
def signalled_inside(where: Callable[[CodeType], bool], signum: signal.Signals) -> Generator[Callable[[], None]]:
    """What sends this thread `signum` once it is inside `where` in the block: called from another thread, it waits until
    this thread enters `where`, then sends the signal. This thread is the one `entering` watches, the only one it can
    say is inside."""
    target = threading.get_ident()
    with entering(where) as entered:

        def send() -> None:
            entered.wait()
            signal.pthread_kill(target, signum)

        yield send


# The waits for a future's outcome, by name where they are defined, `concurrent.futures.wait` and a future's own `result`:
# the clock watch wraps waits, so the module's own attributes may be its wrappers, whose code is not the wait's.
_FUTURES = sys.modules[concurrent.futures.Future.__module__].__file__
WAITS = frozenset({(_FUTURES, "wait"), (_FUTURES, "Future.result")})


def in_a_wait(code: CodeType) -> bool:
    """Whether `code` is a wait for a future's outcome: the code pytest-timeout's signal lands in as a serial thread's
    `call` waits, or as a thread waits on work it submitted to one."""
    return (code.co_filename, code.co_qualname) in WAITS


@contextmanager
def broken_off_in_its_wait() -> Generator[Callable[[], None]]:
    """This thread's wait for a future's outcome broken off by a signal whose handler raises, as pytest-timeout's does:
    yields what breaks it off, called from another thread at the step a test holds, which waits until this thread is
    inside the wait and then sends the signal. This thread is the main thread, the only one a signal's handler runs on:
    `signal.signal` refuses to install one on any other."""

    def raised(_signum: int, _frame: FrameType | None) -> None:
        raise BrokenOff

    previous = signal.signal(signal.SIGUSR1, raised)
    try:
        with signalled_inside(in_a_wait, signal.SIGUSR1) as break_off:
            yield break_off
    finally:
        _ = signal.signal(signal.SIGUSR1, previous)


def in_select(code: CodeType) -> bool:
    """Whether `code` is a selector's select: where an event loop waits with nothing ready, as a stuck async test's
    does."""
    return (code.co_filename, code.co_name) == (selectors.__file__, "select")


@contextmanager
def fired_in_select() -> Generator[None]:
    """pytest-timeout's bound fired by its own signal once this thread waits in its loop's select in the block, where a
    stuck async test sits, so where it lands depends on no clock."""
    with signalled_inside(in_select, signal.SIGALRM) as fire:
        threading.Thread(target=fire, daemon=True).start()
        yield
