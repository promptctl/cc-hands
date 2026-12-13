"""A thread's wait broken off at a step a test names, by a signal whose handler raises, as pytest-timeout breaks off the
wait a test times out in: sent once the thread is inside the wait, which the thread itself rings as it enters it, so the
signal lands at that step, never by a bet or a poll on when the thread gets there."""

import concurrent.futures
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


# Where `concurrent.futures.wait` is defined, by name: the clock watch wraps waits, so the module's own attribute may be
# its wrapper, whose code is not the wait's.
WAIT = (sys.modules[concurrent.futures.Future.__module__].__file__, "wait")


def in_a_wait(code: CodeType) -> bool:
    """Whether `code` is the wait for a future's outcome, `concurrent.futures.wait`: the code pytest-timeout's signal
    lands in as a serial thread's `call` waits."""
    return (code.co_filename, code.co_qualname) == WAIT


@contextmanager
def broken_off_in_its_wait() -> Generator[Callable[[], None]]:
    """This thread's wait for a future's outcome broken off by a signal whose handler raises, as pytest-timeout's does:
    yields what breaks it off, called from another thread at the step a test holds, which waits until this thread is
    inside the wait and then sends the signal. This thread is the main thread, the only one a signal's handler runs on:
    `signal.signal` refuses to install one on any other."""
    waiter = threading.get_ident()

    def raised(_signum: int, _frame: FrameType | None) -> None:
        raise BrokenOff

    def break_off() -> None:
        entered.wait()
        signal.pthread_kill(waiter, signal.SIGUSR1)

    previous = signal.signal(signal.SIGUSR1, raised)
    try:
        with entering(in_a_wait) as entered:
            yield break_off
    finally:
        _ = signal.signal(signal.SIGUSR1, previous)
