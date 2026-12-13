"""A wait for a future's result broken off at a step a test names, by a signal whose handler raises, as pytest-timeout
breaks off the wait a test times out in."""

import concurrent.futures
import signal
import sys
import threading
from collections.abc import Generator
from contextlib import contextmanager
from types import FrameType

import clockwatch


class BrokenOff(Exception):
    """What a signal's handler raised into a wait, as pytest-timeout's raises its failure."""


# The frames a wait for a future's result runs through below `Future.result`: threading's own, and the clock watch's.
WAITING = (threading.__file__, clockwatch.__file__)

# Where `Future.result` is defined, by name: the clock watch wraps the method, so its own code is not the frame's.
RESULT = (sys.modules[concurrent.futures.Future.__module__].__file__, "Future.result")


def waiting_for_an_answer(frame: FrameType | None) -> bool:
    """Whether a thread whose innermost frame is `frame` is inside a future's wait for its result, there and nowhere
    further out: pytest's own stack runs through other waits."""
    while frame is not None and frame.f_code.co_filename in WAITING:
        frame = frame.f_back
    return frame is not None and (frame.f_code.co_filename, frame.f_code.co_qualname) == RESULT


@contextmanager
def broken_off_in_its_wait(at: threading.Event) -> Generator[None]:
    """This thread's wait for a future's result broken off by a signal whose handler raises, as pytest-timeout's does, sent
    once `at` is set and the thread is inside that wait: the signal lands at that step, never by a bet on when it gets
    there, and a wait before it, however short, is let be. A block that ends without reaching the step is sent none."""
    waiter, ended = threading.main_thread(), threading.Event()

    def raised(_signum: int, _frame: FrameType | None) -> None:
        raise BrokenOff

    def send() -> None:
        while not (
            at.is_set() and waiting_for_an_answer(sys._current_frames().get(waiter.ident or 0))
        ):  # (sys documents it)
            if ended.is_set():
                return
        signal.pthread_kill(waiter.ident or 0, signal.SIGUSR1)

    previous = signal.signal(signal.SIGUSR1, raised)
    sender = threading.Thread(target=send, name="breaks the wait off")
    try:
        sender.start()
        yield
    finally:
        ended.set()
        sender.join()
        _ = signal.signal(signal.SIGUSR1, previous)
