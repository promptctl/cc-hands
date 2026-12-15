"""A signal sent to the main thread at a step a test names, as pytest-timeout's lands where a test times out: sent once the
thread is inside the step, which the thread itself rings as it enters it, and while the thread is held there, so the
signal lands at that step, never by a bet or a poll on when the thread gets there. A wait for a future broken off by a
handler of this module's, and pytest-timeout's own bound fired in a loop's select, are each sent this way."""

import concurrent.futures
import selectors
import signal
import sys
import threading
from collections.abc import Callable, Generator
from contextlib import contextmanager
from types import CodeType, FrameType
from typing import NoReturn

import pytest


class BrokenOff(Exception):
    """What a signal's handler raised into a wait, as pytest-timeout's raises its failure."""


class NeverSent(Exception):
    """A signal a block was to send at a step, never sent: the thread did not enter the step before the block ended."""


class Entered:
    """How deep a thread is inside the function `where` picks out, rung by the thread itself as it enters and leaves it
    (`sys.setprofile`), until the watch on it ends: what lets another thread act at that step of it."""

    def __init__(self, where: Callable[[CodeType], bool]) -> None:
        self._where = where
        # [LAW:types-are-the-program] a depth, not a flag: an inner frame's return leaves the thread inside an outer one.
        self._depth = 0
        self._acted = False
        self._ended = False
        self._changed = threading.Condition()

    def profiled(self, frame: FrameType, event: str, _arg: object) -> None:
        match event:
            case "call" | "return" if self._where(frame.f_code):
                with self._changed:
                    self._depth += 1 if event == "call" else -1
                    self._changed.notify_all()
            case _:
                pass

    def at_entry(self, act: Callable[[], None]) -> None:
        """`act`, once the thread is inside `where`, done holding the thread there: its leaving waits on the lock `act`
        runs under. Nothing, once the watch has ended."""
        with self._changed:
            _ = self._changed.wait_for(lambda: self._depth > 0 or self._ended)
            if not self._ended:
                act()
                self._acted = True

    def end(self) -> bool:
        """The watch over, and whether anything was done at the step: whatever waits to act there returns, having done
        nothing."""
        with self._changed:
            self._ended = True
            self._changed.notify_all()
            return self._acted


@contextmanager
def signalled_inside(where: Callable[[CodeType], bool], signum: signal.Signals) -> Generator[Callable[[], None]]:
    """[LAW:one-source-of-truth] the one way a test signals at a step: what sends this thread `signum` once it is inside
    `where` in the block, holding it there, so the signal lands inside `where`. Called from another thread, it waits until
    then, and sends nothing once the block has ended: a block that ends with the signal unsent fails, by NeverSent, with
    whatever it ended in chained. This thread is the main thread, the only one a signal's handler runs on, and the one
    watched: `sys.setprofile` watches only the thread that sets it."""
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError(f"a signal's handler runs only on the main thread, not on {threading.current_thread()!r}")
    target, entered, previous = threading.get_ident(), Entered(where), sys.getprofile()
    sys.setprofile(entered.profiled)
    try:
        yield lambda: entered.at_entry(lambda: signal.pthread_kill(target, signum))
    finally:
        sys.setprofile(previous)
        if not entered.end():
            raise NeverSent(f"{signum.name} was never sent: the thread never entered {where!r} in the block")


# The waits for a future's outcome, by name where they are defined, `concurrent.futures.wait` and a future's own `result`:
# the clock watch wraps waits, so the module's own attributes may be its wrappers, whose code is not the wait's.
_FUTURES = sys.modules[concurrent.futures.Future.__module__].__file__
WAITS = frozenset({(_FUTURES, "wait"), (_FUTURES, "Future.result")})


def in_a_wait(code: CodeType) -> bool:
    """Whether `code` is a wait for a future's outcome: the code pytest-timeout's signal lands in as a serial thread's
    `call` waits, or as a thread waits on work it submitted to one."""
    return (code.co_filename, code.co_qualname) in WAITS


def _broken_off(_signum: int, _frame: FrameType | None) -> NoReturn:
    raise BrokenOff


@contextmanager
def broken_off_in_its_wait() -> Generator[Callable[[], None]]:
    """This thread's wait for a future's outcome broken off by a signal whose handler raises, as pytest-timeout's does:
    yields what breaks it off, called from another thread at the step a test holds, which waits until this thread is
    inside the wait and then sends the signal."""
    signum = signal.SIGUSR1
    previous = signal.signal(signum, _broken_off)
    try:
        with signalled_inside(in_a_wait, signum) as break_off:
            yield break_off
    finally:
        _ = signal.signal(signum, previous)


def in_select(code: CodeType) -> bool:
    """Whether `code` is a selector's select, by its name in `selectors`, whichever selector class the loop runs: where an
    event loop waits with nothing ready, as a stuck async test's does."""
    return (code.co_filename, code.co_name) == (selectors.__file__, "select")


@contextmanager
def fired_in_select() -> Generator[Callable[[], None]]:
    """What fires pytest-timeout's bound by its own signal once this thread waits in its loop's select in the block, where a
    stuck async test sits: called from another thread, at once or at a step a test holds, it lands there, at no clock's
    say. A block that ends with the bound unfired ends the run (`pytest.exit`), the one outcome a phase whose bound fired
    reports in place of that firing: the clock's firing standing in for this one would otherwise pass for it."""
    try:
        with signalled_inside(in_select, signal.SIGALRM) as fire:
            yield fire
    except NeverSent as never:
        pytest.exit(f"pytest-timeout's bound was to be fired by hand in select: {never}")
