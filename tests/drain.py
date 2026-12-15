"""The work a test gives the process's serial threads ends inside that test: each test's teardown ends by draining every
serial thread that has work left, so the next test begins with all of them idle. A plugin of its own, so a run in another
process can load it by name with `-p drain` beside `-p timeouts`, whose bounds it runs under; conftest registers both for
the suite.

[LAW:no-ambient-temporal-coupling] the MLX thread is the whole process's, and every test that uses MLX shares it: a test
that times out while its MLX work runs leaves that work running, and the next test's MLX work waited behind it, its own
bound already short (promptctl-testing-px1f.bno). The drain owns the idle thread a test begins on. It has no bound of its
own: it runs inside the teardown phase, under that phase's bound (tests/timeouts.py). Work that outlives the test's own
bound fails the test, and the drain waits it out under the suite's; work that outlives the suite's too stops the run
after its test, since every later test would wait on the same work.
"""

import time
from collections.abc import Callable, Generator, Iterable, Iterator
from typing import Protocol

import pytest
import timeouts
from _pytest.outcomes import Failed

from hands.threads import serial_threads


class Drainable(Protocol):
    """A thread whose work can be waited out: a serial thread, as the drain reads one."""

    @property
    def name(self) -> str: ...

    def idle(self) -> bool: ...

    def drain(self) -> None: ...


type Lines = Callable[[], Iterable[Drainable]]


def draining(lines: Lines = serial_threads) -> Iterator[str]:
    """Every line made idle: each with work left drained, and again while any has work, since a line one drains may give
    another more, as the Streaming line gives the MLX thread a piece per frame. The name of each, as its wait begins."""
    while busy := [line for line in lines() if not line.idle()]:
        for line in busy:
            yield line.name
            line.drain()


def waited_out(own: bool, fired: Callable[[], Failed | None], waited: list[str], lines: Lines = serial_threads) -> None:
    """Every line made idle, the name of each put in `waited` as its wait begins: a firing of the test's own bound, where
    the drain began under it (`own`), ends a wait that goes on under the suite's bound the firing armed, and the teardown
    ends in that firing all the same (tests/timeouts.py's `phase`), the latest firing recorded for it (`fired`). A firing
    of the suite's is raised, as the work has outlived both, and so is any other failure."""

    def drained() -> None:
        for name in draining(lines):
            waited.append(name)

    try:
        drained()
    except Failed as caught:
        # [LAW:no-silent-failure] only the recorded firing is waited past, as the phase raises that one.
        if not own or caught is not fired():
            raise
        drained()


# The name a drain is recorded under on the test's report: the lines it waited on, for how long, and whether it ended.
DRAINED = "drain.drained"


def drain(item: pytest.Item, lines: Lines = serial_threads) -> None:
    """[LAW:single-enforcer] the one drain of the work `item` left, wherever its teardown waits that work out: its own
    bound's firing in the wait fails the test once every line is idle, as the teardown ends in it, and work the suite's
    bound cannot wait out stops the run."""
    started, waited, ended = time.monotonic(), list[str](), False
    try:
        waited_out(not timeouts.own_spent(item), lambda: timeouts.firing(item), waited, lines)
        ended = True
    except BaseException:
        # [LAW:no-silent-failure] a drain that did not end leaves work on a line that every later test would wait on:
        # the run fails and stops after this test, once, as -x stops one, and the teardown fails with why, its own
        # failure chained under it, and the bound's firing saying what each serial thread was running and since when.
        item.session.shouldfail = f"{item.nodeid} left work on the serial threads that its teardown could not wait out"
        raise
    finally:
        # [LAW:nothing-unseen] what the test left, on its report, nothing included, and whether the drain ended: a test
        # whose report has no drain on it was never drained.
        item.user_properties.append(
            (
                DRAINED,
                {
                    "lines": list(dict.fromkeys(waited)),
                    "seconds": round(time.monotonic() - started, 3),
                    "ended": ended,
                },
            )
        )


@pytest.hookimpl(wrapper=True)
def pytest_runtest_teardown(item: pytest.Item) -> Generator[None, object, object]:
    """After the test's own teardown, inside its phase and under its bound, whether that teardown passed or failed."""
    try:
        return (yield)
    finally:
        drain(item)
