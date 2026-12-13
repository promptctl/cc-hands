"""The work a test gives the process's serial threads ends inside that test: each test's teardown ends by draining every
serial thread that has work left, so the next test begins with all of them idle. A plugin of its own, so a run in another
process can load it by name with `-p drain`; conftest registers it for the suite.

[LAW:no-ambient-temporal-coupling] the MLX thread is the whole process's, and every test that uses MLX shares it: a test
that times out while its MLX work runs leaves that work running, and the next test's MLX work waited behind it, its own
bound already short (promptctl-testing-px1f.bno). The drain owns the idle thread a test begins on. It has no bound of its
own: it runs inside the teardown phase, under that phase's bound (tests/timeouts.py), and a drain that bound ends stops
the run there, since every later test would wait on the same work.
"""

import time
from collections.abc import Callable, Generator, Iterable
from typing import Protocol

import pytest

from hands.threads import serial_threads


class Drainable(Protocol):
    """A thread whose work can be waited out: a serial thread, as the drain reads one."""

    @property
    def name(self) -> str: ...

    def idle(self) -> bool: ...

    def drain(self) -> None: ...


def drained(lines: Callable[[], Iterable[Drainable]] = serial_threads) -> list[str]:
    """Every line idle: each with work left drained, and again while any has work, since a line one drains may give
    another more, as the Streaming line gives the MLX thread a piece per frame. The names of those waited on, in order."""
    waited = list[str]()
    while busy := [line for line in lines() if not line.idle()]:
        for line in busy:
            line.drain()
        waited += [line.name for line in busy]
    return waited


# The name a drain that waited is recorded under on the test's report: the lines it waited on, and for how long.
DRAINED = "drain.drained"


@pytest.hookimpl(wrapper=True)
def pytest_runtest_teardown(item: pytest.Item) -> Generator[None, object, object]:
    """After the test's own teardown, inside its phase and under its bound, whether that teardown passed or failed."""
    try:
        return (yield)
    finally:
        started = time.monotonic()
        try:
            waited = drained()
        except pytest.fail.Exception as fired:
            # [LAW:no-silent-failure] the teardown's bound fired with work still on a line: every later test would wait on
            # it, so the run stops here, once, its firing above saying what each serial thread was running and since when.
            raise pytest.exit.Exception(
                f"{item.nodeid} left work on the serial threads that its teardown's bound could not wait out", 1
            ) from fired
        # [LAW:nothing-unseen] what the test left, on its report: a test that left nothing has nothing recorded.
        if waited:
            item.user_properties.append((DRAINED, {"lines": waited, "seconds": round(time.monotonic() - started, 3)}))
