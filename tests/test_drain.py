"""tests/drain.py: the work a test gives the process's serial threads ends inside that test, and a test that times out
while its MLX work runs fails alone, its report saying what ran and since when, never the next test that waits behind it.
The runs are in another process of their own, as pytest-timeout's timer and its signal are the whole process's."""

import os
from dataclasses import dataclass
from pathlib import Path

import drain
import pytest
import timeouts


@dataclass
class Line:
    """A line the drain reads: busy until drained, and draining it gives the line it feeds work."""

    name: str
    busy: bool
    feeds: "Line | None" = None
    drains: int = 0

    def idle(self) -> bool:
        return not self.busy

    def drain(self) -> None:
        self.drains += 1
        self.busy = False
        if self.feeds is not None:
            self.feeds.busy = True


def test_a_drain_waits_out_the_work_a_line_it_drained_gave_another_and_names_each_it_waited_on() -> None:
    # As the Streaming line gives the MLX thread a piece per frame: the MLX thread idle as the drain begins.
    mlx = Line("MLX", busy=False)
    streaming, idle = Line("Streaming", busy=True, feeds=mlx), Line("idle", busy=False)
    assert drain.drained(lambda: [mlx, streaming, idle]) == ["Streaming", "MLX"]
    assert [(line.busy, line.drains) for line in (mlx, streaming, idle)] == [(False, 1), (False, 1), (False, 0)]


def test_a_drain_with_every_line_idle_waits_on_none() -> None:
    assert drain.drained(lambda: [Line("idle", busy=False)]) == []


# Each test's bound, and how far past it the first test's MLX work runs: far enough that the next test begins inside it
# where nothing waits it out, and short of the teardown's own bound, which waits it out.
BOUND = ["--timeout=2"]

LEFT_RUNNING = """
import time

from hands.threads import serial_threads
from hands.voice import mlxthread

def test_whose_mlx_work_outlives_its_bound():
    mlxthread.call(lambda on: time.sleep(3))

def test_that_begins_after_it():
    assert [line.name for line in serial_threads() if not line.idle()] == []
"""

NEVER_ENDS = """
import threading

from hands.voice import mlxthread

def test_whose_mlx_work_never_ends():
    mlxthread.call(lambda on: threading.Event().wait())

def test_never_begun():
    pass
"""


@pytest.fixture
def suite(pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch) -> pytest.Pytester:
    """A run's directory holding each suite above as a module of its own, beside the plugins loaded by name from this
    directory, with the test modules they import."""
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(Path(timeouts.__file__).parent), str(pytester.path)]))
    _ = pytester.makepyfile(test_left_running=LEFT_RUNNING, test_never_ends=NEVER_ENDS)
    return pytester


def run(suite: pytest.Pytester, *args: str) -> pytest.RunResult:
    # A run that never ends is ended by this bound, failing the test.
    return suite.runpytest_subprocess("-p", "timeouts", *BOUND, "--timeout-method=signal", *args, timeout=60)


@pytest.mark.outside
def test_a_test_whose_mlx_work_outlives_its_bound_fails_alone_saying_what_ran_and_the_next_begins_with_it_ended(
    suite: pytest.Pytester,
) -> None:
    ran = run(suite, "-p", "drain", "--junitxml=report.xml", "test_left_running.py")
    ran.assert_outcomes(failed=1, passed=1)
    ran.stdout.fnmatch_lines(
        [
            "*test_whose_mlx_work_outlives_its_bound timed out:",
            "serial thread MLX: piece * running since its call began*",
        ]
    )
    report = (suite.path / "report.xml").read_text()
    assert (drain.DRAINED in report, "MLX" in report) == (True, True)


@pytest.mark.outside
def test_without_the_drain_the_test_after_one_whose_mlx_work_outlived_its_bound_begins_inside_that_work(
    suite: pytest.Pytester,
) -> None:
    run(suite, "test_left_running.py").assert_outcomes(failed=2)


@pytest.mark.outside
def test_mlx_work_its_tests_teardown_cannot_wait_out_stops_the_run_there_once(suite: pytest.Pytester) -> None:
    ran = run(suite, "-p", "drain", "test_never_ends.py")
    assert ran.ret == pytest.ExitCode.TESTS_FAILED
    ran.stdout.fnmatch_lines(
        [
            "*test_whose_mlx_work_never_ends left work on the serial threads that its teardown's bound could not wait out*"
        ]
    )
    assert "test_never_begun" not in ran.stdout.str()
