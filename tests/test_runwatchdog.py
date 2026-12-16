"""The run's watchdog (tests/runwatchdog.py): what it hears the run say, what it says as it ends the run, and, in runs of
their own, that it ends one whose test's bound cannot end the test, naming the test, with every thread's stack. When
the run arms it and stands it down is tests/test_timeouts.py's."""

import signal

import pytest
from conftest import beside_the_suite
from runwatchdog import Watched, heard, said


def test_a_bound_is_heard_with_its_test_and_comes_due_once_it_and_the_grace_have_passed() -> None:
    assert heard("80.0 tests/test_a.py::test_b[a case]", 100.0, 10.0) == Watched(
        "tests/test_a.py::test_b[a case]", 80.0, 190.0
    )


def test_an_empty_line_stands_the_watchdog_down() -> None:
    assert heard("", 100.0, 10.0) is None


@pytest.mark.parametrize("line", ["80.0", "80.0 ", "eighty tests/test_a.py::test_b"])
def test_a_line_that_is_neither_a_bound_nor_a_stand_down_is_refused(line: str) -> None:
    with pytest.raises(ValueError, match=r"neither a bound nor a stand-down|could not convert"):
        _ = heard(line, 100.0, 10.0)


def test_what_it_says_is_what_it_saw_and_no_cause_it_could_only_guess() -> None:
    assert said(Watched("tests/test_a.py::test_b", 79.75, 190.0), 10.0) == (
        "\ntests/test_a.py::test_b: its bound fired 79.8 s after the run last armed it, and its handler had not begun"
        " 10.0 s later, so the run's main thread has run no Python since. The run's watchdog ends the run"
        " (tests/runwatchdog.py); every thread's stack follows.\n"
    )


# The bound and the watchdog's grace in the runs below: short, as only a firing whose handler cannot begin waits on them.
BOUND = GRACE = 0.5

# The run's watchdog, with GRACE, started as the plugin starts the machine's.
GRACED = f"""
import timeouts


def pytest_configure(config):
    config.stash[timeouts.WATCHDOG] = timeouts.watching(config, {GRACE})
"""

# A worker that holds the GIL for longer than the run lasts, as a regex backtracking holds it, while the main thread
# waits: once the bound fires, the main thread needs the GIL back to run the handler, and never gets it.
HELD = """
import re
import threading


def stuck():
    re.match(r"(a+)+$", "a" * 64 + "b")


def test_held():
    threading.Thread(target=stuck, daemon=True).start()
    threading.Event().wait()
"""


@pytest.mark.outside
def test_a_run_whose_test_holds_its_bound_off_is_ended_naming_the_test_with_every_threads_stack(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    suite = beside_the_suite(pytester, monkeypatch)
    _ = suite.makeconftest(GRACED)
    _ = suite.makepyfile(test_hung=HELD)
    # A run the watchdog fails to end is ended by this test's own bound.
    ran = suite.runpytest_subprocess("-p", "timeouts", f"--timeout={BOUND}", "--timeout-method=signal")
    assert ran.ret == -signal.SIGABRT, ran.stderr.str()
    ran.stderr.fnmatch_lines(
        [
            "test_hung.py::test_held: its bound fired * s after the run last armed it,"
            f" and its handler had not begun {GRACE:.1f} s later*",
            "Fatal Python error: Aborted",
            "*line * in stuck",
        ]
    )


@pytest.mark.outside
def test_a_run_with_faulthandler_off_stops_before_any_test(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    suite = beside_the_suite(pytester, monkeypatch)
    _ = suite.makepyfile(test_any="def test_any(): pass")
    ran = suite.runpytest_subprocess("-p", "timeouts", "-p", "no:faulthandler")
    assert ran.ret == pytest.ExitCode.USAGE_ERROR, ran.stderr.str()
    ran.stderr.fnmatch_lines(["*faulthandler is off*"])
