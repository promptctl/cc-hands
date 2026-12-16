"""The watchdog's process contract with a hung, interrupted or prematurely unmonitored pytest run."""

import os
import subprocess
import sys

import pytest
from conftest import beside_the_suite
from runwatchdog import ENDING, Process

pytestmark = pytest.mark.outside

# The bound and the watchdog's grace in the runs below: short, as only a firing whose handler cannot begin waits on them.
BOUND = GRACE = 0.5
# How long a run below has before this test kills it, so one the watchdog fails to end leaves no interpreter spinning in
# its regex: its start, the bound and the grace, many times over.
KILLED_AFTER = 60.0

# The run's watchdog, with GRACE, started as the plugin starts the machine's.
GRACED = f"""
import timeouts


def pytest_configure(config):
    config.stash[timeouts.WATCHDOG] = timeouts.watching(config, {GRACE})
"""

# A worker that holds the GIL for longer than the run lasts, as a regex backtracking holds it, while the main thread
# waits: once the bound fires, the main thread needs the GIL back to run the handler, and never gets it. Before it, a run
# nested in-process, which, as pytest's own faulthandler plugin ends it, leaves faulthandler's fatal handlers writing to
# fd 2, the capture's file while a test runs, and which loads this plugin, so it is watched by the process's watchdog.
HELD = """
import re
import threading

import pytest


@pytest.mark.timeout(60)
def test_nested(pytester):
    pytester.makepyfile("def test_passes(): pass")
    pytester.runpytest_inprocess("-p", "timeouts").assert_outcomes(passed=1)


def stuck():
    re.match(r"(a+)+$", "a" * 64 + "b")


def test_held():
    threading.Thread(target=stuck, daemon=True).start()
    threading.Event().wait()
"""


def test_a_run_whose_test_holds_its_bound_off_is_ended_naming_the_test_with_every_threads_stack(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    suite = beside_the_suite(pytester, monkeypatch)
    _ = suite.makeconftest(GRACED)
    _ = suite.makepyfile(test_hung=HELD)
    ran = suite.runpytest_subprocess(
        "-p", "pytester", "-p", "timeouts", f"--timeout={BOUND}", "--timeout-method=signal", timeout=KILLED_AFTER
    )
    assert ran.ret == -ENDING, ran.stderr.str()
    ran.stderr.fnmatch_lines(
        [
            "test_hung.py::test_held: its bound came due * s after the run last armed it,"
            f" and its handler had not begun {GRACE:.1f} s later*",
            "Thread * (most recent call first):",
            "*line * in stuck",
        ]
    )


def test_a_watchdog_that_ended_before_its_run_is_said_to_have_as_the_run_ends() -> None:
    heard_end, told = os.pipe()
    ended = subprocess.Popen([sys.executable, "-I", "-c", "raise SystemExit(3)"], stdin=heard_end)
    os.close(heard_end)
    with pytest.raises(RuntimeError, match="ended before the run did, with 3"):
        Process(ended, told).close()


# A test that does what a terminal's Ctrl-C does: SIGINT to the run's foreground process group.
INTERRUPTED = """
import os
import signal


def test_interrupted():
    os.killpg(0, signal.SIGINT)
"""


def test_a_ctrl_c_ends_the_run_with_its_interrupted_summary_and_its_watchdog_only_as_the_run_ends(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    suite = beside_the_suite(pytester, monkeypatch)
    _ = suite.makepyfile(test_interrupted=INTERRUPTED)
    # In a process group of its own, as a terminal's foreground job is, so the SIGINT reaches no process but its own.
    ran = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "timeouts", f"--timeout={KILLED_AFTER}", "--timeout-method=signal"],
        cwd=suite.path,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=KILLED_AFTER,
        start_new_session=True,
        check=False,
    )
    assert ran.returncode == pytest.ExitCode.INTERRUPTED, ran.stderr
    assert "watchdog" not in ran.stderr
