"""The run's watchdog (tests/runwatchdog.py): what the run tells it, what it hears as it reads the run's lines, what it
says as it ends the run, and, in runs of their own, that it ends one whose test's bound cannot end the test, naming the
test, with every thread's stack. When the run tells it is tests/test_timeouts.py's."""

import os
import subprocess
import sys

import pytest
from conftest import beside_the_suite
from runwatchdog import ENDING, Heard, Process, Watched, Watching, decoded, encoded, said

# A node id holding what a line could be broken on: a space, and a newline.
TEST = "tests/test_a.py::test_b[a case\nover two lines]"


@pytest.mark.parametrize(
    ("watching", "heard"),
    [(Watching(TEST, 79.75), Watching(TEST, 79.75)), (Watching(TEST, 60), Watching(TEST, 60.0)), (None, None)],
)
def test_what_the_run_tells_is_one_line_the_watchdog_hears_as_it_was_told(
    watching: Watching | None, heard: Watching | None
) -> None:
    line = encoded(watching)
    assert line.count(b"\n") == 1
    assert line.endswith(b"\n")
    assert decoded(line) == heard


@pytest.mark.parametrize("line", [b"80.0", b'["tests/test_a.py::test_b"]', b'[80.0, "tests/test_a.py::test_b"]'])
def test_a_line_the_run_could_not_have_told_is_refused(line: bytes) -> None:
    with pytest.raises(ValueError, match="neither a bound nor a stop"):
        _ = decoded(line)


def test_a_bound_comes_due_once_it_and_the_grace_have_passed_from_when_it_was_heard() -> None:
    heard = Heard(None, b"").hearing(encoded(Watching(TEST, 80.0)), 100.0, 10.0)
    assert heard == Heard(Watched(Watching(TEST, 80.0), 190.0), b"")


def test_a_line_read_in_parts_is_heard_once_the_run_ends_it() -> None:
    line = encoded(Watching(TEST, 80.0))
    begun = Heard(None, b"").hearing(line[:7], 100.0, 10.0)
    assert begun == Heard(None, line[:7])
    assert begun.hearing(line[7:], 101.0, 10.0) == Heard(Watched(Watching(TEST, 80.0), 191.0), b"")


def test_the_last_line_a_read_ends_stands_in_for_each_before_it() -> None:
    told = encoded(Watching(TEST, 80.0)) + encoded(None) + encoded(Watching("tests/test_c.py::test_d", 5.0))
    assert Heard(None, b"").hearing(told, 100.0, 10.0).watched == Watched(
        Watching("tests/test_c.py::test_d", 5.0), 115.0
    )
    assert Heard(None, b"").hearing(told + encoded(None), 100.0, 10.0).watched is None


def test_what_it_says_is_what_it_saw_and_no_cause_it_could_only_guess() -> None:
    assert said(Watched(Watching("tests/test_a.py::test_b", 79.75), 190.0), 10.0) == (
        "\ntests/test_a.py::test_b: its bound came due 79.8 s after the run last armed it, and its handler had not begun"
        " 10.0 s later, so the run's main thread has run no Python since. The run's watchdog ends the run"
        " (tests/runwatchdog.py); every thread's stack follows.\n"
    )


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


@pytest.mark.outside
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


@pytest.mark.outside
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


@pytest.mark.outside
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
