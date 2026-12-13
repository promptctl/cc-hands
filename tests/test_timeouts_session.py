"""tests/timeouts.py held to a pytest run in a process of its own: a test still running as the run's `--session-timeout` runs
out is ended there, named, and the run stops, on the machine's time that pytest-timeout's timer runs on."""

import os
import time
from pathlib import Path

import pytest

pytestmark = pytest.mark.outside

SLOW = """
import threading

def test_quick():
    pass

def test_slow():
    threading.Event().wait(60)

def test_after():
    pass
"""


def test_a_test_still_running_as_the_sessions_time_runs_out_is_ended_there_named_and_the_run_stops(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ = pytester.makepyfile(SLOW)
    # The plugin and what it imports are the suite's own modules, which the run in its own process finds on its path.
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(Path(__file__).parent), os.environ.get("PYTHONPATH", "")]))
    started = time.monotonic()
    result = pytester.runpytest_subprocess("-p", "timeouts", "-p", "no:asyncio", "--timeout=60", "--session-timeout=3")
    # The slow test's own bound is 60 s: the run ending well before it is the session's end ending it.
    assert time.monotonic() - started < 30, result.stdout.str()
    result.assert_outcomes(passed=1, failed=1)
    result.stdout.fnmatch_lines(
        ["*test_slow timed out*", "*session-timeout: the run's time ran out under this test*", "*session-timeout: 3*"]
    )


# A rule of the run holding one test to a ceiling, as conftest's quarantine holds a quarantined test to its price.
CEILING = """
import timeouts

def pytest_collection_modifyitems(items):
    for item in items:
        if item.name == "test_stalls":
            item.stash[timeouts.CEILING] = 1.0
"""

STALLS = """
import threading

def test_stalls():
    threading.Event().wait(60)

def test_after():
    pass
"""


def test_a_test_held_to_a_ceiling_is_ended_there_and_leaves_the_session_its_time_for_the_tests_after_it(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ = pytester.makeconftest(CEILING)
    _ = pytester.makepyfile(STALLS)
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(Path(__file__).parent), os.environ.get("PYTHONPATH", "")]))
    started = time.monotonic()
    result = pytester.runpytest_subprocess("-p", "timeouts", "-p", "no:asyncio", "--timeout=60", "--session-timeout=20")
    # The stall's own bound is 60 s and the session's 20 s: the run ending well inside both is the ceiling ending it.
    assert time.monotonic() - started < 15, result.stdout.str()
    result.assert_outcomes(passed=1, failed=1)
    result.stdout.fnmatch_lines(["*Failed: Timeout (>*s) from pytest-timeout.*", "*test_stalls timed out*"])


HOLDING = """
import threading

import pytest

@pytest.fixture
def held():
    yield
    threading.Event().wait(60)

def test_holding(held):
    threading.Event().wait(60)

def test_after():
    pass
"""


def test_a_teardown_still_holding_past_the_sessions_end_is_ended_its_release_after_and_the_run_stops(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ = pytester.makepyfile(HOLDING)
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(Path(__file__).parent), os.environ.get("PYTHONPATH", "")]))
    started = time.monotonic()
    result = pytester.runpytest_subprocess(
        "-p", "timeouts", "-p", "no:asyncio", "--timeout=60", "--session-timeout=3", "-o", "session_release=2"
    )
    # The teardown's own bound is 60 s: the run ending well before it is the release past the session's end ending it.
    assert time.monotonic() - started < 30, result.stdout.str()
    result.assert_outcomes(failed=1, errors=1)
    result.stdout.fnmatch_lines(["*test_holding timed out*", "*session-timeout: 3*"])
