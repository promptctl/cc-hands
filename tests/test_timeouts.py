"""tests/timeouts.py's bound on a test's work, ending no later than what the run's `--session-timeout` has left, so a run CI
bounds in seconds ends inside its step's limit with the test it stopped named."""

import pytest
import timeouts


def test_a_setup_or_call_ends_no_later_than_the_session_and_a_teardown_keeps_its_own_bound() -> None:
    assert [
        timeouts.capped(120.0, None, "call"),
        timeouts.capped(120.0, 30.0, "setup"),
        timeouts.capped(10.0, 30.0, "call"),
        timeouts.capped(120.0, 30.0, "teardown"),
        timeouts.capped(120.0, -1.0, "teardown"),
    ] == [120.0, 30.0, 10.0, 120.0, 120.0]


def test_a_setup_or_call_that_starts_once_the_sessions_time_is_out_fails_saying_so() -> None:
    with pytest.raises(pytest.fail.Exception, match=r"session-timeout: the run's time was out"):
        _ = timeouts.capped(120.0, -1.0, "call")
