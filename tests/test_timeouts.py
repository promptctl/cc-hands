"""tests/timeouts.py's own reckoning, in this process: what a firing's report says each serial thread has run and for how
long, from the threads as each test and phase began, and the chains it walks; and a bound ending no later than what the
run's `--session-timeout` has left. Its runs under pytest-timeout are in tests/test_timeouts_contract_spawned.py."""

from collections.abc import AsyncGenerator
from typing import cast

import pytest
import timeouts
from pytest_timeout import Settings  # (untyped in pytest-timeout)
from timeouts import Looked, Timer, Watch

from hands.threads import SerialThread, Serving

LINE = SerialThread("watched")


def looked(at: float, serving: Serving) -> Looked:
    """The watched line doing `serving`, read at `at`."""
    return Looked(at, {LINE: serving}, at)


def test_a_piece_running_as_its_test_began_is_said_to_have_run_at_least_since_then() -> None:
    watch = Watch()
    watch.test_began(looked(10.0, Serving(3, True, 0)))
    watch.phase_began("call", looked(11.0, Serving(3, True, 0)))
    assert watch.aged(LINE, looked(14.0, Serving(3, True, 1))) == (
        "serial thread watched: piece 3 running since before this test began, at least 4.0 s, 1 waiting"
    )


def test_a_piece_first_seen_running_as_a_phase_began_is_said_to_have_run_at_least_since_that_phase() -> None:
    watch = Watch()
    watch.test_began(looked(10.0, Serving(3, False, 0)))
    watch.phase_began("teardown", looked(12.0, Serving(4, True, 0)))
    assert watch.aged(LINE, looked(14.5, Serving(4, True, 0))) == (
        "serial thread watched: piece 4 running since before its teardown began, at least 2.5 s, 0 waiting"
    )


def test_a_piece_no_sighting_saw_running_is_said_to_have_begun_since_the_phase_did() -> None:
    watch = Watch()
    # The piece seen as the test began has ended, and the one running now is another.
    watch.test_began(looked(10.0, Serving(3, True, 0)))
    watch.phase_began("call", looked(11.0, Serving(3, True, 0)))
    assert watch.aged(LINE, looked(13.0, Serving(5, True, 0))) == (
        "serial thread watched: piece 5 running since its call began, at most 2.0 s, 0 waiting"
    )


def test_a_line_running_nothing_is_said_to_with_what_waits() -> None:
    watch = Watch()
    watch.test_began(looked(10.0, Serving(3, True, 0)))
    assert watch.aged(LINE, looked(13.0, Serving(3, False, 2))) == "serial thread watched: running nothing, 2 waiting"


def test_a_suite_bound_of_nothing_is_no_timer_and_any_other_is_one_armed_as_it_was_resolved() -> None:
    bounded = Settings(120.0, "signal", False, False)
    assert (
        Timer.suite(Settings(0.0, "signal", False, False)),
        Timer.suite(Settings(None, "signal", False, False)),
        Timer.suite(bounded),
    ) == (None, None, Timer(120.0, "signal", False, False))
    assert Timer.read(bounded).settings == bounded


def test_a_step_whose_async_generator_is_no_longer_running_ends_its_chain() -> None:
    async def generator() -> AsyncGenerator[None]:
        yield

    assert [line.strip().split()[:2] for line in timeouts.awaits(generator().asend(None))] == [
        ["awaiting", "<async_generator_asend"]
    ]


def test_a_setup_or_call_ends_no_later_than_the_session_and_a_teardown_the_release_past_it() -> None:
    end = timeouts.Ending(30.0, 20.0)
    assert [
        timeouts.capped(120.0, None, "call"),
        timeouts.capped(120.0, end, "setup"),
        timeouts.capped(10.0, end, "call"),
        timeouts.capped(120.0, end, "teardown"),
        timeouts.capped(120.0, timeouts.Ending(-5.0, 20.0), "teardown"),
    ] == [120.0, 30.0, 10.0, 50.0, 15.0]


@pytest.mark.parametrize(
    ("end", "when"), [(timeouts.Ending(-1.0, 20.0), "call"), (timeouts.Ending(-21.0, 20.0), "teardown")]
)
def test_work_that_starts_once_the_session_has_no_time_left_for_it_fails_saying_so(
    end: timeouts.Ending, when: timeouts.When
) -> None:
    with pytest.raises(
        pytest.fail.Exception, match=rf"session-timeout: the run's time was out before this {when} started"
    ):
        _ = timeouts.capped(120.0, end, when)


@pytest.mark.parametrize("cut", [True, False], ids=["cut-by-the-session", "the-tests-own"])
def test_a_firing_cut_short_by_the_session_says_its_time_ran_out_and_one_of_the_tests_own_bound_is_pytest_timeouts(
    cut: bool, request: pytest.FixtureRequest
) -> None:
    timeout = pytest.fail.Exception("Timeout (>3.0s) from pytest-timeout.")
    # pytest types `node` as unknown on a fixture request: a test's own is its item.
    item = cast(pytest.Item, request.node)
    fired = timeouts.Armed(item, Timer(3.0, "signal", False, False), 0.0, spent=False, cut=cut)
    failure = timeouts.ended(fired, timeout)
    if cut:
        assert str(failure).startswith("session-timeout: the run's time ran out under this test, 3.0 s after"), failure
    else:
        assert failure is timeout
