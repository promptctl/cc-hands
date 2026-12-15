"""tests/timeouts.py's own reckoning, in this process: what a firing's report says each serial thread has run and for how
long, from the threads as each test and phase began, the chains it walks, whether a firing is raised where it lands, what
a phase whose bound fired ends in, and what a bound paused for a shared fixture resumes with. Its runs under
pytest-timeout are in tests/test_timeouts_contract_spawned.py."""

import asyncio
import signal
from collections.abc import AsyncGenerator
from dataclasses import dataclass

import pytest
import timeouts
from _pytest.outcomes import Failed
from _pytest.runner import get_reraise_exceptions
from landing import InMainTask, Landing, NoLoop, NoMainTask, OffMainTask
from pytest_timeout import Settings  # (untyped in pytest-timeout)
from timeouts import Looked, Timer, Watch

from hands.threads import SerialThread, Serving
from hands.virtualclock import VirtualClock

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


def test_a_suite_bound_this_plugin_cannot_read_is_refused_and_never_taken_for_none() -> None:
    with pytest.raises(pytest.UsageError):
        _ = Timer.suite(Settings(120, "signal", False, False))


def test_a_step_whose_async_generator_is_no_longer_running_ends_its_chain() -> None:
    async def generator() -> AsyncGenerator[None]:
        yield

    assert [line.strip().split()[:2] for line in timeouts.awaits(generator().asend(None))] == [
        ["awaiting", "<async_generator_asend"]
    ]


async def test_a_firing_off_the_main_task_is_raised_where_it_landed_once_that_task_outlived_one_and_anywhere_else_always() -> (
    None
):
    loop = asyncio.get_running_loop()
    landed = (
        NoLoop(),
        InMainTask(loop.create_future()),
        OffMainTask(loop, loop.create_future(), None),
        NoMainTask(loop, None),
    )
    assert [[timeouts.Ending(at, outlived).raised for at in landed] for outlived in (False, True)] == [
        [True, True, False, False],
        [True, True, True, True],
    ]


def fired(landed: Landing) -> timeouts.Fired:
    """A firing that landed at `landed`, the first in its phase."""
    return timeouts.Fired(Failed("Timeout"), timeouts.Ending(landed, outlived=False))


async def test_a_firing_off_a_main_task_outlives_one_before_it_only_off_that_same_task() -> None:
    loop = asyncio.get_running_loop()
    main, other = loop.create_future(), loop.create_future()
    off = OffMainTask(loop, main, None)
    assert [
        timeouts.outlived(None, off),
        timeouts.outlived(fired(off), off),
        timeouts.outlived(fired(OffMainTask(loop, other, None)), off),
        timeouts.outlived(fired(InMainTask(main)), off),
        timeouts.outlived(fired(NoMainTask(loop, None)), NoMainTask(loop, None)),
    ] == [False, True, False, False, True]


def test_a_phase_whose_bound_fired_ends_in_the_firing_after_a_pass_or_an_error_it_came_to_after_it(
    pytestconfig: pytest.Config,
) -> None:
    firing = fired(NoLoop())
    cancelled = asyncio.CancelledError("Timeout")
    ending_the_run = get_reraise_exceptions(pytestconfig)
    assert [timeouts.superseding(firing, raised, ending_the_run) for raised in (None, cancelled)] == [
        firing.firing,
        firing.firing,
    ]


def test_a_phase_ends_as_it_did_without_a_firing_or_in_its_own_firing_or_in_what_ends_the_run(
    pytestconfig: pytest.Config,
) -> None:
    firing, raised = fired(NoLoop()), RuntimeError("failed")
    ending_the_run = get_reraise_exceptions(pytestconfig)
    assert [
        timeouts.superseding(None, raised, ending_the_run),
        timeouts.superseding(firing, firing.firing, ending_the_run),
        *(timeouts.superseding(firing, ending(), ending_the_run) for ending in ending_the_run),
    ] == [None] * (2 + len(ending_the_run))


# What a test's own bound, the suite's, the test's own work before a shared fixture, and the fixture's setup each take, and
# what installing SIGALRM's handler takes, as a system call takes time: binary fractions all, so what a bound has left is
# exact, and any amount it is off by fails.
OWN, SUITE, BEFORE, SHARED, HANDLER = 10.0, 30.0, 2.5, 4.0, 0.25


@dataclass(frozen=True)
class Countdown:
    """The interval timer, started at `started` to fire `seconds` later."""

    started: float
    seconds: float


class SteppedTime:
    """The process's real time, on a clock the test steps: the interval timer a countdown on it, each start and stop
    recorded, never firing, and SIGALRM's handler kept as the process keeps it, each install taking `HANDLER` of it."""

    def __init__(self, clock: VirtualClock) -> None:
        self.clock = clock
        self.handler: timeouts.Handler = signal.SIG_DFL
        self.started: list[Countdown] = []
        self.stopped: list[float] = []

    def now(self) -> float:
        return self.clock.now()

    def handle(self, handler: timeouts.Handler) -> None:
        self.handler = handler
        self.clock.advance(HANDLER)

    def setitimer(self, seconds: float) -> None:
        match seconds:
            case 0:
                self.stopped.append(self.clock.now())
            case _:
                self.started.append(Countdown(self.clock.now(), seconds))


def test_a_bound_paused_for_a_shared_fixture_resumes_with_exactly_what_its_timer_had_left(
    pytester: pytest.Pytester,
) -> None:
    # A run of its own, so the timers it arms are its own and not this test's: armed by the plugin's own signal method,
    # on a time this test steps.
    module = pytester.makepyfile("def test_bounded(): pass")
    config = pytester.parseconfigure(
        module, "-p", "timeouts", f"--timeout={SUITE}", "--timeout-method=signal", "-p", "no:asyncio"
    )
    (item,) = pytester.genitems([pytester.getnode(config, module)])
    clock = VirtualClock()
    real = config.stash[timeouts.REAL_TIME] = SteppedTime(clock)
    # The test's own bound, armed as pytest-timeout arms it; its own work; then a shared fixture set up in it.
    config.hook.pytest_timeout_set_timer(item=item, settings=Settings(OWN, "signal", False, False))
    clock.advance(BEFORE)
    with timeouts.shared(config, "setup", "shared"):
        clock.advance(SHARED)
    own, suite, resumed = real.started
    paused, _ = real.stopped
    assert [own.seconds, suite.seconds, resumed.seconds] == [OWN, SUITE, own.started + own.seconds - paused]
