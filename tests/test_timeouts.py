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
from runwatchdog import Watching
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


# What a test's own bound and the suite's take, the test's own work before a shared fixture and the fixture's setup, and
# what each system call takes, as installing SIGALRM's handler and starting and stopping the countdown do: binary
# fractions all, so what a countdown has left is exact, and a remainder off by any amount fails, as does a reading of the
# clock on the wrong side of any system call. (A countdown starts as its start returns and stops as its stop is called,
# the instants a deadline read after the one and a remainder read before the other are exact at; where inside the call
# the machine's own timer starts or stops, no test of this process can see.)
OWN, SUITE, BEFORE, SHARED, CALL = 10.0, 30.0, 2.5, 4.0, 0.25


@dataclass(frozen=True)
class Started:
    """The interval timer's countdown started, to fire `seconds` later."""

    seconds: float


@dataclass(frozen=True)
class Stopped:
    """The interval timer's countdown stopped, with `left` of it still to run."""

    left: float


class SteppedTime:
    """The process's real time, on a clock the test steps, each system call taking `CALL` of it: SIGALRM's handler, and
    the interval timer, whose countdown never fires. What the run did with the countdown is kept in `history`, in order.

    [LAW:no-silent-failure] it holds the run to what SIGALRM's default does, which is end the process: a countdown started
    under it, or left running as it is put back, is refused."""

    def __init__(self, clock: VirtualClock) -> None:
        self.clock = clock
        self.handler: timeouts.Handler | signal.Handlers = signal.SIG_DFL
        self.fires: float | None = None
        self.history: list[Started | Stopped] = []

    def now(self) -> float:
        return self.clock.now()

    def handle(self, handler: timeouts.Handler | signal.Handlers) -> None:
        if self.fires is not None and isinstance(handler, signal.Handlers):
            raise RuntimeError(f"SIGALRM's handler set to {handler!r} with a countdown running")
        self.handler = handler
        self.clock.advance(CALL)

    def start(self, seconds: float) -> None:
        if isinstance(self.handler, signal.Handlers):
            raise RuntimeError(f"a countdown started with SIGALRM's handler {self.handler!r}")
        self.clock.advance(CALL)
        self.fires = self.clock.now() + seconds
        self.history.append(Started(seconds))

    def stop(self) -> None:
        # What the countdown had left, as setitimer reports it: none with none running.
        match self.fires:
            case float(fires):
                self.history.append(Stopped(fires - self.clock.now()))
            case None:
                self.history.append(Stopped(0.0))
        self.fires = None
        self.clock.advance(CALL)


class RecordedWatchdog:
    """The run's watchdog, which ends nothing: what the run told it is kept in `history`, in order, None for each bound
    stopped."""

    def __init__(self) -> None:
        self.history: list[Watching | None] = []

    def watch(self, watching: Watching | None) -> None:
        self.history.append(watching)


def told(real: SteppedTime, test: str) -> list[Watching | None]:
    """What the watchdog is told as `real`'s countdown starts and stops for `test`: each countdown, and each stop."""
    return [Watching(test, event.seconds) if isinstance(event, Started) else None for event in real.history]


@dataclass(frozen=True)
class Stepping:
    """A plugin that sets its run's real time to `real`, and its watchdog to `watchdog`, as the run is configured: a run
    in this process starts no watchdog of its own."""

    real: SteppedTime
    watchdog: RecordedWatchdog

    def pytest_configure(self, config: pytest.Config) -> None:
        config.stash[timeouts.REAL_TIME] = self.real
        config.stash[timeouts.WATCHDOG] = self.watchdog


@pytest.mark.parametrize(
    ("before", "resumed", "spent"),
    [
        # With time left, the rest of it, as the test's own.
        (BEFORE, Started(OWN - BEFORE), False),
        # With none, its timer come due as the fixture begins and its firing yet to arrive, the suite's afresh: the
        # test's own is spent.
        (OWN, Started(SUITE), True),
    ],
)
def test_a_bound_paused_for_a_shared_fixture_resumes_with_exactly_what_its_timer_had_left(
    pytester: pytest.Pytester, before: float, resumed: Started, spent: bool
) -> None:
    # A run of its own, so the timers it arms are its own and not this test's: armed by the plugin's own signal method,
    # on a time this test steps.
    clock = VirtualClock()
    real, watchdog = SteppedTime(clock), RecordedWatchdog()
    pytester.plugins.append(Stepping(real, watchdog))
    module = pytester.makepyfile("def test_bounded(): pass")
    config = pytester.parseconfigure(
        module, "-p", "timeouts", f"--timeout={SUITE}", "--timeout-method=signal", "-p", "no:asyncio"
    )
    (item,) = pytester.genitems([pytester.getnode(config, module)])
    # The test's own bound, armed as pytest-timeout arms it; its own work; then a shared fixture set up in it.
    config.hook.pytest_timeout_set_timer(item=item, settings=Settings(OWN, "signal", False, False))
    clock.advance(before)
    with timeouts.shared(config, "setup", "shared"):
        clock.advance(SHARED)
    assert [real.history, timeouts.own_spent(item)] == [
        [Started(OWN), Stopped(OWN - before), Started(SUITE), Stopped(SUITE - SHARED), resumed],
        spent,
    ]
    # The watchdog watches what the timer counts down, and so none of the shared fixture's pause.
    assert watchdog.history == told(real, item.nodeid)


def test_a_firing_stands_the_watchdog_down_as_its_handler_begins_before_the_suites_bound_arms_it_again(
    pytester: pytest.Pytester,
) -> None:
    real, watchdog = SteppedTime(VirtualClock()), RecordedWatchdog()
    pytester.plugins.append(Stepping(real, watchdog))
    module = pytester.makepyfile("def test_bounded(): pass")
    config = pytester.parseconfigure(
        module, "-p", "timeouts", f"--timeout={SUITE}", "--timeout-method=signal", "-p", "no:asyncio"
    )
    (item,) = pytester.genitems([pytester.getnode(config, module)])
    config.hook.pytest_timeout_set_timer(item=item, settings=Settings(OWN, "signal", False, False))
    # In a phase, as a firing always is, the timer firing: its handler, called as SIGALRM calls it.
    item.stash[timeouts.FIRED] = None
    match real.handler:
        case signal.Handlers() as unset:
            pytest.fail(f"the bound was armed with SIGALRM's handler {unset!r}")
        case handler:
            with pytest.raises(Failed, match=r"Timeout \(>10.0s\)"):
                handler(signal.SIGALRM, None)
    assert watchdog.history == [Watching(item.nodeid, OWN), None, Watching(item.nodeid, SUITE)]


@pytest.mark.parametrize(
    ("body", "outcome"),
    [("pass", {"passed": 1}), ("assert False", {"failed": 1})],
    ids=["passes", "fails, with a post-mortem"],
)
def test_the_watchdog_watches_what_the_tests_timer_counts_down_and_nothing_once_its_protocol_ends(
    pytester: pytest.Pytester, body: str, outcome: dict[str, int]
) -> None:
    real, watchdog = SteppedTime(VirtualClock()), RecordedWatchdog()
    _ = pytester.makepyfile(test_told=f"def test_it(): {body}\n")
    ran = pytester.runpytest(
        "-p",
        "timeouts",
        f"--timeout={SUITE}",
        "--timeout-method=signal",
        "-p",
        "no:asyncio",
        plugins=[Stepping(real, watchdog)],
    )
    ran.assert_outcomes(**outcome)
    # Never the gaps between its phases, which its bound is paused across, nor a failed phase's post-mortem.
    assert watchdog.history == told(real, "test_told.py::test_it")
    assert watchdog.history[-1] is None


@pytest.mark.parametrize("seconds", [float("nan"), float("inf")])
def test_a_bound_of_no_number_of_seconds_is_refused_as_it_is_read(seconds: float) -> None:
    with pytest.raises(pytest.UsageError, match="which this plugin cannot read"):
        _ = Timer.read(Settings(seconds, "signal", False, False))
