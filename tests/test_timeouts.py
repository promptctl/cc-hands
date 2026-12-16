"""tests/timeouts.py's own reckoning, in this process: what a firing's report says each serial thread has run and for how
long, from the threads as each test and phase began, the chains it walks, whether a firing is raised where it lands, what
a phase whose bound fired ends in, what a bound paused for a shared fixture resumes with, what the run's deadline caps a
bound to, and what a firing past it ends a test in. Its runs under pytest-timeout are in
tests/test_timeouts_contract_spawned.py."""

import asyncio
import signal
from collections.abc import AsyncGenerator, Mapping
from dataclasses import dataclass
from typing import Literal, cast, override

import pytest
import timeouts
from _pytest.outcomes import Failed
from _pytest.runner import get_reraise_exceptions
from landing import InMainTask, Landing, NoLoop, NoMainTask, OffMainTask
from pytest_timeout import Settings  # (untyped in pytest-timeout)
from reportlogs import UNFINISHED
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

    def wall(self) -> float:
        return self.clock.wall().timestamp()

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
    """A plugin that sets its run's real time to `real`, its watchdog to `watchdog`, and its deadline to `deadline`, as the
    run is configured: a run in this process starts no watchdog of its own."""

    real: SteppedTime
    watchdog: RecordedWatchdog
    deadline: timeouts.Deadline = timeouts.NEVER

    def pytest_configure(self, config: pytest.Config) -> None:
        config.stash[timeouts.REAL_TIME] = self.real
        config.stash[timeouts.WATCHDOG] = self.watchdog
        config.stash[timeouts.DEADLINE] = self.deadline


def configured(pytester: pytest.Pytester, stepping: Stepping) -> pytest.Item:
    """The one test of a run of its own, configured on `stepping`'s time and deadline, so the timers it arms are its own and
    not this test's: armed by the plugin's own signal method."""
    pytester.plugins.append(stepping)
    module = pytester.makepyfile("def test_bounded(): pass")
    config = pytester.parseconfigure(
        module, "-p", "timeouts", f"--timeout={SUITE}", "--timeout-method=signal", "-p", "no:asyncio"
    )
    (item,) = pytester.genitems([pytester.getnode(config, module)])
    return item


@pytest.mark.parametrize(
    ("before", "resumed", "spent"),
    [
        # With time left, the rest of it, as the test's own.
        (BEFORE, Started(OWN - BEFORE), False),
        # With none, its timer come due as the fixture begins and its firing yet to arrive, the soonest a countdown
        # fires: the test's own fires as its work resumes, through the one path that says whether it timed out or the
        # deadline stopped it, and is spent only then.
        (OWN, Started(timeouts.SOONEST), False),
    ],
)
def test_a_bound_paused_for_a_shared_fixture_resumes_with_exactly_what_its_timer_had_left(
    pytester: pytest.Pytester, before: float, resumed: Started, spent: bool
) -> None:
    clock = VirtualClock()
    real, watchdog = SteppedTime(clock), RecordedWatchdog()
    item = configured(pytester, Stepping(real, watchdog))
    config = item.config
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


# The run's deadline, after the time a test steps from, and the release a test it stops is given: binary fractions, so what
# a countdown is armed with is exact.
DEADLINE, RELEASE = 4.0, 2.0


class ComingDue(SteppedTime):
    """SteppedTime whose countdown, once it has come due, fires as it is stopped: SIGALRM, raised as the countdown came
    due and handled as its stop is called, after the plugin has let go of the bound it timed, as a signal still pending
    as the stop is called is handled."""

    def run_out(self) -> None:
        """The clock stepped on to the end of the countdown running: the work it times has taken all of it."""
        match self.fires:
            case float(fires):
                self.clock.advance_to(fires)
            case None:
                raise RuntimeError("no countdown is running to run out")

    @override
    def stop(self) -> None:
        match self.handler, self.fires:
            case signal.Handlers(), _:
                pass
            case handler, float(fires) if fires <= self.clock.now():
                handler(signal.SIGALRM, None)
            case _:
                pass
        super().stop()


# What a firing ends its test in, whether the test's reports say the deadline stopped it, and whether the run stops: the
# bound's own timeout where its countdown was armed to its own end, the deadline's stop where it was armed to the deadline.
type Ended = tuple[type[Failed], bool, bool]
TIMED_OUT: Ended = (Failed, False, False)
STOPPED: Ended = (timeouts.Unfinished, True, True)


def ran_out(item: pytest.Item, real: ComingDue) -> Ended:
    """What `item`'s test ends in once its work runs out the countdown of its bound, which comes due as the phase it
    bounds ends and fires as pytest-timeout's cancel lets the bound go, its record of it gone: in a phase, as `phase`
    begins one."""
    item.stash[timeouts.FIRED] = None
    real.run_out()
    with pytest.raises(Failed) as firing:
        item.config.hook.pytest_timeout_cancel_timer(item=item)
    return (type(firing.value), (UNFINISHED, True) in item.user_properties, bool(item.session.shouldstop))


@pytest.mark.parametrize(
    ("after", "spent", "counts", "ended"),
    [
        # The deadline first: the test's own bound counts down to it, and a spent one to its release after it, and its
        # firing is the deadline's stop.
        (DEADLINE, False, DEADLINE, STOPPED),
        (DEADLINE, True, DEADLINE + RELEASE, STOPPED),
        # Its own end first: the deadline moves nothing, and its firing is its own timeout.
        (OWN + DEADLINE, False, OWN, TIMED_OUT),
        # The deadline already past: it fires as the work it bounds begins, and is the deadline's stop.
        (-DEADLINE, False, timeouts.SOONEST, STOPPED),
    ],
)
def test_a_bound_counts_down_to_its_own_end_or_the_run_s_deadline_whichever_comes_first_and_its_firing_is_that_end(
    pytester: pytest.Pytester, after: float, spent: bool, counts: float, ended: Ended
) -> None:
    real = ComingDue(VirtualClock())
    item = configured(pytester, Stepping(real, RecordedWatchdog(), timeouts.Deadline(real.wall() + after, RELEASE)))

    timeouts.arm(item, Timer(OWN, "signal", False, False), spent)
    armed = list(real.history)

    assert [armed, ran_out(item, real)] == [[Started(counts)], ended]


@pytest.mark.parametrize(
    ("after", "armed", "ended"),
    [
        # A deadline that never comes near: the bound counts down to its own end throughout.
        (
            100.0,
            [Started(OWN), Stopped(OWN - BEFORE), Started(SUITE), Stopped(SUITE - SHARED), Started(OWN - BEFORE)],
            TIMED_OUT,
        ),
        # One that comes first only once the shared work, which the test's own bound is not charged, has taken its time:
        # the shared work and the resumed bound count down to it.
        (12.0, [Started(OWN), Stopped(OWN - BEFORE), Started(8.5), Stopped(4.5), Started(3.5)], STOPPED),
        # One that comes first from the start: every countdown is to it, the bound's own end kept apart all the same.
        (9.5, [Started(9.5), Stopped(7.0), Started(6.0), Stopped(2.0), Started(1.0)], STOPPED),
    ],
)
def test_a_bound_paused_for_a_shared_fixture_keeps_its_own_remainder_and_resumes_to_whichever_end_comes_first(
    pytester: pytest.Pytester, after: float, armed: list[Started | Stopped], ended: Ended
) -> None:
    clock = VirtualClock()
    real = ComingDue(clock)
    item = configured(pytester, Stepping(real, RecordedWatchdog(), timeouts.Deadline(real.wall() + after, RELEASE)))
    config = item.config
    # The test's own bound, armed as a phase resumes it; its own work; then a shared fixture set up in it. Each system
    # call takes CALL besides, so the shared work is armed 3.5 s after the bound, and the bound resumes 5 s after that.
    timeouts.arm(item, Timer(OWN, "signal", False, False), spent=False)
    clock.advance(BEFORE)
    with timeouts.shared(config, "setup", "shared"):
        clock.advance(SHARED)
    resumed = list(real.history)
    (left,) = [
        timeouts.rescoping(cast(Mapping[str, object], recorded)).left
        for name, recorded in item.user_properties
        if name == timeouts.RESCOPED
    ]

    assert [resumed, left, ran_out(item, real)] == [armed, OWN - BEFORE, ended]


def reported(outcome: Literal["passed", "failed"], *properties: tuple[str, object]) -> pytest.TestReport:
    return pytest.TestReport("t.py::t", ("t.py", 0, "t"), {}, outcome, None, "call", user_properties=list(properties))


def test_a_test_the_deadline_stopped_is_said_to_be_unfinished_and_any_other_as_pytest_says() -> None:
    assert [
        timeouts.pytest_report_teststatus(reported("failed", (UNFINISHED, True))),
        timeouts.pytest_report_teststatus(reported("failed")),
        # Its teardown after the stop, which passed, is said as pytest says it.
        timeouts.pytest_report_teststatus(reported("passed", (UNFINISHED, True))),
    ] == [("unfinished", "U", "UNFINISHED"), None, None]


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
