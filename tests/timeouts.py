"""pytest-timeout's bound, scoped to the work it bounds: a fixture wider than one function is set up inside whichever test
first asks for it and torn down inside the last, yet it is the work of every test that shares it, so its setup and its
teardown run under the suite's bound and the test's own bound resumes with what it had left; and the test's bound runs
only inside its phases, never while pytest reports one, and through what is left of them after one fails; and a bound
that fires says where everything was, ends the test's work wherever it landed (`end`), and is spent: the rest of its test
runs under the suite's bound (`spend`), and the phase it fired in ends in it (`phase`); a bound whose handler cannot
begin, the main thread running no Python, ends the run, naming the test, the run's watchdog's grace later
(tests/runwatchdog.py, `Watchdog`); and a run with a deadline, as each of CI's outside jobs has, caps every bound by it:
the test running at the deadline is stopped there, said to be unfinished rather than failed, and no later test starts
(`Deadline`). A plugin of its own, so a run in another process can load it by name with `-p timeouts`; conftest registers
it for the suite."""

import asyncio
import faulthandler
import gc
import math
import os
import signal
import sys
import threading
import time
import traceback
from collections.abc import AsyncGenerator, Callable, Generator, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, replace
from math import isfinite
from types import AsyncGeneratorType, CoroutineType, FrameType, GeneratorType
from typing import Literal, Protocol, cast

import pytest
import runwatchdog
from _pytest.capture import CaptureManager
from _pytest.outcomes import Failed
from _pytest.runner import get_reraise_exceptions
from fixturephases import Phase, bracketed
from landing import InMainTask, Landing, NoLoop, NoMainTask, OffMainTask, landing
from pytest_timeout import Settings, get_env_settings, timeout_sigalrm  # (untyped in pytest-timeout)
from reportlogs import UNFINISHED, When

from hands import footprint
from hands.threads import SerialThread, Serving, Sighting, serial_threads, sighted


@dataclass(frozen=True)
class Timer:
    """[LAW:parse-dont-validate] the settings pytest-timeout arms a timer with, read once by their fields' order (timeout,
    method, func_only, disable_debugger_detection), typed: what this plugin arms a timer with, for however many seconds it
    asks, NaN and infinity not among them."""

    seconds: float
    method: Literal["signal", "thread"]
    func_only: bool
    debugger: bool

    @staticmethod
    def read(settings: Settings) -> "Timer":
        fields: tuple[object, ...] = tuple(settings)
        match fields:
            case (float(seconds), "signal" | "thread" as method, bool(func_only), bool(debugger)) if isfinite(seconds):
                return Timer(seconds, method, func_only, debugger)
            case _:
                raise pytest.UsageError(f"pytest-timeout armed a timer with {fields!r}, which this plugin cannot read")

    @staticmethod
    def suite(settings: Settings) -> "Timer | None":
        """The suite's own timer, from the settings pytest-timeout resolves for it: none where pytest-timeout arms none, a
        timeout unset or not above 0, as `--timeout=0` gives it none."""
        fields: tuple[object, ...] = tuple(settings)
        match fields:
            case (None, *_):
                return None
            case (float(seconds), *_) if seconds <= 0:
                return None
            case _:
                return Timer.read(settings)

    @property
    def settings(self) -> Settings:
        """The settings pytest-timeout arms this timer with."""
        return Settings(self.seconds, self.method, self.func_only, self.debugger)


# SIGALRM's handler, a function of the signal and the frame it landed in.
type Handler = Callable[[int, FrameType | None], None]


class RealTime(Protocol):
    """[LAW:effects-at-boundaries] the real time a bound is armed and reckoned on: the monotonic clock its deadline is read
    off, and the process's real-time interval timer (ITIMER_REAL), which fires SIGALRM's handler."""

    def now(self) -> float: ...

    def wall(self) -> float:
        """The wall clock, in seconds since the epoch: what the run's deadline is on (`Deadline`)."""
        ...

    def handle(self, handler: Handler | signal.Handlers) -> None:
        """SIGALRM handled by `handler`, or one of the signal module's own, from now on."""
        ...

    def start(self, seconds: float) -> None:
        """The interval timer's countdown started, to fire once `seconds` from now."""
        ...

    def stop(self) -> None: ...


class MachineTime:
    """The machine's real time: `time` and `signal`, looked up as each is called, so a run that patches one reaches its
    patch."""

    def now(self) -> float:
        return time.monotonic()

    def wall(self) -> float:
        return time.time()

    def handle(self, handler: Handler | signal.Handlers) -> None:
        _ = signal.signal(signal.SIGALRM, handler)

    def start(self, seconds: float) -> None:
        _ = signal.setitimer(signal.ITIMER_REAL, seconds)

    def stop(self) -> None:
        _ = signal.setitimer(signal.ITIMER_REAL, 0)


# [LAW:one-source-of-truth] the run's real time, settled as this plugin configures the run (`pytest_configure`): every
# bound's deadline is read off it, and the signal method's timer counts down on it. The machine's, unless a plugin of
# the run's own set another in a configure that ran before this plugin's, as tests/test_timeouts.py sets one it steps;
# pytest-timeout's own timers, under the thread method or off the main thread, count down on the machine's whatever it is.
REAL_TIME = pytest.StashKey[RealTime]()


class Watchdog(Protocol):
    """[LAW:effects-at-boundaries] what ends the run when a test's bound comes due and its handler cannot begin, the main
    thread running no Python: the run's watchdog process (tests/runwatchdog.py), and a fake of it in
    tests/test_timeouts.py."""

    def watch(self, watching: runwatchdog.Watching | None) -> None:
        """`watching` armed, in place of whatever was before it, or none (None): once an armed bound and the watchdog's
        grace pass with nothing said since, the run ends, naming its test."""
        ...


# [LAW:one-source-of-truth] the run's watchdog, settled as this plugin configures the run, as REAL_TIME is: the process's
# (`watching`), unless a plugin of the run's own set another in a configure that ran before this plugin's, as
# tests/test_timeouts.py sets a fake.
WATCHDOG = pytest.StashKey[Watchdog]()

# [LAW:no-shared-mutable-globals] the process's watchdog while a run in it has one: one per process, as what it ends and
# the signal it ends it with are the process's. Written only by `watching`, as the first run configured in the process
# starts it and as that run ends it.
PROCESS_WATCHDOG: list[runwatchdog.Process] = []


def watching(config: pytest.Config, grace: float) -> runwatchdog.Process:
    """The process's watchdog, with `grace`, started as the first run in the process is configured: before the unit
    layer's hold refuses a process start, which it does from the session's start, and past the capture, so what the
    watchdog says, and every thread's stack faulthandler writes as it ends the run (`runwatchdog.ENDING`), reach the
    terminal. It ends as that run does. A run configured inside that one, in-process, is watched by the same one: a
    second would answer for the same process, and take the signal's registration with it as it ended."""
    match PROCESS_WATCHDOG:
        case [running]:
            return running
        case _:
            pass
    capture = cast(CaptureManager, config.pluginmanager.get_plugin("capturemanager"))
    with capture.global_and_fixture_disabled():
        terminal = os.dup(sys.stderr.fileno())
        faulthandler.register(runwatchdog.ENDING, file=terminal, all_threads=True, chain=True)
        process = runwatchdog.Process.started(grace)
    PROCESS_WATCHDOG.append(process)

    def ended() -> None:
        PROCESS_WATCHDOG.clear()
        try:
            process.close()
        finally:
            _ = faulthandler.unregister(runwatchdog.ENDING)
            os.close(terminal)

    config.add_cleanup(ended)
    return process


@dataclass(frozen=True)
class Deadline:
    """When the run's tests end, on the wall clock, as the job that runs them is held to its limit: `at`, in seconds since
    the epoch, when the test running then is stopped, no test after it starting, and `release`, what a test it stops is
    given to tear down. A test that begins after it is stopped as its bound fires, or ends by the release. A run that has
    none, as any but one of CI's outside jobs, has one that never comes (`NEVER`)."""

    at: float
    release: float

    def by(self, spent: bool) -> float:
        """When a bound armed now ends at the latest: the test's own, and shared work, by `at`; once the test's own is
        spent, what the test still runs, its teardown and the drain of the work it left, by `at` and the release."""
        return self.at + self.release if spent else self.at


NEVER = Deadline(math.inf, 0.0)
# [LAW:one-source-of-truth] the run's deadline, settled as the run is configured: none, unless a plugin of the run's own
# sets one, as the plugin of one of CI's outside jobs does (tests/outsideplan.py) and tests/test_timeouts.py does with one of
# its own. On the wall clock, so it is read on nothing this plugin configures, in whichever order the two are configured.
DEADLINE = pytest.StashKey[Deadline]()
# The soonest a countdown fires: one armed past the deadline fires as the work it bounds begins, since a countdown of
# nothing is none at all.
SOONEST = 0.001


class Unfinished(Failed):
    """The firing of a bound past the run's deadline: the test it stops is not finished on this runner by the job's
    deadline, which says nothing of whether it would pass."""


@dataclass(frozen=True)
class Armed:
    """The bound armed for `item`, its own `timer`, which comes due at `due` on the run's real time: the test's own, or the
    suite's, once the test's own is `spent`. Its own, whatever the run's deadline caps the countdown that times it to
    (`arm`)."""

    item: pytest.Item
    timer: Timer
    due: float
    spent: bool


# What the firing of a bound's countdown ends its test in: the bound's own timeout, as pytest-timeout fails a test, or,
# where the run's deadline comes before the bound's own end, the deadline's stop (`stopping`).
type End = Literal["timeout", "deadline"]


@dataclass(frozen=True)
class Arming:
    """A bound as it is armed: its own `timer`, for what it has left, whether the test's own is `spent`, and what the
    firing of the countdown that times it, capped by the run's deadline, `ends` the test in: its timeout, or the
    deadline's stop."""

    timer: Timer
    spent: bool
    ends: End


# [LAW:no-shared-mutable-globals] the bound `arm` is arming, for the length of its call of the hook pytest-timeout arms
# every timer through, whose settings carry the countdown alone: set and reset by `arm` alone, around that call, and read
# by the hook's two impls here before the countdown starts, so the record of the bound and the end its firing names are
# settled before it can fire. None as pytest-timeout arms a test's own bound itself.
ARMING: ContextVar[Arming | None] = ContextVar("timeouts.arming", default=None)


def arming(settings: Settings) -> Arming:
    """The bound the hook is arming with `settings`: the one `arm` asked for, or, armed by pytest-timeout itself as the
    test's protocol starts, the test's own, uncapped, whose firing is its timeout."""
    match ARMING.get():
        case Arming() as asked:
            return asked
        case None:
            own = Timer.read(settings)
            return Arming(own, spent=False, ends="timeout")


# The suite's own timer, resolved once as the run is configured: `--timeout`, PYTEST_TIMEOUT and the ini file, never a
# test's marker, and never the environment as a test has left it. None where the suite has no bound.
SUITE = pytest.StashKey[Timer | None]()


@dataclass(frozen=True)
class Paused:
    """`item`'s bound stopped between two of its phases with `left` of its own still to run: the test's own, or the suite's,
    once the test's own is `spent`. The run's deadline caps it afresh as it resumes."""

    item: pytest.Item
    timer: Timer
    left: float
    spent: bool


# [LAW:no-shared-mutable-globals] [LAW:one-source-of-truth] the test's bound right now: armed, paused between its phases,
# or none. Written only as the run is configured, by the two hooks that arm and cancel a timer, which every arming and
# cancelling goes through, by `arm`, which leaves none where it has no timer to arm, by `pause`, and by a failed phase's
# post-mortem, which keeps the bound it found.
BOUND = pytest.StashKey[Armed | Paused | None]()


@pytest.hookimpl(trylast=True)
def pytest_configure(config: pytest.Config) -> None:
    config.stash[SUITE] = Timer.suite(get_env_settings(config))
    _ = config.stash.setdefault(REAL_TIME, MachineTime())
    _ = config.stash.setdefault(DEADLINE, NEVER)
    # Not setdefault: the machine's watchdog is a process, started only where no other was set.
    if WATCHDOG not in config.stash:
        config.stash[WATCHDOG] = watching(config, runwatchdog.GRACE)
    config.stash[BOUND] = None
    _ = config.pluginmanager.register(SignalMethod(), "timeouts.signal")


@pytest.hookimpl(wrapper=True)
def pytest_timeout_set_timer(item: pytest.Item, settings: Settings) -> Generator[None, object, object]:
    """[LAW:single-enforcer] pytest-timeout arms every timer, the ones this plugin asks for among them; this records the
    bound it armed (`arming`), once its countdown has started: its own end, read then, never comes before the countdown's,
    so a bound with nothing left by it has expired, whatever the run's deadline capped its countdown to."""
    asked = arming(settings)
    armed = yield
    due = item.config.stash[REAL_TIME].now() + asked.timer.seconds
    item.config.stash[BOUND] = Armed(item, asked.timer, due, asked.spent)
    return armed


class SignalMethod:
    """[LAW:single-enforcer] pytest-timeout's signal method, armed this plugin's way through the hooks pytest-timeout gives
    a plugin to arm its timers with: its timer, and its failure (`timeout_sigalrm`) raised from a handler installed before
    the timer starts, so every firing is said, ends the test's work and is spent (`saying_where`), the one at once
    included. Off the main thread, as under the thread method, pytest-timeout arms its own.

    [LAW:no-shared-mutable-globals] SIGALRM and the timer that sends it are the whole process's: whether this method's
    timer is armed is this one object's, set as it arms one and cleared as it stops it.

    [LAW:one-source-of-truth] the run's watchdog watches what this timer counts down, told where it starts and where it
    stops, and so none of what the test's bound does not bound: the gaps between its phases, a failed phase's
    post-mortem, a shared fixture under no bound."""

    def __init__(self) -> None:
        self.armed = False

    @pytest.hookimpl
    def pytest_timeout_set_timer(self, item: pytest.Item, settings: Settings) -> Literal[True] | None:
        timer = Timer.read(settings)
        match timer.method:
            case "signal" if threading.current_thread() is threading.main_thread():
                real = item.config.stash[REAL_TIME]
                real.handle(saying_where(item, timer, arming(settings).ends))
                # Told before the countdown starts, so the firing never lands while the watchdog is being told.
                item.config.stash[WATCHDOG].watch(runwatchdog.Watching(item.nodeid, timer.seconds))
                real.start(timer.seconds)
                self.armed = True
                return True
            case "signal" | "thread":
                return None

    @pytest.hookimpl
    def pytest_timeout_cancel_timer(self, item: pytest.Item) -> Literal[True] | None:
        """The timer this method armed stopped, and its handler gone, as pytest-timeout stops its own; any other timer
        pytest-timeout stops itself."""
        match self.armed:
            case True:
                real = item.config.stash[REAL_TIME]
                real.stop()
                real.handle(signal.SIG_DFL)
                item.config.stash[WATCHDOG].watch(None)
                self.armed = False
                return True
            case False:
                return None


def saying_where(item: pytest.Item, timer: Timer, ends: End) -> Handler:
    """The handler of `item`'s `timer`, whose firing `ends` the test in its timeout or the deadline's stop: pytest-timeout's
    failure, saying where everything was if it ends the test, ending the test's work wherever it landed (`end`), and
    spending the test's bound (`spend`): under a debugger it returns, and nothing timed out. The firing is raised where it
    landed only where its ending has it so (`Ending.raised`); elsewhere the handler returns, and the phase ends in the
    firing all the same (`phase`)."""

    def saying(_signum: int, frame: FrameType | None) -> None:
        __tracebackhide__ = True
        # The handler has begun, which is all the watchdog's grace waits for: what the test runs on with is bounded as
        # `spend` arms its timer again.
        item.config.stash[WATCHDOG].watch(None)
        try:
            timeout_sigalrm(item, timer.settings)
        except Failed as timed_out:
            firing = stopping(item, timed_out, ends)
        else:
            return
        try:
            ending = end(item, firing, frame)
            try:
                say_where(item, frame, ending)
            # [LAW:no-silent-failure] a report that fails is chained onto the firing, never in its place, and the ending
            # stands.
            except Exception as failed:
                firing.__cause__ = failed
        finally:
            spend(item)
        # Raised outside the `except`, so nothing chains onto it but the report's own failure.
        if ending.raised:
            raise firing

    return saying


def stopping(item: pytest.Item, timed_out: Failed, ends: End) -> Failed:
    """What `item`'s bound firing ends its work in: the bound's own timeout, or, where its countdown was armed to the run's
    deadline (`arm`), the deadline's stop, which says so on the test's reports and lets no later test start.
    [LAW:no-ambient-temporal-coupling] which it is, `ends`, was settled as the countdown was armed and bound into its
    handler, never read off a clock, or off the bound's record, as it fires."""
    match ends:
        case "deadline":
            item.user_properties.append((UNFINISHED, True))
            item.session.shouldstop = "the job's deadline passed: no test after the one it stopped starts"
            return Unfinished("not finished on this runner by the job's deadline")
        case "timeout":
            return timed_out


@dataclass(frozen=True)
class Ending:
    """How a firing ends the work its bound bounds: where it `landed`, and whether that is off a main task an earlier
    firing in the same phase set out to end, which `outlived` it."""

    landed: Landing
    outlived: bool

    @property
    def raised(self) -> bool:
        """Whether the firing is raised where it landed. Off the main task, only once the main task outlived an earlier
        firing's end of it, as asyncio.Runner raises a second Ctrl-C once its first cancelled the main task: a step that
        never yields to its loop never lets a cancel run, and ends only in what is raised into it. In the main task, or
        with no loop, at once: raised in the main task's own step it unwinds that task whole, where a cancel would wait
        for the step to yield, and with no loop there is no task to cancel."""
        match self.landed:
            case OffMainTask() | NoMainTask():
                return self.outlived
            case NoLoop() | InMainTask():
                return True

    @property
    def said(self) -> str:
        """What the firing did with the loop running on the main thread, for its report."""
        raised = "it is raised where it landed too" if self.raised else "nothing is raised where it landed"
        match self.landed:
            case NoLoop():
                return "No loop runs on the main thread: the firing is raised where it landed."
            case InMainTask(main=main):
                return f"It landed in {main!r}, its loop's main task, which ends in it."
            case NoMainTask(stepping=stepping):
                return f"It landed with its loop stepping {stepping!r} in a run whose main task cannot be read, not run by run_until_complete: the loop stops, and {raised}."
            case OffMainTask(main=main, stepping=stepping):
                return f"It landed with its loop stepping {stepping!r} (None: a callback or the loop's own code), not its main task {main!r}: the main task is cancelled, and {raised}."


@dataclass(frozen=True)
class Fired:
    """A firing of a test's bound, and how it ended the test's work."""

    firing: Failed
    ending: Ending


# [LAW:no-shared-mutable-globals] the latest firing of the test's bound in the phase now running, and how it ended the
# test's work, None before one, and unset with no phase running: set to None by `phase` as the phase begins and taken as
# it ends, so a firing's traceback, and the test's frames with it, ends with its phase rather than the session; written
# only by the firing itself (`end`), which reads it for the firing before it, and read by the drain the phase waits on
# (`firing`).
FIRED = pytest.StashKey[Fired | None]()


def end(item: pytest.Item, firing: Failed, frame: FrameType | None) -> Ending:
    """[LAW:single-enforcer] `firing`, landed at `frame`, ends the test's work: off the run's main task, the main task is
    cancelled and unwinds whole, as asyncio.Runner ends its main task at a Ctrl-C, or a run whose main task cannot be
    read is stopped, the loop woken for either, as a loop in its select with nothing due would sleep through it; anywhere
    else it is raised where it landed (`Ending.raised`). Recorded before either, so the phase ends in it (`phase`)."""
    # (asyncio exports it: the loop running on this thread, the main one, or None where none runs, which get_running_loop
    # raises for)
    landed = landing(asyncio._get_running_loop(), frame)
    ending = Ending(landed, outlived(item.stash[FIRED], landed))
    item.stash[FIRED] = Fired(firing, ending)
    match landed:
        case OffMainTask(loop=loop, main=main):
            _ = loop.call_soon_threadsafe(main.cancel, str(firing))
        case NoMainTask(loop=loop):
            _ = loop.call_soon_threadsafe(loop.stop)
        case NoLoop() | InMainTask():
            pass
    return ending


def outlived(before: "Fired | None", landed: Landing) -> bool:
    """Whether `landed` is off a main task, or on a run with none to read, that the firing `before` it in the phase also
    landed off or on, and so set out to end, and which outlived it."""
    ended = None if before is None else before.ending.landed
    match landed:
        case OffMainTask(main=main):
            return isinstance(ended, OffMainTask) and ended.main is main
        case NoMainTask(loop=loop):
            return isinstance(ended, NoMainTask) and ended.loop is loop
        case NoLoop() | InMainTask():
            return False


def firing(item: pytest.Item) -> Failed | None:
    """The latest firing of `item`'s bound in the phase now running, None before one."""
    match item.stash[FIRED]:
        case Fired(firing=fired):
            return fired
        case None:
            return None


def superseding(
    fired: Fired | None, raised: BaseException | None, ending_the_run: tuple[type[BaseException], ...]
) -> Failed | None:
    """The firing a phase ends in instead of its outcome, `raised` (None where it passed): the latest firing of its bound
    (`fired`), where the phase came to any other outcome after it, as a firing that ended the work off its main task, or
    one the test caught, leaves the phase to end some other way; none where its bound did not fire, where the phase raised
    that firing, or where it raised what ends the run (`ending_the_run`, as pytest's runner has it), which no firing
    stands in for."""
    match fired:
        case Fired(firing=firing) if raised is not firing and not isinstance(raised, ending_the_run):
            return firing
        case _:
            return None


def say_where(item: pytest.Item, frame: FrameType | None, ending: Ending) -> None:
    """Where everything was as `item`'s bound fired, and how the firing ends the test's work (`ending`), said before the
    handler returns: on the failure, and past the capture, flushed, because CI keeps only its log and a job cancelled at
    its limit never prints the session's failures."""
    where = f"{item.nodeid} timed out:\n{''.join(traceback.format_stack(frame))}\n{ending.said}\n{stalled()}"
    # A section, so the failure says it and the summary's one line stays one. Named for the firing, which is no one phase:
    # the timer does not know which it landed in.
    item.add_report_section("fired", "timeout", where)
    terminal = item.config.get_terminal_writer()
    capture = cast(CaptureManager, item.config.pluginmanager.get_plugin("capturemanager"))
    with capture.global_and_fixture_disabled():
        terminal.line(f"\n{where}")
        terminal.flush()


@pytest.hookimpl(wrapper=True)
def pytest_timeout_cancel_timer(item: pytest.Item) -> Generator[None, object, object]:
    """pytest-timeout ending the test's bound ends it paused or armed, as the test's protocol ends."""
    item.config.stash[BOUND] = None
    return (yield)


@pytest.hookimpl(wrapper=True)
def pytest_exception_interact(node: pytest.Item | pytest.Collector) -> Generator[None, object, object]:
    """A phase failed. pytest-timeout ends the test's bound here for a post-mortem, but the bound is paused between phases,
    so no timer runs through the post-mortem anyway: the paused bound is kept, and the phases left resume with what it had
    left, the way they would have had the phase passed (promptctl-testing-px1f.c31)."""
    paused = node.config.stash[BOUND]
    try:
        return (yield)
    finally:
        node.config.stash[BOUND] = paused


def arm(item: pytest.Item, timer: Timer | None, spent: bool) -> None:
    """[LAW:single-enforcer] `timer` armed for `item`, as pytest-timeout arms every timer, or none where there is no
    timer: the one way this plugin arms a bound, whatever it arms one for, the suite's once the test's own is `spent`."""
    match timer:
        case None:
            item.config.stash[BOUND] = None
        case Timer() as own:
            config = item.config
            # [LAW:single-enforcer] the run's deadline caps every bound, here where every one is armed: its countdown ends
            # at its own end or the deadline's, whichever comes first (`Deadline.by`), read once, on the wall clock the
            # deadline is on. Which it is goes with the countdown into the handler of its firing, and the bound keeps
            # its own end apart from the cap (`ARMING`).
            left = config.stash[DEADLINE].by(spent) - config.stash[REAL_TIME].wall()
            countdown = replace(own, seconds=max(min(own.seconds, left), SOONEST))
            asked = Arming(own, spent, ends="deadline" if left < own.seconds else "timeout")
            token = ARMING.set(asked)
            try:
                config.hook.pytest_timeout_set_timer(item=item, settings=countdown.settings)
            finally:
                ARMING.reset(token)


def spend(item: pytest.Item) -> None:
    """[LAW:single-enforcer] `item`'s own bound spent, by its firing or by a phase that ran to its end: whatever the test
    still runs, the rest of the phase, its teardown and the drain of the work it left, runs under the suite's bound,
    armed afresh at each firing, so each wait after one ends in a bound; `--timeout=0` gives the suite none, and so it
    none.

    [LAW:no-ambient-temporal-coupling] pytest-timeout's timer fires once, and what the test runs after it, a `finally`
    that waits or a teardown that drains the serial threads, would otherwise wait unbounded on the very work that ran
    over; a test that catches the firing runs on under the suite's bound too, and fails on the firing all the same
    (`phase`)."""
    arm(item, item.config.stash[SUITE], spent=True)


def own_spent(item: pytest.Item) -> bool:
    """Whether `item`'s own bound is spent, so the bound it runs under now is the suite's (`spend`)."""
    match item.config.stash[BOUND]:
        case Armed() | Paused() as bound:
            return bound.spent
        # No bound, between tests or with none configured, is no test's own.
        case _:
            return False


@contextmanager
def shared(config: pytest.Config, phase: Phase, fixture: str) -> Generator[None]:
    """Work every test sharing `fixture` owns, under the suite's bound: the armed timer stopped meanwhile and re-armed
    with the time it had left, nested work restoring innermost first. What it did lands on the test's report, and so in
    junitxml."""
    # The timer armed on entry: a test's, or an outer shared setup's.
    armed = config.stash[BOUND]
    # With no timer armed, as under `timeout_func_only` or between a test's phases, nothing bounds the work to rescope.
    if not isinstance(armed, Armed):
        yield
        return
    real = config.stash[REAL_TIME]
    started = real.now()
    paused = pause(config, armed)
    suite = config.stash[SUITE]
    # A suite with no bound gives its shared fixtures none.
    arm(armed.item, suite, armed.spent)
    try:
        yield
    finally:
        config.hook.pytest_timeout_cancel_timer(item=armed.item)
        # The bound the work ran under, how long it took, and what the test had left: a timeout
        # reported after it names that remainder, not the test's configured bound. Recorded before the re-arm, which a
        # bound with next to nothing left fires at once.
        armed.item.user_properties.append(
            (
                RESCOPED,
                asdict(
                    Rescoping(
                        fixture=fixture,
                        phase=phase,
                        bound=None if suite is None else suite.seconds,
                        seconds=round(real.now() - started, PLACES),
                        left=round(paused.left, PLACES),
                    )
                ),
            )
        )
        resume(paused)


def pause(config: pytest.Config, armed: Armed) -> Paused:
    """[LAW:single-enforcer] `armed`'s timer cancelled, keeping what the bound had left of its own for `resume`: the bound,
    paused."""
    left = armed.due - config.stash[REAL_TIME].now()
    config.hook.pytest_timeout_cancel_timer(item=armed.item)
    paused = config.stash[BOUND] = Paused(armed.item, armed.timer, left, armed.spent)
    return paused


def resume(paused: Paused) -> None:
    """[LAW:single-enforcer] `paused`'s bound re-armed with what it had left, capped afresh by the run's deadline (`arm`).
    One paused as it came due, with nothing left, fires as the work it bounds resumes, as `arm` fires one the deadline has
    left nothing: the one firing path says whether it timed out or the deadline stopped it."""
    arm(paused.item, replace(paused.timer, seconds=max(paused.left, SOONEST)), paused.spent)


# The name a rescoping is recorded under on a test's report.
RESCOPED = "timeouts.shared"
# The decimal places a rescoping's times are recorded to, and the resolution that gives them: the millisecond.
PLACES = 3
RESOLUTION = 10.0**-PLACES


@dataclass(frozen=True)
class Rescoping:
    """A shared fixture's setup or teardown as this plugin records it on the test's report: the bound it ran under, None
    where the suite has none, how long it took, and what the test had left, each to `PLACES`."""

    fixture: str
    phase: Phase
    bound: float | None
    seconds: float
    left: float


def rescoping(recorded: Mapping[str, object]) -> Rescoping:
    """[LAW:parse-dont-validate] a rescoping, from the dict this plugin recorded on a test's report."""
    match recorded:
        case {
            "fixture": str(fixture),
            "phase": "setup" | "teardown" as phase,
            "bound": float() | None as bound,
            "seconds": float(seconds),
            "left": float(left),
        }:
            return Rescoping(fixture=fixture, phase=phase, bound=bound, seconds=seconds, left=left)
        case _:
            raise AssertionError(f"a rescoping recorded as {recorded!r}")


@pytest.hookimpl(wrapper=True)
def pytest_fixture_setup(
    fixturedef: pytest.FixtureDef[object], request: pytest.FixtureRequest
) -> Generator[None, object, object]:
    """A fixture wider than its test is set up and torn down as shared work, whatever order the test's fixtures are set up
    in (pytest-asyncio's runner, a session-scoped fixture, comes after the function-scoped ones) and whichever test it is
    torn down in: the last to use it."""
    # A function-scoped fixture is its test's own work.
    if fixturedef.scope == "function":
        return (yield)
    return (yield from bracketed(request, lambda when: shared(request.config, when, fixturedef.argname)))


@pytest.hookimpl(wrapper=True, trylast=True)
def pytest_runtest_protocol(item: pytest.Item) -> Generator[None, object, object]:
    """pytest-timeout arms the test's bound as its protocol starts, before pytest logs the test's start: inside
    pytest-timeout's wrapper, it waits paused for the setup phase."""
    armed = item.config.stash[BOUND]
    if isinstance(armed, Armed):
        _ = pause(item.config, armed)
    WATCH.test_began(looked())
    return (yield)


def phase(item: pytest.Item, when: When) -> Generator[None, None, None]:
    """[LAW:single-enforcer] the test's bound runs only inside its phases. pytest-timeout arms one timer for the whole
    runtest protocol, so pytest's reporting of each phase runs under it, and a timer that fires there ends the run in
    INTERNALERROR. So the bound pauses as each phase ends, still inside pytest's call of it, where a timer that fires is
    that phase's error, and resumes with what it had left as the next phase starts: the reporting between counts against
    no bound.

    [LAW:single-enforcer] a phase whose bound fired ends in that firing (`superseding`), with its outcome otherwise beside
    it on its report. The firing is raised outside the `except`: it came first, and no chain onto the outcome after it
    says so."""
    __tracebackhide__ = True
    config = item.config
    # Set before the bound resumes, which can fire at once.
    item.stash[FIRED] = None
    raised: BaseException | None = None
    try:
        match config.stash[BOUND]:
            case Paused() as paused:
                resume(paused)
            case Armed() | None:
                pass
        WATCH.phase_began(when, looked())
        yield
    except BaseException as ended:
        raised = ended
    finally:
        match config.stash[BOUND]:
            case Armed() as armed:
                _ = pause(config, armed)
            # None under `timeout_func_only`, whose own call hook has already ended the bound, or with no timer at all.
            case Paused() | None:
                pass
    latest = item.stash[FIRED]
    del item.stash[FIRED]
    match superseding(latest, raised, get_reraise_exceptions(config)), raised:
        case Failed() as fired, _:
            # [LAW:no-silent-failure] the outcome its firing stands in for: the cancellation of the main task the firing
            # ended, or what the test came to once it caught the firing. A rendering that fails is chained onto the
            # firing, never in its place.
            try:
                item.add_report_section("superseded", "timeout", outcome(item, when, raised))
            except Exception as failed:
                fired.__cause__ = failed
            raise fired
        case None, BaseException() as stands:
            raise stands
        case None, None:
            pass


def outcome(item: pytest.Item, when: When, raised: BaseException | None) -> str:
    """The outcome of `item`'s phase after its bound fired, the failure rendered as pytest renders the item's own."""
    match raised:
        case BaseException():
            failure = item.repr_failure(pytest.ExceptionInfo.from_exception(raised))
            return f"{item.nodeid}'s {when} came to this after its bound fired:\n{failure}"
        case None:
            return f"{item.nodeid}'s {when} passed after its bound fired"


def pytest_report_teststatus(report: pytest.TestReport | pytest.CollectReport) -> tuple[str, str, str] | None:
    """A test the run's deadline stopped is said to be unfinished, never failed: what ran out is its runner's time, not
    its test."""
    match report:
        case pytest.TestReport(failed=True, user_properties=properties) if (UNFINISHED, True) in properties:
            return "unfinished", "U", "UNFINISHED"
        case _:
            return None


def pytest_terminal_summary(terminalreporter: pytest.TerminalReporter) -> None:
    """[LAW:nothing-unseen] where each test the deadline stopped was as it stopped, as a failure's report says where it
    failed: pytest's own summary of failures holds only the reports it counts as failed."""
    stopped = cast(list[pytest.TestReport], terminalreporter.stats.get("unfinished", []))
    if stopped:
        terminalreporter.section("not finished on this runner by the job's deadline")
    for report in stopped:
        terminalreporter.write_sep("_", report.head_line or report.nodeid)
        terminalreporter.line(str(report.longrepr))
        for title, content in report.sections:
            terminalreporter.write_sep("-", title)
            terminalreporter.line(content)


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_setup(item: pytest.Item) -> Generator[None, None, None]:
    return (yield from phase(item, "setup"))


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_call(item: pytest.Item) -> Generator[None, None, None]:
    return (yield from phase(item, "call"))


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_teardown(item: pytest.Item) -> Generator[None, None, None]:
    return (yield from phase(item, "teardown"))


@dataclass(frozen=True)
class Looked:
    """Every serial thread as read at one moment, which lies between two readings of the machine's monotonic clock."""

    before: float
    serving: Mapping[SerialThread, Serving]
    after: float


def looked() -> Looked:
    before = time.monotonic()
    serving = {line: line.serving() for line in serial_threads()}
    return Looked(before, serving, time.monotonic())


@dataclass(frozen=True)
class Began:
    """A test, or one of its phases, beginning: which (`began`), at `clock` on the monotonic clock."""

    began: str
    clock: float


class Watch:
    """The serial threads as the test now running began, and as each of its phases began: each piece seen running, at its
    first sighting in the test, and the phase now running, as it began. What lets a report say how long a piece has run,
    which a serial thread, reading no clock, cannot (hands.threads.Serving).

    [LAW:no-shared-mutable-globals] the process's, as the serial threads it watches are, and read where no run's config is
    at hand (conftest's stall notes): written only as a test's protocol and each of its phases begin, through the two
    methods that keep its sightings and its phase together."""

    def __init__(self) -> None:
        self._seen: Mapping[SerialThread, Sighting[Began]] = {}
        self._phase = Began("any test", 0.0)

    def test_began(self, now: Looked) -> None:
        self._seen = {}
        self._began("this test", now)

    def phase_began(self, when: When, now: Looked) -> None:
        self._began(f"its {when}", now)

    def _began(self, began: str, now: Looked) -> None:
        # A piece not running as the threads were read began after `before`; one running had begun by `after`.
        self._phase = Began(began, now.before)
        self._seen = {
            line: sighted(self._seen.get(line), serving, Began(began, now.after))
            for line, serving in now.serving.items()
        }

    def aged(self, line: SerialThread, now: Looked) -> str:
        """What `line` is doing as `now` read it, and how long its piece has run, as far as its sightings can say: a piece
        running at a sighting has run at least since; one not running at any began since the phase did."""
        serving, sighting = now.serving[line], self._seen.get(line)
        match serving:
            case Serving(running=False, waiting=waiting):
                return f"serial thread {line.name}: running nothing, {waiting} waiting"
            case Serving(begun=begun, waiting=waiting) if sighting is not None and serving.still(sighting.serving):
                return f"serial thread {line.name}: piece {begun} running since before {sighting.at.began} began, at least {now.before - sighting.at.clock:.1f} s, {waiting} waiting"
            case Serving(begun=begun, waiting=waiting):
                return f"serial thread {line.name}: piece {begun} running since {self._phase.began} began, at most {now.after - self._phase.clock:.1f} s, {waiting} waiting"


WATCH = Watch()


def stalled() -> str:
    """Where everything was as a wait stalled or a bound fired: the process's footprint, what each serial thread is doing
    and for how long, each other thread's stack, by the thread's name, and each pending task's whole await chain, from its
    coroutine down to the one waiting. The loop's own thread is the stalled wait itself, which its task's chain shows.
    Task.print_stack stops at the task's own coroutine on 3.12, above the wait (asyncio.format_call_graph walks the chain
    from 3.14)."""
    now = looked()
    # [LAW:no-silent-failure] what the process holds, as the run samples it: a refused read says so in its place.
    process = ", ".join(
        f"{name} {value}" for name, value in footprint.size(footprint.measured(footprint.footprint)).items()
    )
    lines = [WATCH.aged(line, now) for line in now.serving]
    names = {thread.ident: thread.name for thread in threading.enumerate()}
    threads = [
        f"thread {names.get(ident, ident)}:\n{''.join(traceback.format_stack(frame))}"
        for ident, frame in sys._current_frames().items()  # (sys documents it, the one view of every thread's frame)
        if ident != threading.get_ident()
    ]
    # Every loop's tasks: all_tasks() answers for this thread's running loop alone, and asyncio lists no
    # loops. A stopped loop's are among them, as a sync wait can be on one, and the loop's repr says which it is. By type(), as
    # isinstance() asks each object its __class__, which a dead weakref.proxy raises on.
    pending = [held for held in gc.get_objects() if issubclass(type(held), asyncio.Task) and not held.done()]
    tasks = [f"{task!r} on {task.get_loop()!r}:\n{''.join(awaits(task.get_coro()))}" for task in pending]
    return "\n".join([f"process: {process}", *lines, *threads, *(tasks or ["no task is pending"])])


async def _held() -> AsyncGenerator[None]:
    yield


# The steps `async for`, a one-argument anext() and an asynccontextmanager await on an async generator, typed by a generator never
# started: 3.12 names neither type, and neither has an attribute leading to its generator.
_never_started = _held()
ASend, AThrow = type(_never_started.asend(None)), type(_never_started.athrow(GeneratorExit))
del _never_started


def at(frame: FrameType) -> list[str]:
    return traceback.StackSummary.extract([(frame, frame.f_lineno)]).format()


def awaits(awaited: object) -> Iterator[str]:
    """The frame of `awaited` and of each coroutine, generator or async generator it awaits through, outermost first, then
    what the chain ends at: a future's iterator, or an awaitable that hides the rest of the chain. Only a suspended frame is
    asked what it awaits: on a running one 3.12's cr_await, gi_yieldfrom and ag_await read the frame's stack as though it were
    suspended, and can segfault, and what a running frame calls is on its thread's stack."""
    while True:
        match awaited:
            case CoroutineType(cr_frame=FrameType() as frame):
                yield from at(frame)
                awaited = awaited.cr_await if awaited.cr_suspended else None
            case GeneratorType(gi_frame=FrameType() as frame):
                yield from at(frame)
                awaited = cast(object, awaited.gi_yieldfrom) if awaited.gi_suspended else None
            case AsyncGeneratorType(ag_frame=FrameType() as frame):
                yield from at(frame)
                awaited = awaited.ag_await if awaited.ag_suspended else None
            # Only the garbage collector's view reaches the step's generator on 3.12, beside any async generator it sends: its
            # own is the one running the step, and on another thread's loop the step can end as it is read, which ends the chain.
            case ASend() | AThrow() if running := [
                cast(object, held)
                for held in gc.get_referents(awaited)
                if isinstance(held, AsyncGeneratorType) and held.ag_running
            ]:
                awaited = running[0]
            case None:
                return
            case _:
                yield f"  awaiting {awaited!r}\n"
                return
