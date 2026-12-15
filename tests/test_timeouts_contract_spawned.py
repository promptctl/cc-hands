"""tests/timeouts.py and tests/drain.py, in runs of their own: a fixture shared by many tests is set up under the suite's
bound and counts against none of them, each test's own work stays bounded by its own, and the work a test gives the
serial threads ends inside that test, so a test that times out while its MLX work runs fails alone, saying what ran and
since when; and a firing ends its own test's work alone, failing it by its timeout, wherever on a loop it lands. In
another process, as pytest-timeout's timer and its signal are the whole process's, and its thread method ends the process
it fires in.

[LAW:no-ambient-temporal-coupling] no verdict here needs a bound to fire on its own: every firing a verdict needs is fired
by hand at the step its test names, which bound runs is read off the timer armed (the interval timer `SignalMethod` arms,
or pytest-timeout's timer thread), and work that must end is released by the event it waits for. Every bound pytest's own
work runs under is 10 s or more, and a run has a minute."""

import ast
import re
from collections.abc import Sequence
from pathlib import Path
from typing import TypeGuard, cast
from xml.etree import ElementTree

import drain
import pytest
import timeouts
from conftest import beside_the_suite

# The suite's bound, and a test's own where it must be told from the suite's, each far past anything a test here or
# pytest around it does: no verdict waits on either to fire.
SUITE = 30.0
OWN = 10.0
# Work a test or a shared fixture does on the clock, so what a bound has left shows whose time it was charged.
WORK = 0.05
# How long a test runs before its bound is fired, so a sighting taken before it began is at least that old: long enough to
# show in a report's tenths of a second.
BEFORE_ITS_FIRING = 0.2

# The bound armed as a shared fixture sets up and tears down has more left than the test's own could have: the suite's.
SHARED = f"""
import signal
import time
import pytest

@pytest.fixture(scope="module")
def shared():
    time.sleep({WORK})
    assert signal.getitimer(signal.ITIMER_REAL)[0] > {OWN}
    yield
    time.sleep({WORK})
    assert signal.getitimer(signal.ITIMER_REAL)[0] > {OWN}

@pytest.mark.timeout({OWN})
def test_between_a_shared_setup_and_teardown(shared):
    time.sleep({WORK})
"""

ASYNC_SHARED = f"""
import signal
import pytest
import pytest_asyncio

@pytest_asyncio.fixture(scope="module", loop_scope="module")
async def shared():
    assert signal.getitimer(signal.ITIMER_REAL)[0] > {OWN}

@pytest.mark.timeout({OWN})
@pytest.mark.asyncio(loop_scope="module")
async def test_after_a_shared_async_setup(shared):
    pass
"""

# A session-scoped fixture first set up after a function-scoped one, as pytest-asyncio's runner is: it runs under the
# suite's bound too, and the test's time spent before it stays spent, so a firing right after it names what was left.
LATE = f"""
import signal
import time
import pytest

@pytest.fixture(scope="session")
def late():
    assert signal.getitimer(signal.ITIMER_REAL)[0] > {OWN}

@pytest.fixture
def first(request):
    time.sleep({WORK})
    request.getfixturevalue("late")
    assert signal.getitimer(signal.ITIMER_REAL)[0] <= {OWN - WORK}
    signal.raise_signal(signal.SIGALRM)

@pytest.mark.timeout({OWN})
def test_whose_own_time_before_a_late_shared_setup_stays_spent(first):
    pass
"""

# A shared setup that never returns, its bound fired by hand where it would hang: the error names the bound that fired,
# the suite's, not the test's own.
HANGS = f"""
import signal
import pytest

@pytest.fixture(scope="module")
def shared_never_returns():
    signal.raise_signal(signal.SIGALRM)

@pytest.mark.timeout({OWN})
def test_after_a_shared_setup_that_hangs(shared_never_returns):
    pass
"""

# pytest-timeout's thread method's armed bounds, read off the timer threads that run them, each named for the test it
# bounds.
TIMERS = """
import threading

def armed():
    return [
        thread.interval
        for thread in threading.enumerate()
        if isinstance(thread, threading.Timer) and thread.name.startswith("pytest_timeout ")
    ]
"""

# Under the thread method: the one timer armed as a shared fixture sets up and tears down is the suite's, and the test's
# own resumes right after the shared setup with what it had left as it paused, the time it spent before charged to it.
THREADED = f"""
import time
import pytest
import timeouts
from timers import armed

@pytest.fixture(scope="module")
def shared():
    time.sleep({WORK})
    assert armed() == [{SUITE}]
    yield
    assert armed() == [{SUITE}]

@pytest.fixture
def first(request):
    time.sleep({WORK})
    request.getfixturevalue("shared")
    (resumed,) = armed()
    (left,) = [
        rescoped.left
        for rescoped in (
            timeouts.rescoping(value) for name, value in request.node.user_properties if name == timeouts.RESCOPED
        )
        if rescoped.fixture == "shared"
    ]
    assert (abs(resumed - left) < timeouts.RESOLUTION, resumed <= {OWN - WORK}) == (True, True)

@pytest.mark.timeout({OWN})
def test_between_a_shared_setup_and_teardown(first):
    (left,) = armed()
    assert left < {OWN}
"""

# A shared setup that raises after the test's own setup ran, a test that fails, and one that passes: each phase reported.
REPORTED = """
import pytest

@pytest.fixture(scope="session")
def shared_raises():
    raise RuntimeError("the shared setup failed")

@pytest.fixture
def first(request):
    request.getfixturevalue("shared_raises")

def test_after_a_shared_setup_that_raises(first):
    pass

def test_that_fails():
    assert False

def test_that_passes():
    pass
"""

# Skipped as its setup runs, after a fixture whose teardown never returns, its bound fired by hand there, and with a
# shared one torn down after it. The bound armed in the teardown is the test's own, with what its setup left it.
SKIPS = f"""
import signal
import time
import pytest

@pytest.fixture(scope="module")
def shared():
    yield

@pytest.fixture
def never_torn_down(shared):
    yield
    assert 0 < signal.getitimer(signal.ITIMER_REAL)[0] <= {OWN - WORK}
    signal.raise_signal(signal.SIGALRM)

@pytest.fixture
def skips(never_torn_down):
    time.sleep({WORK})
    pytest.skip("skipped as its setup runs")

@pytest.mark.timeout({OWN})
def test_that_skips(skips):
    pass
"""

# The bound is driven by its signal, with the main thread in the loop's select where a stuck async test sits, so what is
# reported depends on no clock.
AWAITS = """
import asyncio
import threading

import pytest
from breakoff import fired_in_select

async def deepest():
    with fired_in_select() as fire:
        threading.Thread(target=fire, daemon=True).start()
        await asyncio.Event().wait()

async def outermost():
    await deepest()

@pytest.mark.asyncio
async def test_that_awaits():
    await outermost()
"""

# Tests stopped by their bound inside conftest's pipeline, one as it runs and one as it starts, the bound fired in the
# loop's select as AWAITS's is, and a test after them that reads whether they left anything on the loop they share: a
# loop closed with each test would end what its test left as it closed.
IN_A_PIPELINE = """
import asyncio
import threading

import pytest
from breakoff import fired_in_select
from conftest import running
from pipecat.frames.frames import StartFrame
from pipecat.processors.frame_processor import FrameProcessor

class FiredAsItStarts(FrameProcessor):
    def __init__(self, fire):
        super().__init__()
        self._fire = fire

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if isinstance(frame, StartFrame):
            await asyncio.to_thread(self._fire)
        await self.push_frame(frame, direction)

@pytest.mark.asyncio(loop_scope="module")
async def test_stopped_inside_a_running_pipeline():
    async with running([]):
        with fired_in_select() as fire:
            threading.Thread(target=fire, daemon=True).start()
            await asyncio.Event().wait()

@pytest.mark.asyncio(loop_scope="module")
async def test_stopped_as_its_pipeline_starts():
    with fired_in_select() as fire:
        async with running([FiredAsItStarts(fire)]):
            pass

@pytest.mark.asyncio(loop_scope="module")
async def test_that_begins_after_them():
    assert asyncio.all_tasks() == {asyncio.current_task()}
"""

# One frame of each stack: a report short of the stdout file's buffer, which only a flush gets out of a run ended early.
BLOCKS = """
import signal
import sys

def test_that_blocks(monkeypatch):
    monkeypatch.setattr(sys, "tracebacklimit", 1, raising=False)
    signal.raise_signal(signal.SIGALRM)
"""

# A task on another thread's loop, with the main thread in a sync wait.
ELSEWHERE = """
import asyncio
import signal
import threading

async def parked_off_the_main_thread(parked):
    parked.set()
    await asyncio.Event().wait()

def test_that_waits_on_a_thread():
    parked = threading.Event()
    threading.Thread(target=lambda: asyncio.run(parked_off_the_main_thread(parked)), daemon=True).start()
    parked.wait()
    signal.raise_signal(signal.SIGALRM)
"""

# A sync wait on a task whose loop is stopped between its runs, as a module-scoped loop is between async tests.
STOPPED = """
import asyncio
import signal

async def left_on_a_stopped_loop():
    await asyncio.Event().wait()

def test_that_waits_on_a_stopped_loop():
    loop = asyncio.new_event_loop()
    task = loop.create_task(left_on_a_stopped_loop())
    loop.run_until_complete(asyncio.sleep(0))
    signal.raise_signal(signal.SIGALRM)
"""

# The bound fires inside a step, with the test's coroutine running in `await anext(...)`, whose `SEND` has run 126 times: on
# 3.12 that count leaves its inline cache reading as a suspended frame's, where cr_await segfaults.
RUNNING = """
import signal

import pytest

async def steps():
    for _ in range(125):
        yield
    signal.raise_signal(signal.SIGALRM)
    yield

@pytest.mark.asyncio
async def test_with_a_coroutine_running_as_it_fires():
    stepping = steps()
    while True:
        await anext(stepping)
"""

# Firings driven by each test's own signal: where the loop would catch them (a callback, another task's step, a task
# group's child, a task a shared fixture runs, a step that never yields, and one after a firing the test caught), and in
# the test's own coroutine inside a cleanup that awaits. Each test's own work keeps working until its timeout ends it, and
# cleans up as it ends. Each test's bound is past the run's limit and the suite has none to re-arm (`bound=0`), so only
# the signal fires it, and a firing that ends nothing leaves its test running until the run's limit ends the run: the
# step that never yields fires again itself, as the suite's bound would fire into it. The async tests share the module's
# loop, which the last of them runs on after every firing.
CAUGHT = """
import asyncio
import signal

import pytest
import pytest_asyncio

pytestmark = pytest.mark.timeout(300)

WORKED = []
CLEANED = []
WENT_ON = []

def fire():
    signal.raise_signal(signal.SIGALRM)

async def fires_in_its_step():
    fire()

async def never_yields():
    while True:
        fire()

async def fires_and_goes_on():
    fire()
    WENT_ON.append("after its firing")

async def working(name):
    try:
        while True:
            WORKED.append(name)
            await asyncio.sleep(0)
    finally:
        CLEANED.append(name)

class Cleaning:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        await asyncio.sleep(0)
        CLEANED.append("own coroutine")

@pytest_asyncio.fixture(scope="module", loop_scope="module")
async def service():
    asked = asyncio.Queue()

    async def serve():
        while True:
            if await asked.get():
                fire()

    served = asyncio.create_task(serve())
    yield asked, served
    served.cancel()

@pytest.mark.asyncio(loop_scope="module")
async def test_whose_bound_fires_in_a_loop_callback():
    asyncio.get_running_loop().call_soon(fire)
    await working("callback")

@pytest.mark.asyncio(loop_scope="module")
async def test_whose_bound_fires_in_another_tasks_step():
    side = asyncio.create_task(fires_in_its_step())
    await working("side task")

@pytest.mark.asyncio(loop_scope="module")
async def test_whose_bound_fires_in_a_task_group_child():
    async with asyncio.TaskGroup() as group:
        group.create_task(fires_in_its_step())
        await working("task group")

@pytest.mark.asyncio(loop_scope="module")
async def test_whose_bound_fires_in_a_shared_fixtures_task(service):
    asked, _ = service
    await asked.put(True)
    await working("shared fixture")

@pytest.mark.asyncio(loop_scope="module")
async def test_whose_bound_fires_again_in_a_step_that_never_yields():
    side = asyncio.create_task(never_yields())
    await working("never yields")

@pytest.mark.asyncio(loop_scope="module")
async def test_whose_bound_fires_in_its_own_coroutine_inside_a_cleanup_that_awaits():
    async with Cleaning():
        fire()

def test_that_catches_its_firing_and_passes():
    try:
        fire()
    except BaseException:
        pass

@pytest.mark.asyncio(loop_scope="module")
async def test_that_catches_its_firing_and_then_fires_in_another_tasks_step():
    try:
        fire()
    except BaseException:
        pass
    side = asyncio.create_task(fires_and_goes_on())
    await working("caught, then side task")

@pytest.mark.asyncio(loop_scope="module")
async def test_after_them_on_their_loop(service):
    _, served = service
    worked = len(WORKED)
    for _ in range(3):
        await asyncio.sleep(0)
    assert (len(WORKED) - worked, sorted(CLEANED), served.done(), WENT_ON) == (
        0,
        sorted(
            [
                "callback",
                "side task",
                "task group",
                "shared fixture",
                "never yields",
                "own coroutine",
                "caught, then side task",
            ]
        ),
        False,
        ["after its firing"],
    )
"""

# The bound fires as it resumes, the instant its timer starts, the way a bound paused with next to nothing left fires, and
# on another thread, as the kernel may send the timer's signal to any thread that does not block it: the signal's own
# write to the wakeup fd says it has arrived, so the main thread runs its handler before the timer's start returns.
WINDOW = """
import os
import signal
import threading

import pytest

@pytest.fixture
def fires_as_its_bound_resumes(monkeypatch):
    parked = threading.Thread(target=threading.Event().wait, daemon=True)
    parked.start()
    starts = signal.setitimer

    def starting(which, seconds, *interval):
        left = starts(which, seconds, *interval)
        if seconds:
            monkeypatch.setattr(signal, "setitimer", starts)
            arrived, writes = os.pipe()
            os.set_blocking(writes, False)
            signal.set_wakeup_fd(writes)
            signal.pthread_kill(parked.ident, signal.SIGALRM)
            os.read(arrived, 1)
        return left

    monkeypatch.setattr(signal, "setitimer", starting)

def test_whose_bound_fires_as_it_resumes(fires_as_its_bound_resumes):
    pass
"""

# A bound that fires in a teardown, holding there what only its frame reaches: what the firing's traceback holds is the
# test's to free as the test ends, not the session's.
RELEASED = """
import gc
import signal
import weakref

import pytest

class Held:
    pass

HELD = []

@pytest.fixture
def fires_in_its_teardown():
    yield
    held = Held()
    HELD.append(weakref.ref(held))
    signal.raise_signal(signal.SIGALRM)

def test_whose_bound_fires_in_its_teardown(fires_in_its_teardown):
    pass

def test_after_it():
    gc.collect()
    assert [ref() for ref in HELD] == [None]
"""

DEBUGGED = """
import signal

def test_under_a_debugger(request):
    request.config.hook.pytest_enter_pdb(config=request.config, pdb=None)
    signal.raise_signal(signal.SIGALRM)
"""

# A test that fails, and teardowns after it that never return, each bound fired by hand where it would hang: one of a
# fixture it shares, one of its own, and one after a test whose bound fired and failed nothing, as a quarantined test's
# does.
HANGS_AFTER = f"""
import signal
import pytest

@pytest.fixture(scope="module")
def shared_hangs_after():
    yield
    signal.raise_signal(signal.SIGALRM)

@pytest.mark.timeout({OWN})
def test_that_fails_before_a_shared_teardown_that_hangs(shared_hangs_after):
    raise AssertionError("failed")
"""

HANGS_AFTER_ITS_OWN = """
import signal
import pytest

@pytest.fixture
def own_hangs_after():
    yield
    signal.raise_signal(signal.SIGALRM)

def test_that_fails_before_its_own_teardown_hangs(own_hangs_after):
    raise AssertionError("failed")

@pytest.mark.xfail(strict=False)
def test_whose_bound_fires_before_its_own_teardown_hangs(own_hangs_after):
    signal.raise_signal(signal.SIGALRM)
"""

# A serial thread whose piece runs on past the test that gave it, and one given its piece inside the test whose bound
# fires.
SERIAL = f"""
import signal
import threading
import time

from hands.threads import SerialThread

LEFT, HELD = SerialThread("left running"), threading.Event()

def holding(begun):
    def held():
        begun.set()
        HELD.wait()
    return held

def test_that_leaves_a_piece_running():
    begun = threading.Event()
    LEFT.give(holding(begun))
    # Running before the test ends, as a piece a test leaves running is: the next test begins with it running.
    begun.wait()

def test_whose_bound_fires_while_pieces_run():
    begun = threading.Event()
    SerialThread("its own").give(holding(begun))
    # Running before the bound fires, whatever the machine's speed.
    begun.wait()
    time.sleep({BEFORE_ITS_FIRING})
    signal.raise_signal(signal.SIGALRM)
"""

# A run ended before pytest reports anything of the failure, as a job cancelled at its limit is. Ending it at the report's
# logging would be too late: pytest flushes each test's outcome there, and with it whatever the timeout left unflushed.
ENDED_BEFORE_ITS_REPORT = """
import os

def pytest_runtest_makereport(call):
    if call.excinfo:
        os._exit(99)
"""

# A report that cannot be made.
UNREPORTABLE = """
import timeouts

def stalled():
    raise {raised}

timeouts.stalled = stalled
"""

# No timer is armed while pytest logs a test's start or reports a phase: an assertion that fails there ends the run in
# INTERNALERROR, as a timer that fired there would.
REPORTED_UNARMED = """
import signal
import pytest

def pytest_runtest_logstart(nodeid, location):
    assert signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0)

@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item, call):
    report = yield
    assert signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0)
    return report
"""

# MLX work that fires the test's bound once the test waits on it, as the bound's signal lands in a test waiting on MLX
# work, then runs on until `wait` returns.
PAST = """
import signal

from breakoff import in_a_wait, signalled_inside
from hands.voice import mlxthread

def called_past_its_bound(wait):
    with signalled_inside(in_a_wait, signal.SIGALRM) as fire_in_its_wait:

        def outliving(_on):
            fire_in_its_wait()
            wait()

        mlxthread.call(outliving)
"""

# MLX work that runs past its test's bound, released as the drain waits it out.
LEFT_RUNNING = """
import threading

import pytest
from hands.threads import serial_threads
from past import called_past_its_bound

RELEASED = threading.Event()

@pytest.mark.as_the_drain_waits.with_args(RELEASED.set)
def test_whose_mlx_work_outlives_its_bound():
    called_past_its_bound(RELEASED.wait)

def test_that_begins_after_it():
    assert [line.name for line in serial_threads() if not line.idle()] == []
"""

# Work on a serial thread that a test leaves as it passes, its bound fired by hand as the drain waits the work out: the
# firing, as it says where everything was, lets the work go, so the wait under the suite's bound ends.
PASSES_LEAVING_WORK = """
import threading

import pytest
import timeouts
from drainwait import fire
from hands.threads import SerialThread, serial_threads

LINE, RELEASED = SerialThread("left past its bound"), threading.Event()
said = timeouts.stalled

def released():
    RELEASED.set()
    return said()

timeouts.stalled = released

@pytest.mark.as_the_drain_waits.with_args(fire)
def test_that_passes_leaving_work_past_its_bound():
    LINE.give(RELEASED.wait)

def test_that_begins_after_it():
    assert [line.name for line in serial_threads() if not line.idle()] == []
"""

# MLX work held past its test's bound until the next test, which begins inside it where nothing waits it out, lets it go.
LEFT_HELD = """
import threading

from hands.threads import serial_threads
from past import called_past_its_bound

RELEASED = threading.Event()

def test_whose_mlx_work_outlives_its_bound():
    called_past_its_bound(RELEASED.wait)

def test_that_begins_after_it():
    busy = [line.name for line in serial_threads() if not line.idle()]
    RELEASED.set()
    assert busy == []
"""

# MLX work that never ends: the suite's bound, armed once the test's own fired, fired by hand as the drain waits on it.
NEVER_ENDS = """
import threading

import pytest
from drainwait import fire
from past import called_past_its_bound

@pytest.mark.as_the_drain_waits.with_args(fire)
def test_whose_mlx_work_never_ends():
    called_past_its_bound(threading.Event().wait)

def test_never_begun():
    pass
"""


# A run whose deadline is a minute off, as one of CI's outside jobs has one (tests/outsideplan.py), and a test bound for
# longer than that, its bound fired by hand: armed to the deadline, the nearer end, its firing is the deadline's, which stops
# it unfinished; the test after it never starts; and what the two share is torn down in its teardown, under its bound, as
# pytest tears down a test the run stops after, never as the session ends, past every bound.
DEADLINED = """
import time

import timeouts

def pytest_configure(config):
    config.stash[timeouts.DEADLINE] = timeouts.Deadline(time.time() + 60, 30.0)
"""
PAST_DEADLINED = 120.0

PAST_ITS_DEADLINE = """
import os
import pathlib
import signal

import pytest

@pytest.fixture(scope="module")
def shared_by_both():
    yield
    pathlib.Path("torn_down_in").write_text(os.environ.get("PYTEST_CURRENT_TEST", "no test"))

def test_running_at_its_job_s_deadline(shared_by_both):
    signal.raise_signal(signal.SIGALRM)

def test_after_it(shared_by_both):
    pass
"""


@pytest.fixture
def suite(pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch) -> pytest.Pytester:
    """A run's directory holding each suite above as a module of its own, beside the plugins loaded by name from this
    directory, with the test modules they import."""
    _ = beside_the_suite(pytester, monkeypatch).makepyfile(
        timers=TIMERS,
        past=PAST,
        test_shared=SHARED,
        test_async_shared=ASYNC_SHARED,
        test_late=LATE,
        test_hangs=HANGS,
        test_threaded=THREADED,
        test_reported=REPORTED,
        test_skips=SKIPS,
        test_awaits=AWAITS,
        test_in_a_pipeline=IN_A_PIPELINE,
        test_blocks=BLOCKS,
        test_elsewhere=ELSEWHERE,
        test_stopped=STOPPED,
        test_running=RUNNING,
        test_caught=CAUGHT,
        test_window=WINDOW,
        test_released=RELEASED,
        test_debugged=DEBUGGED,
        test_hangs_after=HANGS_AFTER,
        test_hangs_after_its_own=HANGS_AFTER_ITS_OWN,
        test_serial=SERIAL,
        test_left_running=LEFT_RUNNING,
        test_passes_leaving_work=PASSES_LEAVING_WORK,
        test_left_held=LEFT_HELD,
        test_never_ends=NEVER_ENDS,
        test_past_its_deadline=PAST_ITS_DEADLINE,
    )
    return pytester


def run(suite: pytest.Pytester, method: str, *args: str, bound: float = SUITE) -> pytest.RunResult:
    """The suites in `args` run under the suite's `bound`, none where it is 0, as pytest-timeout reads it."""
    # A timer the plugin never restored hangs the run: the run's own bound ends it, failing this test.
    return suite.runpytest_subprocess(
        "-p", "timeouts", f"--timeout={bound}", f"--timeout-method={method}", *args, timeout=60
    )


@pytest.mark.outside
def test_under_a_signal_a_shared_setup_counts_against_no_test_and_each_test_is_bounded_by_its_own_work(
    suite: pytest.Pytester,
) -> None:
    # -vv: the summary's lines whole, not cut to the terminal's width.
    ran = run(suite, "signal", "-vv", "test_shared.py", "test_async_shared.py", "test_late.py", "test_hangs.py")
    ran.assert_outcomes(passed=2, errors=2)
    ran.stdout.fnmatch_lines_random(
        [f"ERROR test_hangs.py::test_after_a_shared_setup_that_hangs - Failed: Timeout (>{SUITE}s)*"]
    )
    # The firing right after the late shared setup names what the test had left, not its own bound or the suite's.
    (left,) = seconds_in(
        r"ERROR test_late\.py::test_whose_own_time_before_a_late_shared_setup_stays_spent"
        r" - Failed: Timeout \(>(?P<seconds>\d+\.\d+)s\)",
        ran.stdout.str(),
    )
    assert 0 < left <= OWN - WORK


@pytest.mark.outside
def test_under_a_signal_no_timer_runs_while_a_phase_is_reported(suite: pytest.Pytester) -> None:
    # pytest-timeout's one timer spans the whole protocol, reporting and all, so a timer that fires while pytest logs or
    # reports fires inside pytest's own code, and the run ends in INTERNALERROR with outcomes uncounted.
    _ = suite.makeconftest(REPORTED_UNARMED)
    ran = run(suite, "signal", "test_hangs.py", "test_reported.py")
    ran.assert_outcomes(passed=1, failed=1, errors=2)
    assert "INTERNALERROR" not in ran.stdout.str()


@pytest.mark.outside
def test_under_a_signal_a_test_skipped_in_its_setup_is_bounded_through_its_teardown(suite: pytest.Pytester) -> None:
    # The bound fires once: the shared teardown after it re-arms nothing, so the error is the one timeout, not a group.
    ran = run(suite, "signal", "-rsE", "test_skips.py")
    ran.assert_outcomes(skipped=1, errors=1)
    # The error names what the test had left, not its own bound or the suite's.
    (left,) = seconds_in(
        r"ERROR test_skips\.py::test_that_skips - Failed: Timeout \(>(?P<seconds>\d+\.\d+)s\)", ran.stdout.str()
    )
    assert 0 < left <= OWN - WORK


def outermost_first(said: str) -> bool:
    return said.index("in test_that_awaits") < said.index("in outermost") < said.index("in deepest")


@pytest.mark.outside
def test_under_a_signal_a_timeouts_failure_says_where_everything_was_and_its_summary_stays_one_line(
    suite: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    # CI: pytest's summary then carries a failure's whole message, not the terminal's width of it.
    monkeypatch.setenv("CI", "true")
    ran = run(suite, "signal", "test_awaits.py", "test_blocks.py")
    ran.assert_outcomes(failed=2)
    said = ran.stdout.str()
    failures, summary = said[said.index("FAILURES") :].split("short test summary info")
    assert outermost_first(failures)
    assert "  awaiting <" in failures
    assert ("in test_that_blocks" in failures, "no task is pending" in failures) == (True, True)
    assert "timed out" not in summary
    # Each, fired on an idle loop and with no loop running, fails by its timeout.
    ran.stdout.fnmatch_lines_random(
        [
            f"FAILED {test} - Failed: Timeout*"
            for test in ("test_awaits.py::test_that_awaits", "test_blocks.py::test_that_blocks")
        ]
    )


@pytest.mark.outside
def test_under_a_signal_a_timeout_says_where_each_task_waited_in_a_run_ended_before_its_report(
    suite: pytest.Pytester,
) -> None:
    _ = suite.makeconftest(ENDED_BEFORE_ITS_REPORT)
    said = run(suite, "signal", "test_awaits.py").stdout.str()
    assert "FAILURES" not in said
    assert outermost_first(said[said.index("\ntest_awaits.py::test_that_awaits timed out") :])


@pytest.mark.outside
def test_under_a_signal_a_timeout_in_a_sync_test_says_where_its_thread_was_and_that_no_loop_runs(
    suite: pytest.Pytester,
) -> None:
    _ = suite.makeconftest(ENDED_BEFORE_ITS_REPORT)
    said = run(suite, "signal", "test_blocks.py").stdout.str()
    assert "FAILURES" not in said
    where = said[said.index("\ntest_blocks.py::test_that_blocks timed out") :]
    assert ("in test_that_blocks" in where, "no task is pending" in where) == (True, True)


@pytest.mark.outside
def test_under_a_signal_a_timeout_says_where_a_task_on_another_threads_loop_waited(suite: pytest.Pytester) -> None:
    said = run(suite, "signal", "test_elsewhere.py").stdout.str()
    assert "in parked_off_the_main_thread" in said[said.index("parked_off_the_main_thread() running at") :]


@pytest.mark.outside
def test_under_a_signal_a_timeout_says_where_a_task_on_a_stopped_loop_waited(suite: pytest.Pytester) -> None:
    said = run(suite, "signal", "test_stopped.py").stdout.str()
    chain = said[said.index("left_on_a_stopped_loop() running at") :]
    assert chain.index("running=False") < chain.index("in left_on_a_stopped_loop")


@pytest.mark.outside
def test_under_a_signal_a_timeout_fires_with_a_coroutine_running_and_the_run_survives_its_report(
    suite: pytest.Pytester,
) -> None:
    ran = run(suite, "signal", "test_running.py")
    ran.assert_outcomes(failed=1)
    ran.stdout.fnmatch_lines(["E*Failed: Timeout (>*s) from pytest-timeout."])


@pytest.mark.outside
def test_under_a_signal_a_firing_ends_its_own_tests_work_alone_by_its_timeout_wherever_on_a_loop_it_lands(
    suite: pytest.Pytester,
) -> None:
    # -vv: the summary's lines whole, not cut to the terminal's width. Its last test asserts that every cleanup ran, that
    # no test's work runs on, and that the shared fixture's task still runs.
    ran = run(suite, "signal", "-vv", "test_caught.py", bound=0)
    ran.assert_outcomes(failed=8, passed=1)
    ran.stdout.fnmatch_lines_random(
        [
            f"FAILED test_caught.py::{test} - Failed: Timeout (>*s) from pytest-timeout."
            for test in (
                "test_whose_bound_fires_in_a_loop_callback",
                "test_whose_bound_fires_in_another_tasks_step",
                "test_whose_bound_fires_in_a_task_group_child",
                "test_whose_bound_fires_in_a_shared_fixtures_task",
                "test_whose_bound_fires_again_in_a_step_that_never_yields",
                "test_whose_bound_fires_in_its_own_coroutine_inside_a_cleanup_that_awaits",
                "test_that_catches_its_firing_and_passes",
                "test_that_catches_its_firing_and_then_fires_in_another_tasks_step",
            )
        ]
        # The outcome each firing stands in for, on its report: the cancelled main task, and the pass.
        + [
            "test_caught.py::test_whose_bound_fires_in_a_loop_callback's call came to this after its bound fired:",
            "E*CancelledError: Timeout (>*s) from pytest-timeout.",
            "test_caught.py::test_that_catches_its_firing_and_passes's call passed after its bound fired",
        ]
    )


@pytest.mark.outside
def test_under_a_signal_a_test_stopped_inside_its_pipeline_running_or_starting_fails_by_its_timeout_leaving_it_ended(
    suite: pytest.Pytester,
) -> None:
    # No error: each pipeline's own teardown, cancelling its worker and awaiting its runner, returned, not ended by a bound
    # of its own. -vv: the summary's lines whole.
    ran = run(suite, "signal", "-vv", "test_in_a_pipeline.py")
    ran.assert_outcomes(failed=2, passed=1)
    ran.stdout.fnmatch_lines_random(
        [
            f"FAILED test_in_a_pipeline.py::{test} - Failed: Timeout (>*s) from pytest-timeout."
            for test in ("test_stopped_inside_a_running_pipeline", "test_stopped_as_its_pipeline_starts")
        ]
    )


@pytest.mark.outside
def test_under_a_signal_a_bound_that_fires_as_it_resumes_says_where_everything_was(suite: pytest.Pytester) -> None:
    ran = run(suite, "signal", "test_window.py")
    ran.assert_outcomes(failed=1)
    ran.stdout.fnmatch_lines(["test_window.py::test_whose_bound_fires_as_it_resumes timed out:"])


@pytest.mark.outside
def test_under_a_signal_a_firing_in_a_teardown_holds_nothing_of_it_once_its_test_ends(suite: pytest.Pytester) -> None:
    run(suite, "signal", "test_released.py").assert_outcomes(passed=2, errors=1)


@pytest.mark.outside
def test_under_a_signal_a_timer_that_fires_under_a_debugger_says_nothing_timed_out(suite: pytest.Pytester) -> None:
    ran = run(suite, "signal", "test_debugged.py")
    ran.assert_outcomes(passed=1)
    assert "timed out" not in ran.stdout.str()


@pytest.mark.outside
def test_under_a_signal_a_report_that_fails_is_chained_onto_the_timeout(suite: pytest.Pytester) -> None:
    _ = suite.makeconftest(UNREPORTABLE.format(raised='RuntimeError("no report")'))
    ran = run(suite, "signal", "test_blocks.py")
    ran.assert_outcomes(failed=1)
    ran.stdout.fnmatch_lines(["*RuntimeError: no report", "FAILED test_blocks.py::test_that_blocks - Failed: Timeout*"])


@pytest.mark.outside
def test_under_a_signal_an_interrupt_during_a_report_ends_the_run(suite: pytest.Pytester) -> None:
    _ = suite.makeconftest(UNREPORTABLE.format(raised="KeyboardInterrupt"))
    assert run(suite, "signal", "test_blocks.py").ret == pytest.ExitCode.INTERRUPTED


@pytest.mark.outside
def test_a_shared_setup_and_teardown_are_on_the_report_of_the_test_they_ran_in(suite: pytest.Pytester) -> None:
    run(suite, "signal", "--junitxml=report.xml", "test_shared.py").assert_outcomes(passed=1)
    properties = ElementTree.parse(suite.path / "report.xml").iterfind(".//property")
    rescoped = [
        timeouts.rescoping(recorded(p.attrib["value"])) for p in properties if p.attrib["name"] == timeouts.RESCOPED
    ]
    # pytest-asyncio's session-scoped fixtures are rescoped too.
    of_shared = [r for r in rescoped if r.fixture == "shared"]
    assert [(r.phase, r.bound) for r in of_shared] == [("setup", SUITE), ("teardown", SUITE)]
    # Each took its work outside the test's bound, which at teardown had what setup left it less the call's own work, to
    # the records' resolution.
    assert all(r.seconds >= WORK for r in of_shared)
    setup, teardown = of_shared
    assert (setup.left <= OWN, teardown.left <= setup.left - WORK + timeouts.RESOLUTION) == (True, True)


def recorded(value: str) -> dict[str, object]:
    """[LAW:parse-dont-validate] the dict a plugin recorded on a test's report, as junitxml carries it, written out."""
    read: object = ast.literal_eval(value)
    # A mapping pattern reads only a mapping: `object` has none of its methods.
    record = cast(dict[object, object], read) if isinstance(read, dict) else None
    if record is None or not all(isinstance(key, str) for key in record):
        raise AssertionError(f"a record written as {value}")
    return cast(dict[str, object], record)


def seconds_in(pattern: str, said: str) -> list[float]:
    """The seconds each match of `pattern` in `said` names, its group `seconds` read as a number."""
    return [float(match.groupdict("")["seconds"]) for match in re.finditer(pattern, said)]


@pytest.mark.outside
def test_under_the_thread_method_a_shared_setup_and_teardown_count_against_no_test(suite: pytest.Pytester) -> None:
    run(suite, "thread", "test_threaded.py").assert_outcomes(passed=1)


@pytest.mark.outside
def test_under_a_signal_a_shared_teardown_that_hangs_after_a_failure_ends_in_the_suites_bound(
    suite: pytest.Pytester,
) -> None:
    ran = run(suite, "signal", "test_hangs_after.py")
    ran.assert_outcomes(failed=1, errors=1)
    ran.stdout.fnmatch_lines(["*shared_hangs_after*", f"E*Failed: Timeout (>{SUITE}s) from pytest-timeout."])


@pytest.mark.outside
def test_under_a_signal_a_tests_own_teardown_that_hangs_after_a_failure_or_a_firing_ends_in_a_bound(
    suite: pytest.Pytester,
) -> None:
    ran = run(suite, "signal", "test_hangs_after_its_own.py")
    # Each teardown ended in its firing: the failed test's as its error, and pytest counts the expected failure's as an
    # expected failure too.
    ran.assert_outcomes(failed=1, errors=1, xfailed=2)


@pytest.mark.outside
def test_under_a_signal_a_timeout_says_what_each_serial_thread_runs_and_how_long_since_a_test_or_phase_began(
    suite: pytest.Pytester,
) -> None:
    ran = run(suite, "signal", "test_serial.py")
    ran.assert_outcomes(passed=1, failed=1)
    said = ran.stdout.str()
    where = said[said.index("test_serial.py::test_whose_bound_fires_while_pieces_run timed out") :]
    said_of = [
        # How long each piece has run, as its sightings bound it, is tests/test_timeouts.py's to prove.
        r"serial thread left running: piece 1 running since before this test began, at least (?P<seconds>\d+\.\d) s, 0 waiting",
        r"serial thread its own: piece 1 running since its call began, at most \d+\.\d s, 0 waiting",
        r"process: footprint_mb \d",
    ]
    assert [bool(re.search(pattern, where)) for pattern in said_of] == [True] * len(said_of), where
    # Seen running before the test began, so at least as old as the test ran before its bound fired.
    assert seconds_in(said_of[0], where)[0] >= BEFORE_ITS_FIRING, where


def drained(report: Path) -> dict[str, list[list[str]]]:
    """Each drained test's drains as junitxml carries them, by the test's name, in the order they ran: the lines each
    waited on. A test that uses `errors` is drained by its verdict and again by its teardown, and each is recorded."""
    drains: dict[str, list[list[str]]] = {}
    for case in ElementTree.parse(report).getroot().iter("testcase"):
        for prop in case.iter("property"):
            if prop.attrib["name"] == drain.DRAINED:
                drains.setdefault(case.attrib["name"], []).append(lines(prop.attrib["value"]))
    return drains


def lines(value: str) -> list[str]:
    """[LAW:parse-dont-validate] the lines a drain waited on, by name, from the dict it recorded, written out."""
    match recorded(value):
        case {"lines": [*waited], "seconds": float(), "ended": True} if names(waited):
            return waited
        case _:
            raise AssertionError(f"a drain recorded as {value}")


def names(items: Sequence[object]) -> TypeGuard[list[str]]:
    """Whether every item is a name."""
    return all(isinstance(item, str) for item in items)


@pytest.mark.outside
def test_a_test_whose_mlx_work_outlives_its_bound_fails_alone_saying_what_ran_and_the_next_begins_with_it_ended(
    suite: pytest.Pytester,
) -> None:
    ran = run(suite, "signal", "-p", "drain", "-p", "drainwait", "--junitxml=report.xml", "test_left_running.py")
    ran.assert_outcomes(failed=1, passed=1)
    ran.stdout.fnmatch_lines(
        [
            "*test_whose_mlx_work_outlives_its_bound timed out:",
            "serial thread MLX: piece * running since its call began*",
        ]
    )
    assert drained(suite.path / "report.xml") == {
        "test_whose_mlx_work_outlives_its_bound": [["MLX"]],
        "test_that_begins_after_it": [[]],
    }


@pytest.mark.outside
def test_a_test_that_passes_leaving_work_past_its_bound_fails_alone_and_the_next_begins_with_that_work_ended(
    suite: pytest.Pytester,
) -> None:
    ran = run(suite, "signal", "-p", "drain", "-p", "drainwait", "--junitxml=report.xml", "test_passes_leaving_work.py")
    # The test passed and its teardown failed with the firing: the run went on.
    ran.assert_outcomes(passed=2, errors=1)
    ran.stdout.fnmatch_lines(["*test_that_passes_leaving_work_past_its_bound timed out:"])
    assert "could not wait out" not in ran.stdout.str()
    assert drained(suite.path / "report.xml") == {
        "test_that_passes_leaving_work_past_its_bound": [["left past its bound"]],
        "test_that_begins_after_it": [[]],
    }


@pytest.mark.outside
def test_without_the_drain_the_test_after_one_whose_mlx_work_outlived_its_bound_begins_inside_that_work(
    suite: pytest.Pytester,
) -> None:
    run(suite, "signal", "test_left_held.py").assert_outcomes(failed=2)


@pytest.mark.outside
def test_mlx_work_its_tests_teardown_cannot_wait_out_fails_the_run_and_stops_it_there_once(
    suite: pytest.Pytester,
) -> None:
    ran = run(suite, "signal", "-p", "drain", "-p", "drainwait", "test_never_ends.py")
    assert ran.ret == pytest.ExitCode.TESTS_FAILED
    ran.stdout.fnmatch_lines(
        ["*test_whose_mlx_work_never_ends left work on the serial threads that its teardown could not wait out*"]
    )
    assert "test_never_begun" not in ran.stdout.str()


@pytest.mark.outside
def test_under_a_signal_a_test_running_at_its_job_s_deadline_is_stopped_unfinished_and_none_after_it_starts(
    suite: pytest.Pytester,
) -> None:
    _ = suite.makeconftest(DEADLINED)
    ran = run(suite, "signal", "test_past_its_deadline.py", bound=PAST_DEADLINED)

    assert ran.ret == pytest.ExitCode.INTERRUPTED
    assert ran.parseoutcomes() == {"unfinished": 1}
    said = ran.stdout.str()
    assert "Interrupted: the job's deadline passed" in said
    # Where it was as it stopped, as a failure's report says where it failed.
    ran.stdout.fnmatch_lines_random(
        [
            "*not finished on this runner by the job's deadline*",
            "*Unfinished: not finished on this runner by the job's deadline",
            "*in test_running_at_its_job_s_deadline*",
        ]
    )
    assert "test_after_it" not in said
    assert (suite.path / "torn_down_in").read_text() == (
        "test_past_its_deadline.py::test_running_at_its_job_s_deadline (teardown)"
    )
