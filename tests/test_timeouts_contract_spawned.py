"""tests/timeouts.py and tests/drain.py, in runs of their own: a fixture shared by many tests is set up under the suite's
bound and counts against none of them, each test's own work stays bounded by its own, and the work a test gives the
serial threads ends inside that test, so a test that times out while its MLX work runs fails alone, saying what ran and
since when; and a firing ends its own test's work alone, failing it by its timeout, wherever on a loop it lands. In
another process, as pytest-timeout's timer and its signal are the whole process's, and its thread method ends the process
it fires in."""

import ast
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TypeGuard, cast
from xml.etree import ElementTree

import drain
import pytest
import timeouts
from conftest import beside_the_suite

# Each unit sleeps longer than half the bound, so two of them together overrun it and either alone does not.
BOUND = ["--timeout=2"]
# How long a spawned run may take before it fails the test that ran it.
RUN_LIMIT = 60
# A bound past any setup, for a run whose firing the test drives itself, and inside the run's limit: a drive that never
# fires is ended by it, and says so (breakoff's `fired_in_select`), before the limit ends the run saying nothing.
UNFIRED = [f"--timeout={RUN_LIMIT // 2}"]
# A suite with no bound: nothing is re-armed once a firing spends a test's own.
UNBOUNDED = ["--timeout=0"]

SHARED = """
import time
import pytest

@pytest.fixture(scope="module")
def shared():
    time.sleep(1.3)
    yield
    time.sleep(1.3)

def test_between_a_shared_setup_and_teardown(shared):
    time.sleep(1.3)
"""

ASYNC_SHARED = """
import asyncio
import pytest
import pytest_asyncio

@pytest_asyncio.fixture(scope="module", loop_scope="module")
async def shared():
    await asyncio.sleep(1.3)

@pytest.mark.asyncio(loop_scope="module")
async def test_after_a_shared_async_setup(shared):
    await asyncio.sleep(1.3)
"""

MARKED = """
import time
import pytest

@pytest.fixture(scope="module")
def shared():
    time.sleep(1.3)

@pytest.mark.timeout(1)
def test_with_a_shorter_bound_of_its_own(shared):
    pass
"""

# A session-scoped fixture first set up after a function-scoped one, as pytest-asyncio's runner is: the test's time spent
# before it stays spent.
LATE = """
import time
import pytest

@pytest.fixture(scope="session")
def late():
    pass

@pytest.fixture
def first(request):
    time.sleep(1.3)
    request.getfixturevalue("late")

def test_overruns_with_its_own_setup(first):
    time.sleep(1.3)
"""

# The test's own bound is shorter than the suite's, so the bound that ends the setup says which one it ran under: the
# marker is written past the test's bound and short of the suite's.
SUITE_MARKER = "past the test's own bound"
HANGS = f"""
import sys
import time
import pytest

@pytest.fixture(scope="module")
def shared_never_returns():
    time.sleep(1.5)
    print({SUITE_MARKER!r}, file=sys.stderr, flush=True)
    time.sleep(60)

@pytest.mark.timeout(1)
def test_after_a_shared_setup_that_hangs(shared_never_returns):
    pass
"""

OVERRUNS = """
import time

def test_that_never_returns():
    time.sleep(60)
"""

# Past the 0.7 s a bound never rescoped would have left after the shared setup, and short of the 2 s a re-armed one has.
MARKER = "past the unrescoped bound"
REARMED = f"""
import sys
import time
import pytest

@pytest.fixture(scope="module")
def shared():
    time.sleep(1.3)

def test_overruns_its_own_bound(shared):
    time.sleep(1.0)
    print({MARKER!r}, file=sys.stderr, flush=True)
    time.sleep(60)
"""

# Each phase's report takes longer to build than its test has left, as on a loaded machine: a shared setup that raises
# after the test's own setup spent 1.3 s of its 2, a test that fails after 1.3 s of its 2, and a test that passes though
# pytest's logging of its start alone takes longer than its whole bound.
REPORTED = """
import time
import pytest

@pytest.fixture(scope="session")
def shared_raises():
    raise RuntimeError("the shared setup failed")

@pytest.fixture
def first(request):
    time.sleep(1.3)
    request.getfixturevalue("shared_raises")

def test_after_a_shared_setup_that_raises(first):
    pass

def test_that_fails():
    time.sleep(1.3)
    assert False

@pytest.mark.timeout(0.5)
def test_that_passes():
    pass
"""

# Skipped as its setup runs, after a fixture whose teardown never returns and with a shared one torn down after it.
SKIPS = """
import time
import pytest

@pytest.fixture(scope="module")
def shared():
    yield

@pytest.fixture
def never_torn_down(shared):
    yield
    time.sleep(60)

@pytest.fixture
def skips(never_torn_down):
    pytest.skip("skipped as its setup runs")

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
# cleans up as it ends. Each test's bound is past the run's limit and the suite has none to re-arm (`UNBOUNDED`), so only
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

# A test that fails, and teardowns after it that never return: one of a fixture it shares, one of its own, and one after a
# test whose bound fired and failed nothing, as a quarantined test's does.
HANGS_AFTER = """
import time
import pytest

@pytest.fixture(scope="module")
def shared_hangs_after():
    yield
    time.sleep(60)

def test_that_fails_before_a_shared_teardown_that_hangs(shared_hangs_after):
    raise AssertionError("failed")
"""

HANGS_AFTER_ITS_OWN = """
import time
import pytest

@pytest.fixture
def own_hangs_after():
    yield
    time.sleep(60)

def test_that_fails_before_its_own_teardown_hangs(own_hangs_after):
    raise AssertionError("failed")

@pytest.mark.xfail(strict=False)
def test_whose_bound_fires_before_its_own_teardown_hangs(own_hangs_after):
    time.sleep(60)
"""

# A serial thread whose piece runs on past the test that gave it, and one given its piece inside the test the bound ends.
SERIAL = """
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
    time.sleep(60)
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

# pytest's own logging of a test's start and its reports of each phase, each slow, as on a loaded machine.
SLOW_REPORTING = """
import time
import pytest

def pytest_runtest_logstart(nodeid, location):
    time.sleep(0.8)

@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item, call):
    report = yield
    time.sleep(0.8)
    return report
"""


# MLX work that runs past its test's bound, and short of the teardown's, which the drain waits it out in.
LEFT_RUNNING = """
import time

from hands.threads import serial_threads
from hands.voice import mlxthread

def test_whose_mlx_work_outlives_its_bound():
    mlxthread.call(lambda on: time.sleep(3))

def test_that_begins_after_it():
    assert [line.name for line in serial_threads() if not line.idle()] == []
"""

# Work on a serial thread that a test leaves as it passes, held until the drain's wait for it outlives what is left of the
# test's bound: the firing that ends that wait, as it says where everything was, lets the work go, so it ends inside the
# suite's bound whatever the machine's speed.
PASSES_LEAVING_WORK = """
import threading

import timeouts
from hands.threads import SerialThread, serial_threads

LINE, RELEASED = SerialThread("left past its bound"), threading.Event()
said = timeouts.stalled

def released():
    RELEASED.set()
    return said()

timeouts.stalled = released

def test_that_passes_leaving_work_past_its_bound():
    LINE.give(RELEASED.wait)

def test_that_begins_after_it():
    assert [line.name for line in serial_threads() if not line.idle()] == []
"""

# MLX work held past its test's bound until the next test, which begins inside it where nothing waits it out, lets it go.
LEFT_HELD = """
import threading

from hands.threads import serial_threads
from hands.voice import mlxthread

RELEASED = threading.Event()

def test_whose_mlx_work_outlives_its_bound():
    mlxthread.call(lambda on: RELEASED.wait())

def test_that_begins_after_it():
    busy = [line.name for line in serial_threads() if not line.idle()]
    RELEASED.set()
    assert busy == []
"""

NEVER_ENDS = """
import threading

from hands.voice import mlxthread

def test_whose_mlx_work_never_ends():
    mlxthread.call(lambda on: threading.Event().wait())

def test_never_begun():
    pass
"""


@pytest.fixture
def suite(pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch) -> pytest.Pytester:
    """A run's directory holding each suite above as a module of its own, beside the plugins loaded by name from this
    directory, with the test modules they import."""
    _ = beside_the_suite(pytester, monkeypatch).makepyfile(
        test_shared=SHARED,
        test_async_shared=ASYNC_SHARED,
        test_marked=MARKED,
        test_late=LATE,
        test_hangs=HANGS,
        test_overruns=OVERRUNS,
        test_rearmed=REARMED,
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
    )
    return pytester


def run(suite: pytest.Pytester, method: str, *args: str) -> pytest.RunResult:
    # A timer the plugin never restored hangs the run: the run's own bound ends it, failing this test.
    return suite.runpytest_subprocess("-p", "timeouts", *BOUND, f"--timeout-method={method}", *args, timeout=RUN_LIMIT)


@pytest.mark.outside
def test_under_a_signal_a_shared_setup_counts_against_no_test_and_each_test_is_bounded_by_its_own_work(
    suite: pytest.Pytester,
) -> None:
    # -vv: the summary's lines whole, not cut to the terminal's width.
    ran = run(
        suite,
        "signal",
        "-vv",
        "test_shared.py",
        "test_async_shared.py",
        "test_marked.py",
        "test_late.py",
        "test_hangs.py",
        "test_overruns.py",
    )
    ran.assert_outcomes(passed=3, failed=2, errors=1)
    ran.stdout.fnmatch_lines_random(
        [
            "ERROR test_hangs.py::test_after_a_shared_setup_that_hangs - Failed: Timeout (>2.0s)*",
            # What the test had left once its own setup had run.
            "FAILED test_late.py::test_overruns_with_its_own_setup - Failed: Timeout (>0.*s)*",
            "FAILED test_overruns.py::test_that_never_returns - Failed: Timeout (>1.*s)*",
        ]
    )


@pytest.mark.outside
def test_under_a_signal_no_timer_runs_while_a_phase_is_reported(suite: pytest.Pytester) -> None:
    # pytest-timeout's one timer spans the whole protocol, reporting and all, so a timer that fires while pytest logs or
    # reports fires inside pytest's own code, and the run ends in INTERNALERROR with outcomes uncounted.
    _ = suite.makeconftest(SLOW_REPORTING)
    ran = run(suite, "signal", "test_hangs.py", "test_reported.py")
    ran.assert_outcomes(passed=1, failed=1, errors=2)
    assert "INTERNALERROR" not in ran.stdout.str()


@pytest.mark.outside
def test_under_a_signal_a_test_skipped_in_its_setup_is_bounded_through_its_teardown(suite: pytest.Pytester) -> None:
    # The bound fires once: the shared teardown after it re-arms nothing, so the error is the one timeout, not a group.
    ran = run(suite, "signal", "-rsE", "test_skips.py")
    ran.assert_outcomes(skipped=1, errors=1)
    ran.stdout.fnmatch_lines_random(["ERROR test_skips.py::test_that_skips - Failed: Timeout (>1.*s)*"])


def outermost_first(said: str) -> bool:
    return said.index("in test_that_awaits") < said.index("in outermost") < said.index("in deepest")


@pytest.mark.outside
def test_under_a_signal_a_timeouts_failure_says_where_everything_was_and_its_summary_stays_one_line(
    suite: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    # CI: pytest's summary then carries a failure's whole message, not the terminal's width of it.
    monkeypatch.setenv("CI", "true")
    ran = run(suite, "signal", *UNFIRED, "test_awaits.py", "test_blocks.py")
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
    said = run(suite, "signal", *UNFIRED, "test_awaits.py").stdout.str()
    assert "FAILURES" not in said
    assert outermost_first(said[said.index("\ntest_awaits.py::test_that_awaits timed out") :])


@pytest.mark.outside
def test_under_a_signal_a_timeout_in_a_sync_test_says_where_its_thread_was_and_that_no_loop_runs(
    suite: pytest.Pytester,
) -> None:
    _ = suite.makeconftest(ENDED_BEFORE_ITS_REPORT)
    said = run(suite, "signal", *UNFIRED, "test_blocks.py").stdout.str()
    assert "FAILURES" not in said
    where = said[said.index("\ntest_blocks.py::test_that_blocks timed out") :]
    assert ("in test_that_blocks" in where, "no task is pending" in where) == (True, True)


@pytest.mark.outside
def test_under_a_signal_a_timeout_says_where_a_task_on_another_threads_loop_waited(suite: pytest.Pytester) -> None:
    said = run(suite, "signal", *UNFIRED, "test_elsewhere.py").stdout.str()
    assert "in parked_off_the_main_thread" in said[said.index("parked_off_the_main_thread() running at") :]


@pytest.mark.outside
def test_under_a_signal_a_timeout_says_where_a_task_on_a_stopped_loop_waited(suite: pytest.Pytester) -> None:
    said = run(suite, "signal", *UNFIRED, "test_stopped.py").stdout.str()
    chain = said[said.index("left_on_a_stopped_loop() running at") :]
    assert chain.index("running=False") < chain.index("in left_on_a_stopped_loop")


@pytest.mark.outside
def test_under_a_signal_a_timeout_fires_with_a_coroutine_running_and_the_run_survives_its_report(
    suite: pytest.Pytester,
) -> None:
    ran = run(suite, "signal", *UNFIRED, "test_running.py")
    ran.assert_outcomes(failed=1)
    ran.stdout.fnmatch_lines(["E*Failed: Timeout (>*s) from pytest-timeout."])


@pytest.mark.outside
def test_under_a_signal_a_firing_ends_its_own_tests_work_alone_by_its_timeout_wherever_on_a_loop_it_lands(
    suite: pytest.Pytester,
) -> None:
    # -vv: the summary's lines whole, not cut to the terminal's width. Its last test asserts that every cleanup ran, that
    # no test's work runs on, and that the shared fixture's task still runs.
    ran = run(suite, "signal", *UNBOUNDED, "-vv", "test_caught.py")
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
    ran = run(suite, "signal", *UNFIRED, "-vv", "test_in_a_pipeline.py")
    ran.assert_outcomes(failed=2, passed=1)
    ran.stdout.fnmatch_lines_random(
        [
            f"FAILED test_in_a_pipeline.py::{test} - Failed: Timeout (>*s) from pytest-timeout."
            for test in ("test_stopped_inside_a_running_pipeline", "test_stopped_as_its_pipeline_starts")
        ]
    )


@pytest.mark.outside
def test_under_a_signal_a_bound_that_fires_as_it_resumes_says_where_everything_was(suite: pytest.Pytester) -> None:
    ran = run(suite, "signal", *UNFIRED, "test_window.py")
    ran.assert_outcomes(failed=1)
    ran.stdout.fnmatch_lines(["test_window.py::test_whose_bound_fires_as_it_resumes timed out:"])


@pytest.mark.outside
def test_under_a_signal_a_firing_in_a_teardown_holds_nothing_of_it_once_its_test_ends(suite: pytest.Pytester) -> None:
    run(suite, "signal", *UNFIRED, "test_released.py").assert_outcomes(passed=2, errors=1)


@pytest.mark.outside
def test_under_a_signal_a_timer_that_fires_under_a_debugger_says_nothing_timed_out(suite: pytest.Pytester) -> None:
    ran = run(suite, "signal", *UNFIRED, "test_debugged.py")
    ran.assert_outcomes(passed=1)
    assert "timed out" not in ran.stdout.str()


@pytest.mark.outside
def test_under_a_signal_a_report_that_fails_is_chained_onto_the_timeout(suite: pytest.Pytester) -> None:
    _ = suite.makeconftest(UNREPORTABLE.format(raised='RuntimeError("no report")'))
    ran = run(suite, "signal", *UNFIRED, "test_blocks.py")
    ran.assert_outcomes(failed=1)
    ran.stdout.fnmatch_lines(["*RuntimeError: no report", "FAILED test_blocks.py::test_that_blocks - Failed: Timeout*"])


@pytest.mark.outside
def test_under_a_signal_an_interrupt_during_a_report_ends_the_run(suite: pytest.Pytester) -> None:
    _ = suite.makeconftest(UNREPORTABLE.format(raised="KeyboardInterrupt"))
    assert run(suite, "signal", *UNFIRED, "test_blocks.py").ret == pytest.ExitCode.INTERRUPTED


@pytest.mark.outside
def test_a_shared_setup_and_teardown_are_on_the_report_of_the_test_they_ran_in(suite: pytest.Pytester) -> None:
    run(suite, "signal", "--junitxml=report.xml", "test_shared.py").assert_outcomes(passed=1)
    properties = ElementTree.parse(suite.path / "report.xml").iterfind(".//property")
    rescoped = [rescoping(p.attrib["value"]) for p in properties if p.attrib["name"] == timeouts.RESCOPED]
    # pytest-asyncio's session-scoped fixtures are rescoped too.
    recorded = [r for r in rescoped if r.fixture == "shared"]
    assert [(r.phase, r.bound) for r in recorded] == [("setup", 2.0), ("teardown", 2.0)]
    # Each took its 1.3 s outside the test's bound, which at teardown had what setup left it less the call's own 1.3 s.
    assert all(r.seconds >= 1.3 for r in recorded)
    setup, teardown = recorded
    assert (setup.left <= 2.0, teardown.left <= setup.left - 1.3) == (True, True)


@dataclass(frozen=True)
class Rescoping:
    """A shared fixture's setup or teardown as the plugin recorded it on the test's report."""

    fixture: str
    phase: str
    # None where the suite has no bound.
    bound: float | None
    seconds: float
    left: float


def recorded(value: str) -> dict[str, object] | None:
    """The dict a plugin recorded on a test's report, as junitxml carries it, written out; None for anything else."""
    read: object = ast.literal_eval(value)
    # A mapping pattern reads only a mapping: `object` has none of its methods.
    return cast(dict[str, object], read) if isinstance(read, dict) else None


def rescoping(value: str) -> Rescoping:
    """[LAW:parse-dont-validate] a rescoping as junitxml carries it, the dict the plugin recorded, written out."""
    match recorded(value):
        case {
            "fixture": str(fixture),
            "phase": str(phase),
            "bound": float() | None as bound,
            "seconds": float(seconds),
            "left": float(left),
        }:
            return Rescoping(fixture, phase, bound, seconds, left)
        case _:
            raise AssertionError(f"a rescoping recorded as {value}")


@pytest.mark.outside
def test_under_the_thread_method_a_shared_setup_and_teardown_count_against_no_test(suite: pytest.Pytester) -> None:
    run(suite, "thread", "test_shared.py").assert_outcomes(passed=1)


@pytest.mark.outside
def test_under_the_thread_method_a_shared_setup_that_hangs_ends_the_run_in_its_own_bound(
    suite: pytest.Pytester,
) -> None:
    ran = run(suite, "thread", "test_hangs.py")
    assert ran.ret == 1
    ran.stdout.fnmatch_lines_random(["*+ Timeout +*", "*in shared_never_returns*", SUITE_MARKER])


@pytest.mark.outside
def test_under_the_thread_method_a_test_is_bounded_by_its_own_work_after_a_shared_setup(suite: pytest.Pytester) -> None:
    ran = run(suite, "thread", "test_rearmed.py")
    assert ran.ret == 1
    # The timer writes what the test had written by the time it fired, the marker among it.
    ran.stdout.fnmatch_lines_random(["*+ Timeout +*", "*in test_overruns_its_own_bound*", MARKER])


@pytest.mark.outside
def test_under_a_signal_a_shared_teardown_that_hangs_after_a_failure_ends_in_the_suites_bound(
    suite: pytest.Pytester,
) -> None:
    ran = run(suite, "signal", "test_hangs_after.py")
    ran.assert_outcomes(failed=1, errors=1)
    ran.stdout.fnmatch_lines(["*shared_hangs_after*", "E*Failed: Timeout (>2.0s) from pytest-timeout."])


@pytest.mark.outside
def test_under_a_signal_a_tests_own_teardown_that_hangs_after_a_failure_or_a_firing_ends_in_a_bound(
    suite: pytest.Pytester,
) -> None:
    ran = run(suite, "signal", "test_hangs_after_its_own.py")
    # Each teardown ended in the suite's bound: the failed test's is its error, and pytest counts the expected failure's
    # as an expected failure too.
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
        # The piece left running ran through the whole of the test's 2 s bound, which runs only inside its phases, and
        # through pytest's reporting between them, however long that took: at least 2.0 s.
        r"serial thread left running: piece 1 running since before this test began, at least (?:[2-9]|[1-9]\d+)\.\d s, 0 waiting",
        r"serial thread its own: piece 1 running since its call began, at most \d+\.\d s, 0 waiting",
        r"process: footprint_mb \d",
    ]
    assert [bool(re.search(pattern, where)) for pattern in said_of] == [True] * len(said_of), where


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
    ran = run(suite, "signal", "-p", "drain", "--junitxml=report.xml", "test_left_running.py")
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
    ran = run(suite, "signal", "-p", "drain", "--junitxml=report.xml", "test_passes_leaving_work.py")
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
    ran = run(suite, "signal", "-p", "drain", "test_never_ends.py")
    assert ran.ret == pytest.ExitCode.TESTS_FAILED
    ran.stdout.fnmatch_lines(
        ["*test_whose_mlx_work_never_ends left work on the serial threads that its teardown could not wait out*"]
    )
    assert "test_never_begun" not in ran.stdout.str()
