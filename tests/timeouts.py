"""pytest-timeout's bound, scoped to the work it bounds: a fixture wider than one function is set up inside whichever test
first asks for it and torn down inside the last, yet it is the work of every test that shares it, so its setup and its
teardown run under the suite's bound and the test's own bound resumes with what it had left; and the test's bound runs
only inside its phases, never while pytest reports one; and a bound that fires says where everything was. A plugin of its own, so a
run in another process can load it by name with `-p timeouts`; conftest registers it for the suite."""

import asyncio
import gc
import signal
import sys
import threading
import time
import traceback
from collections.abc import AsyncGenerator, Callable, Generator, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from types import AsyncGeneratorType, CoroutineType, FrameType, GeneratorType
from typing import Any, Literal, cast

import pytest
from _pytest.capture import CaptureManager
from fixturephases import Phase, bracketed
from pytest_timeout import SESSION_EXPIRE_KEY, Settings, get_env_settings  # (untyped in pytest-timeout)


@dataclass(frozen=True)
class Armed:
    """The timer pytest-timeout armed for `item`, which fires at `deadline` on the monotonic clock."""

    item: pytest.Item
    settings: Settings
    deadline: float


# The suite's own settings, resolved once as the run is configured: `--timeout`, PYTEST_TIMEOUT and the ini file, never a
# test's marker, and never the environment as a test has left it.
SUITE = pytest.StashKey[Settings]()


@dataclass(frozen=True)
class Paused:
    """`item`'s bound stopped between two of its phases with `left` of it still to run."""

    item: pytest.Item
    settings: Settings
    left: float


# [LAW:no-shared-mutable-globals] [LAW:one-source-of-truth] the test's bound right now: armed, paused between its phases,
# or none. Written only as the run is configured, by the two hooks that arm and cancel a timer, by `resume`, and with
# what `pause` returns as a test's protocol starts and as each of its phases ends.
BOUND = pytest.StashKey[Armed | Paused | None]()


@pytest.hookimpl(trylast=True)
def pytest_configure(config: pytest.Config) -> None:
    config.stash[SUITE] = get_env_settings(config)
    config.stash[BOUND] = None


@pytest.hookimpl(wrapper=True)
def pytest_timeout_set_timer(item: pytest.Item, settings: Settings) -> Generator[None, object, object]:
    """[LAW:single-enforcer] pytest-timeout arms every timer, the ones this plugin asks for among them; this reads off what
    it armed, once it has: the deadline never comes before the timer's own, so a bound with nothing left by it has
    expired. The signal it armed then says where everything was; the thread method's timer has no signal."""
    armed = yield
    item.config.stash[BOUND] = Armed(item, settings, time.monotonic() + settings.timeout)  # (untyped in pytest-timeout)
    fires = signal.getsignal(signal.SIGALRM)
    if callable(fires):
        signal.signal(signal.SIGALRM, saying_where(item, fires))
    return armed


def saying_where(
    item: pytest.Item, fires: Callable[[int, FrameType | None], Any]
) -> Callable[[int, FrameType | None], None]:
    """`fires`, pytest-timeout's handler, saying where everything was if it ends the test: under a debugger it returns, and
    nothing timed out. Its failure's traceback ends where the signal landed: in an async test the loop's select, which names
    no await."""

    def saying(signum: int, frame: FrameType | None) -> None:
        __tracebackhide__ = True
        try:
            fires(signum, frame)
        except pytest.fail.Exception as timeout:
            # [LAW:nothing-unseen] a report that fails is chained onto the timeout, never in its place: the timer fires once,
            # so a test that caught the report's error would run on with no bound.
            try:
                say_where(item, frame)
            except Exception as report:
                raise timeout from report
            raise

    return saying


def say_where(item: pytest.Item, frame: FrameType | None) -> None:
    """Where everything was as `item`'s bound ended it, said before the failure leaves the signal's handler: on the failure,
    and past the capture, flushed, because CI keeps only its log, a job cancelled at its limit never prints the session's
    failures, and a task's step can swallow the failure itself."""
    where = f"{item.nodeid} timed out:\n{''.join(traceback.format_stack(frame))}\n{stalled()}"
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
    """pytest-timeout ending the test's bound ends it paused or armed: after a failure, in pytest_exception_interact, the
    phases left run unbounded, as pytest-timeout's own would."""
    item.config.stash[BOUND] = None
    return (yield)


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
    started = time.monotonic()
    paused = pause(config, armed)
    suite = config.stash[SUITE]
    bound = cast(float | None, suite.timeout)  # (untyped in pytest-timeout)
    # A suite with no bound gives its shared fixtures none.
    if bound:
        config.hook.pytest_timeout_set_timer(
            item=armed.item, settings=suite._replace(timeout=capped(bound, session_left(config), phase))
        )
    try:
        yield
    finally:
        config.hook.pytest_timeout_cancel_timer(item=armed.item)
        # [LAW:nothing-unseen] the bound the work ran under, how long it took, and what the test had left: a timeout
        # reported after it names that remainder, not the test's configured bound. Recorded before the re-arm, which a
        # bound with next to nothing left fires at once.
        armed.item.user_properties.append(
            (
                RESCOPED,
                {
                    "phase": phase,
                    "fixture": fixture,
                    "bound": bound,
                    "seconds": round(time.monotonic() - started, 3),
                    "left": round(paused.left, 3),
                },
            )
        )
        resume(config, paused, phase)


def pause(config: pytest.Config, armed: Armed) -> Paused:
    """[LAW:single-enforcer] `armed`'s timer cancelled, keeping what it had left for `resume`."""
    left = armed.deadline - time.monotonic()
    config.hook.pytest_timeout_cancel_timer(item=armed.item)
    return Paused(armed.item, armed.settings, left)


def resume(config: pytest.Config, paused: Paused, when: Phase | Literal["call"]) -> None:
    """[LAW:single-enforcer] `paused`'s bound re-armed with what it had left. A bound with nothing left has fired, and
    pytest-timeout's timer fires once: a timer re-armed with nothing left would fire at once, inside pytest's own machinery
    rather than in any work it bounds, and report a second timeout for the one the test already has."""
    if paused.left > 0:
        config.hook.pytest_timeout_set_timer(
            item=paused.item, settings=paused.settings._replace(timeout=capped(paused.left, session_left(config), when))
        )
    else:
        config.stash[BOUND] = None


def session_left(config: pytest.Config) -> float | None:
    """The seconds left of the run's `--session-timeout`, None for a run given none. pytest-timeout itself only stops the run
    once a test ends past it, so a test still running then would run on to its own bound."""
    expires = config.stash[SESSION_EXPIRE_KEY]
    return expires - time.time() if expires else None


def capped(bound: float, left: float | None, when: Phase | Literal["call"]) -> float:
    """[LAW:single-enforcer] a bound armed for a test's setup or call, or a shared fixture's setup, ending no later than the
    session's `left`: a test still running as the session's time runs out is ended there and named, as its own bound would
    end it, and the run then stops and reports (pytest-timeout), so the run ends inside its step's limit with each finished
    test's seconds. A teardown keeps its own bound, so what the work holds is let go however the work ended.
    [LAW:no-silent-failure] work that starts once the session's time is out fails at once, saying so: pytest-timeout's
    timer cannot be armed for no time."""
    if left is None or when == "teardown":
        return bound
    if left <= 0:
        pytest.fail(f"session-timeout: the run's time was out before this work started ({-left:.1f} s past it)")
    return min(bound, left)


# The name a rescoping is recorded under on a test's report.
RESCOPED = "timeouts.shared"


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
        item.config.stash[BOUND] = pause(item.config, armed)
    return (yield)


def phase(item: pytest.Item, when: Phase | Literal["call"]) -> Generator[None, None, None]:
    """[LAW:single-enforcer] the test's bound runs only inside its phases. pytest-timeout arms one timer for the whole
    runtest protocol, so pytest's reporting of each phase runs under it, and a timer that fires there ends the run in
    INTERNALERROR. So the bound pauses as each phase ends, still inside pytest's call of it, where a timer that fires is
    that phase's error, and resumes with what it had left as the next phase starts: the reporting between counts against
    no bound."""
    config = item.config
    paused = config.stash[BOUND]
    if isinstance(paused, Paused):
        resume(config, paused, when)
    try:
        return (yield)
    finally:
        armed = config.stash[BOUND]
        # Under `timeout_func_only` pytest-timeout's own call hook has already ended the bound.
        if isinstance(armed, Armed):
            config.stash[BOUND] = pause(config, armed)


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_setup(item: pytest.Item) -> Generator[None, None, None]:
    return (yield from phase(item, "setup"))


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_call(item: pytest.Item) -> Generator[None, None, None]:
    return (yield from phase(item, "call"))


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_teardown(item: pytest.Item) -> Generator[None, None, None]:
    return (yield from phase(item, "teardown"))


def stalled() -> str:
    """Where everything was as a wait stalled or a bound fired: each other thread's stack, by the thread's name, and each pending task's
    whole await chain, from its coroutine down to the one waiting. The loop's own thread is the stalled wait itself, which
    its task's chain shows. Task.print_stack stops at the task's own coroutine on 3.12, above the wait
    (asyncio.format_call_graph walks the chain from 3.14)."""
    names = {thread.ident: thread.name for thread in threading.enumerate()}
    threads = [
        f"thread {names.get(ident, ident)}:\n{''.join(traceback.format_stack(frame))}"
        for ident, frame in sys._current_frames().items()  # (sys documents it, the one view of every thread's frame)
        if ident != threading.get_ident()
    ]
    # [LAW:nothing-unseen] every loop's tasks: all_tasks() answers for this thread's running loop alone, and asyncio lists no
    # loops. A stopped loop's are among them, as a sync wait can be on one, and the loop's repr says which it is. By type(), as
    # isinstance() asks each object its __class__, which a dead weakref.proxy raises on.
    pending = [held for held in gc.get_objects() if issubclass(type(held), asyncio.Task) and not held.done()]
    tasks = [f"{task!r} on {task.get_loop()!r}:\n{''.join(awaits(task.get_coro()))}" for task in pending]
    return "\n".join(threads + (tasks or ["no task is pending"]))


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
