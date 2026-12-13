"""pytest-timeout's bound, scoped to the work it bounds: a fixture wider than one function is set up inside whichever test
first asks for it and torn down inside the last, yet it is the work of every test that shares it, so its setup and its
teardown run under the suite's bound and the test's own bound resumes with what it had left; and the test's bound runs
only inside its phases, never while pytest reports one, and through what is left of them after one fails; and a bound
that fires says where everything was and is spent: the rest of its test runs under the suite's bound (`spend`). A
plugin of its own, so a run in another process can load it by name with `-p timeouts`; conftest registers it for the
suite."""

import asyncio
import gc
import signal
import sys
import threading
import time
import traceback
from collections.abc import AsyncGenerator, Callable, Generator, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
from types import AsyncGeneratorType, CoroutineType, FrameType, GeneratorType
from typing import Any, Literal, cast

import pytest
from _pytest.capture import CaptureManager
from fixturephases import Phase, bracketed
from pytest_timeout import SESSION_EXPIRE_KEY, Settings, get_env_settings  # (untyped in pytest-timeout)

from hands import footprint
from hands.threads import SerialThread, Serving, Sighting, serial_threads, sighted

# A phase of a test, as pytest names the three it runs.
type When = Literal["setup", "call", "teardown"]


@dataclass(frozen=True)
class Timer:
    """[LAW:parse-dont-validate] the settings pytest-timeout arms a timer with, read once by their fields' order (timeout,
    method, func_only, disable_debugger_detection), typed: what this plugin arms a timer with, for however long it asks."""

    seconds: float
    method: Literal["signal", "thread"]
    func_only: bool
    debugger: bool

    @staticmethod
    def read(settings: Settings) -> "Timer":
        fields: tuple[object, ...] = tuple(settings)
        match fields:
            case (float(seconds), "signal" | "thread" as method, bool(func_only), bool(debugger)):
                return Timer(seconds, method, func_only, debugger)
            case _:
                raise pytest.UsageError(f"pytest-timeout armed a timer with {fields!r}, which this plugin cannot read")

    @staticmethod
    def suite(settings: Settings) -> "Timer | None":
        """The suite's own timer, from the settings pytest-timeout resolves for it: none where the suite has no bound, as
        `--timeout=0` gives it none."""
        fields: tuple[object, ...] = tuple(settings)
        match fields:
            case (float(seconds), *_) if seconds > 0:
                return Timer.read(settings)
            case _:
                return None

    @property
    def settings(self) -> Settings:
        """The settings pytest-timeout arms this timer with."""
        return Settings(self.seconds, self.method, self.func_only, self.debugger)


@dataclass(frozen=True)
class Armed:
    """The timer pytest-timeout armed for `item`, which fires at `deadline` on the monotonic clock: the test's own bound,
    or the suite's, once the test's own is `spent`; `cut` where the run's `--session-timeout` ends it before that bound
    would (`capped`)."""

    item: pytest.Item
    timer: Timer
    deadline: float
    spent: bool
    cut: bool


# The most a test's own bound may be, where a rule of the run holds the test to less than its bound: a quarantined test in a
# run whose session is bounded is held to the seconds it is priced at (conftest). Written as the run collects.
CEILING = pytest.StashKey[float]()

# The suite's own timer, resolved once as the run is configured: `--timeout`, PYTEST_TIMEOUT and the ini file, never a
# test's marker, and never the environment as a test has left it. None where the suite has no bound.
SUITE = pytest.StashKey[Timer | None]()


@dataclass(frozen=True)
class Paused:
    """`item`'s bound stopped between two of its phases with `left` of it still to run: the test's own, or the suite's,
    once the test's own is `spent`."""

    item: pytest.Item
    timer: Timer
    left: float
    spent: bool


# [LAW:no-shared-mutable-globals] [LAW:one-source-of-truth] the test's bound right now: armed, paused between its phases,
# or none. Written only as the run is configured, by the two hooks that arm and cancel a timer, which every arming and
# cancelling goes through, by `arm`, which records on what pytest-timeout armed whether the test's own bound is spent, and
# leaves none where it has no timer to arm, by `pause`, and by a failed phase's post-mortem, which keeps the bound it found.
BOUND = pytest.StashKey[Armed | Paused | None]()


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addini(
        "session_release",
        "seconds past the run's --session-timeout a teardown, or the work after a bound fired, has to let go of what its test held",
        type="float",
        default=RELEASE,
    )


@pytest.hookimpl(trylast=True)
def pytest_configure(config: pytest.Config) -> None:
    config.stash[SUITE] = Timer.suite(get_env_settings(config))
    config.stash[BOUND] = None


@pytest.hookimpl(wrapper=True)
def pytest_timeout_set_timer(item: pytest.Item, settings: Settings) -> Generator[None, object, object]:
    """[LAW:single-enforcer] pytest-timeout arms every timer, the ones this plugin asks for among them; this reads off what
    it armed, once it has: the deadline never comes before the timer's own, so a bound with nothing left by it has
    expired. Armed by pytest-timeout itself, it is the test's own bound; `arm` says which it armed. The handler the signal
    method installs then says where everything was; the thread method installs none."""
    timer = Timer.read(settings)
    armed = yield
    item.config.stash[BOUND] = Armed(item, timer, time.monotonic() + timer.seconds, spent=False, cut=False)
    match timer.method, signal.getsignal(signal.SIGALRM):
        case "signal", fires if callable(fires):
            _ = signal.signal(signal.SIGALRM, saying_where(item, fires))
        case _:
            pass
    return armed


def saying_where(
    item: pytest.Item, fires: Callable[[int, FrameType | None], Any]
) -> Callable[[int, FrameType | None], None]:
    """`fires`, pytest-timeout's handler, saying where everything was if it ends the test, and spending the test's bound
    (`spend`): under a debugger it returns, and nothing timed out. Its failure's traceback ends where the signal landed:
    in an async test the loop's select, which names no await."""

    def saying(signum: int, frame: FrameType | None) -> None:
        __tracebackhide__ = True
        fired = item.config.stash[BOUND]
        try:
            fires(signum, frame)
        except pytest.fail.Exception as timeout:
            failure = ended(fired, timeout)
            # [LAW:nothing-unseen] a report that fails is chained onto the timeout, never in its place.
            try:
                say_where(item, frame)
            except Exception as report:
                raise failure from report
            finally:
                spend(item)
            raise failure from timeout

    return saying


def ended(fired: Armed | Paused | None, timeout: pytest.fail.Exception) -> pytest.fail.Exception:
    """The failure a timer that fired ends its test with: pytest-timeout's own where it was the test's bound, and where the
    run's `--session-timeout` cut it short, one that says the session's time ran out, so the test it lands in is not read
    as the one that outgrew its bound: the time went to the tests before it as much as to it, and the shard's summary
    names each that ran past its price (tests/shards.py)."""
    match fired:
        case Armed(cut=True, timer=Timer(seconds=seconds)):
            return pytest.fail.Exception(
                f"session-timeout: the run's time ran out under this test, {seconds:.1f} s after its bound was armed and before the bound did; the shard's summary names each test that ran past its price"
            )
        case _:
            return timeout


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


def arm(item: pytest.Item, timer: Timer | None, spent: bool, when: When) -> None:
    """[LAW:single-enforcer] `timer` armed for `item`, as pytest-timeout arms every timer, or none where there is no
    timer: the one way this plugin arms a bound, whatever it arms one for, the suite's once the test's own is `spent`,
    and ending no later than the run's `--session-timeout` lets work `when` it runs (`capped`)."""
    match timer:
        case None:
            item.config.stash[BOUND] = None
        case Timer(seconds=seconds):
            bound = capped(seconds, ending(item.config), when)
            item.config.hook.pytest_timeout_set_timer(item=item, settings=replace(timer, seconds=bound).settings)
            match item.config.stash[BOUND]:
                case Armed() as armed:
                    item.config.stash[BOUND] = replace(armed, spent=spent, cut=bound < seconds)
                case unarmed:
                    raise RuntimeError(f"pytest-timeout armed {item.nodeid} a timer and its bound reads {unarmed!r}")


def spend(item: pytest.Item) -> None:
    """[LAW:single-enforcer] `item`'s own bound spent, by its firing or by a phase that ran to its end: whatever the test
    still runs, the rest of the phase, its teardown and the drain of the work it left, runs under the suite's bound,
    armed afresh at each firing, so each wait after one ends in a bound; `--timeout=0` gives the suite none, and so it
    none.

    [LAW:no-ambient-temporal-coupling] pytest-timeout's timer fires once, and what the test runs after it, a `finally`
    that waits or a teardown that drains the serial threads, would otherwise wait unbounded on the very work that ran
    over; a test that catches the firing runs on under the suite's bound too. What runs after a firing is the test letting
    go of what it holds, bounded as a teardown is."""
    arm(item, item.config.stash[SUITE], spent=True, when="teardown")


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
    started = time.monotonic()
    paused = pause(config, armed)
    suite = config.stash[SUITE]
    # A suite with no bound gives its shared fixtures none.
    arm(armed.item, suite, armed.spent, phase)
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
                    "bound": None if suite is None else suite.seconds,
                    "seconds": round(time.monotonic() - started, 3),
                    "left": round(paused.left, 3),
                },
            )
        )
        resume(paused, phase)


def pause(config: pytest.Config, armed: Armed) -> Paused:
    """[LAW:single-enforcer] `armed`'s timer cancelled, keeping what it had left for `resume`: the bound, paused."""
    left = armed.deadline - time.monotonic()
    config.hook.pytest_timeout_cancel_timer(item=armed.item)
    paused = config.stash[BOUND] = Paused(armed.item, armed.timer, left, armed.spent)
    return paused


def resume(paused: Paused, when: When) -> None:
    """[LAW:single-enforcer] `paused`'s bound re-armed with what it had left, for the work `when` it runs. One paused as it
    came due, with nothing left, is spent as a firing spends it, since a timer armed with nothing left would fire at once,
    inside pytest's own machinery rather than in any work it bounds."""
    if paused.left > 0:
        arm(paused.item, replace(paused.timer, seconds=paused.left), paused.spent, when)
    else:
        spend(paused.item)


# The seconds past the run's `--session-timeout` a teardown is given to let go of what its test held, the default of the
# `session_release` ini option: the stopped test's teardown measured 12 s on a CI runner (run 47826708031).
RELEASE = 20.0


@dataclass(frozen=True)
class Ending:
    """The run's `--session-timeout` as a bound reads it: the seconds `left` of it, and the seconds past it a teardown has
    to let go of what its test held (`release`)."""

    left: float
    release: float

    def deadline(self, when: When) -> float:
        """The seconds the work `when` it runs has from now: a setup or call to the session's end, so a test still running
        then is ended there and named, as its own bound would end it, and the run stops and reports (pytest-timeout); a
        teardown, and the work after a bound fired, `release` past it, so what the work holds is let go however it ended
        and the run still ends a known time after the session does."""
        match when:
            case "teardown":
                return self.left + self.release
            case "setup" | "call":
                return self.left


def ending(config: pytest.Config) -> Ending | None:
    """The run's `--session-timeout` as it stands now, None for a run given none. pytest-timeout itself only stops the run
    once a test ends past it, so a test still running then would run on to its own bound."""
    expires = cast(float | None, config.stash[SESSION_EXPIRE_KEY])  # (untyped in pytest-timeout)
    # (pytest types an ini value as Any: `session_release` is registered as a float)
    return Ending(expires - time.time(), cast(float, config.getini("session_release"))) if expires else None


def capped(bound: float, end: Ending | None, when: When) -> float:
    """[LAW:single-enforcer] a bound armed for work `when` it runs, ending no later than the session lets that work run
    (`Ending.deadline`). [LAW:no-silent-failure] work that starts once that is out fails at once, saying so:
    pytest-timeout's timer cannot be armed for no time."""
    match end:
        case None:
            return bound
        case Ending():
            deadline = end.deadline(when)
            if deadline <= 0:
                pytest.fail(
                    f"session-timeout: the run's time was out before this {when} started ({-deadline:.1f} s past it)"
                )
            return min(bound, deadline)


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
    pytest-timeout's wrapper, it waits paused for the setup phase, no longer than the test's CEILING where the run sets
    one."""
    armed = item.config.stash[BOUND]
    if isinstance(armed, Armed):
        paused = pause(item.config, armed)
        if (ceiling := item.stash.get(CEILING, paused.left)) < paused.left:
            item.config.stash[BOUND] = replace(paused, left=ceiling)
    WATCH.test_began(looked())
    return (yield)


def phase(item: pytest.Item, when: When) -> Generator[None, None, None]:
    """[LAW:single-enforcer] the test's bound runs only inside its phases. pytest-timeout arms one timer for the whole
    runtest protocol, so pytest's reporting of each phase runs under it, and a timer that fires there ends the run in
    INTERNALERROR. So the bound pauses as each phase ends, still inside pytest's call of it, where a timer that fires is
    that phase's error, and resumes with what it had left as the next phase starts: the reporting between counts against
    no bound."""
    config = item.config
    match config.stash[BOUND]:
        case Paused() as paused:
            resume(paused, when)
        case Armed() | None:
            pass
    WATCH.phase_began(when, looked())
    try:
        return (yield)
    finally:
        armed = config.stash[BOUND]
        # Under `timeout_func_only` pytest-timeout's own call hook has already ended the bound.
        if isinstance(armed, Armed):
            _ = pause(config, armed)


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
    """Every serial thread as read at one moment, which lies between two readings of this plugin's clock."""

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
    # [LAW:nothing-unseen] what the process holds, as the run samples it: a refused read says so in its place.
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
    # [LAW:nothing-unseen] every loop's tasks: all_tasks() answers for this thread's running loop alone, and asyncio lists no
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
