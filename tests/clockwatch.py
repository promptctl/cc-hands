"""Which test modules reach the machine's time, ids, and randomness, held to TO_MOVE and PERMANENT.

[LAW:single-enforcer] This is the one check on tests/. It charges a reach to an owner it can name without asking the
stack who called, in one of two ways:

- What a module's own code reaches, read from its source by the code scan (tests/clockscan.py), whether or not this run
  ran it: each read and wait, the machine's clock it hands to hands (`SYSTEM`), and code it writes out for another
  interpreter. They are charged to that module.
- What a test's own work does as it runs: each call of a wait in clockscan's `WAITS` handed seconds or a deadline, and
  every other reach of hands' own `SystemClock`, each by the call the work made and not the waits that call makes in
  turn. They are charged to the module of the test whose work it is. A test's own work is its call and the setup and
  teardown of each fixture that serves its module alone, a function's, a class's or the module's, where the watch names
  the test's module in `OWNER`, and what that work starts in its context, which asyncio's tasks and callbacks,
  `asyncio.to_thread` and pytest-asyncio's runs of async tests and fixtures copy as they are made.

A module held to move or for good is held, facility by facility, to what the scan reads its source reach, which is the
same on every run of a tree, and whole for what its run reaches, as a library reaches some only on a race. So a held
module whose source reaches one more facility fails every run, and so does an entry holding one its source no longer
reaches. A module held for its run's reaches alone, with no facility of its source's, is found stale by a run of the whole
suite that passed and saw it reach nothing, and every other run says it could not tell, and why. That finding rests on
the run: a module whose one reach is a library's race is found stale by a run the race did not come in.

Outside both, nothing is charged and nothing is proven: a library's read of the clock, a wait `WAITS` does not name, the
hooks around a test's phases, a package's or the session's fixture, collection, a thread's work, which starts in a
context of its own, and a child process's run. The scan charges the code under tests/ a child runs, as every module's
own, but not what that code reaches through hands or a library as it runs: tests/fixtures/hung_worker.py arms
faulthandler's countdown, on the machine's time, through the watchdog timer `cli.parties_on` binds, and no one is charged.
What the watch sees reached there is no test's, and the summary names it by where the run was, so a run that sees a held
module reach nothing says only that the watch saw none. A wait bound before the watch installs, by a `from time import
sleep` in a module imported before it, a default argument or a class attribute, escapes the runtime half.
"""

import contextlib
import contextvars
import functools
import inspect
import threading
from collections import defaultdict
from collections.abc import Callable, Generator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from pathlib import Path

import pytest
from clockscan import WAITS, Place, offenders, resolved
from fixturephases import bracketed

from hands.clock import SystemClock

# [LAW:no-ambient-temporal-coupling] exception: the clock's own tests, which prove the adapter against the machine it
# reads, and the two checks', whose samples reach it: their reaches are the adapter's, not a test's.
CLOCK_TESTS = ("test_clock.py", "test_clock_boundary.py", "test_clockwatch.py")

# [LAW:no-ambient-temporal-coupling] exception: test modules whose verdict still waits on the machine's time, struck off as
# each moves onto a VirtualClock it advances, each with every facility its source reaches, by the code scan's name, held
# as the module's docstring says. A module is moved whole or not at all.
TO_MOVE: Mapping[str, AbstractSet[str]] = {
    "conftest.py": {".time", "asyncio.sleep", "asyncio.wait_for", "datetime.datetime.now", "hands.clock.SYSTEM", "time", "time.sleep", "uuid"},
    "fixtures/standin_daemon.py": {"datetime.datetime.now", "hands.clock.SYSTEM"},
    "test_answer_permission.py": {"asyncio.wait_for"},
    "test_asides.py": set(),
    "test_atdesk.py": {"asyncio.sleep", "hands.clock.SYSTEM", "time"},
    "test_attention.py": {"asyncio.timeout", "asyncio.wait_for", "hands.clock.SYSTEM"},
    "test_audit.py": {"asyncio.wait_for", "hands.clock.SYSTEM"},
    "test_backlogpage.py": {"asyncio.wait_for", "hands.clock.SYSTEM", "uuid"},
    "test_brain.py": {"asyncio.sleep", "asyncio.timeout", "asyncio.wait_for", "hands.clock.SYSTEM", "hands.clock.SystemClock"},
    "test_brain_turns.py": set(),
    "test_brainpage.py": {"asyncio.sleep", "hands.clock.SYSTEM"},
    "test_catch_up.py": set(),
    "test_child.py": {".join", ".wait", "asyncio.sleep", "concurrent.futures.*", "hands.clock.SYSTEM", "os.*", "time"},
    "test_clipowner.py": {"asyncio.sleep", "asyncio.timeout", "hands.clock.SYSTEM"},
    "test_command_event.py": {"datetime.datetime.now", "hands.clock.SYSTEM"},
    "test_command_imports.py": set(),
    "test_conversation.py": set(),
    "test_conversationpage.py": {"asyncio.sleep", "hands.clock.SYSTEM"},
    "test_cues.py": set(),
    "test_daemon_config.py": {"asyncio.sleep", "asyncio.wait_for", "datetime.datetime.now", "hands.clock.SYSTEM"},
    "test_delta.py": {".time", "asyncio.sleep", "asyncio.wait", "asyncio.wait_for", "datetime.datetime.now", "hands.clock.SYSTEM", "time"},
    "test_devices.py": {"asyncio.sleep", "hands.clock.SYSTEM"},
    "test_display.py": set(),
    "test_echoscore.py": set(),
    "test_filing.py": {"hands.clock.SYSTEM"},
    "test_focus.py": {"datetime.datetime.now", "hands.clock.SYSTEM"},
    "test_front.py": set(),
    "test_gallerypage.py": set(),
    "test_hermetic.py": set(),
    "test_input_tools.py": {"datetime.datetime.now", "hands.clock.SYSTEM"},
    "test_library.py": {".wait", "hands.clock.SYSTEM"},
    "test_liveness.py": {".time", "asyncio.wait_for", "time"},
    "test_microphone.py": {".join", "asyncio.sleep", "hands.clock.SYSTEM"},
    "test_naming.py": set(),
    "test_narrator.py": {"asyncio.timeout", "asyncio.wait_for", "hands.clock.SYSTEM"},
    "test_npm_registry.py": set(),
    "test_occurrences.py": {"hands.clock.SYSTEM"},
    "test_offline.py": set(),
    "test_otlp.py": {"datetime.datetime.now", "hands.clock.SYSTEM", "time", "time.sleep"},
    "test_own_model.py": {"asyncio.wait_for", "hands.clock.SYSTEM"},
    "test_patience.py": {".call_later", "time", "time.sleep"},
    "test_phone.py": {"hands.clock.SYSTEM"},
    "test_phone_listening.py": {"hands.clock.SYSTEM"},
    "test_phonepage.py": {"asyncio.sleep", "hands.clock.SYSTEM", "time"},
    "test_phonewake.py": set(),
    "test_pinned.py": {"hands.clock.SYSTEM"},
    "test_pinnedfile_served.py": {"asyncio.sleep", "hands.clock.SYSTEM"},
    "test_playback.py": {"asyncio.wait_for", "hands.clock.SYSTEM"},
    "test_progress.py": {"asyncio.wait_for", "hands.clock.SYSTEM"},
    "test_proxy.py": {"asyncio.sleep", "asyncio.wait_for", "hands.clock.SYSTEM"},
    "test_pushtotalk.py": {".time", "asyncio.timeout", "asyncio.wait_for", "datetime.datetime.now", "hands.clock.SYSTEM"},
    "test_read_session.py": set(),
    "test_readiness.py": {"datetime.datetime.now", "hands.clock.SYSTEM"},
    "test_recall.py": {"hands.clock.SYSTEM"},
    "test_recorded_turns.py": set(),
    "test_recorder.py": set(),
    "test_refocus.py": set(),
    "test_render.py": set(),
    "test_restart.py": {".time", ".wait", "asyncio.sleep", "datetime.datetime.now", "hands.clock.SYSTEM", "os.urandom", "time", "time.sleep"},
    "test_sentences.py": set(),
    "test_smoke.py": {"asyncio.wait_for", "datetime.datetime.now", "hands.clock.SYSTEM"},
    "test_spoken.py": set(),
    "test_spotify.py": set(),
    "test_stage.py": set(),
    "test_start.py": {"hands.clock.SYSTEM"},
    "test_startsession.py": {"datetime.datetime.now"},
    "test_status.py": {"asyncio.sleep", "asyncio.wait_for", "datetime.datetime.now", "hands.clock.SYSTEM", "time", "time.sleep"},
    "test_steps.py": set(),
    "test_streaming.py": {"hands.clock.SYSTEM"},
    "test_subagents.py": set(),
    "test_summary_store.py": {"asyncio.sleep", "asyncio.wait_for", "hands.clock.SYSTEM"},
    "test_system.py": {"asyncio.timeout", "datetime.datetime.now", "hands.clock.SYSTEM", "time"},
    "test_tail.py": {"asyncio.wait_for"},
    "test_talking_over.py": {"hands.clock.SYSTEM", "time"},
    "test_tool_runs.py": {"hands.clock.SYSTEM"},
    "test_transcript.py": set(),
    "test_transcription_weights.py": set(),
    "test_typing.py": {".join", "time", "time.sleep"},
    "test_update.py": {".wait", "datetime.datetime.now", "hands.clock.SYSTEM", "time", "time.sleep"},
    "test_usage.py": {"hands.clock.SYSTEM"},
    "test_utterance.py": {".wait", "asyncio.sleep", "asyncio.timeout", "hands.clock.SYSTEM"},
    "test_voice_turns.py": {".wait", "asyncio.sleep", "hands.clock.SYSTEM"},
    "test_voiceprints.py": set(),
    "test_voices.py": set(),
    "test_wake.py": {"asyncio.timeout", "hands.clock.SYSTEM"},
    "test_whisper.py": {"hands.clock.SYSTEM"},
    "test_wide.py": {"datetime.datetime.now", "hands.clock.SYSTEM"},
    "test_wrapper.py": {".wait", "hands.clock.SYSTEM"},
}  # fmt: skip

REAL_CLAUDE_CODE = "it runs a real Claude Code, and nothing tells it when Claude Code has done what it waits on"
REAL_CHROME = (
    "its verdict waits on a real Chrome drawing the pages on the machine's time, as the routes behind them run on it"
)
PYTEST_TIMEOUT = "it bounds each test's work by pytest-timeout's timer, which runs on the machine's time, and says by the same clock how long the work ran"
REAL_WHISPER = (
    "numba compiles the real Whisper's word timing as the model loads, and times each compile by the machine's clock"
)


@dataclass(frozen=True)
class Permanent:
    """A module held for good: why a clock the test advances cannot stand in for the party it reaches, and each facility its
    source reaches, by the code scan's name, held as TO_MOVE holds them."""

    why: str
    reaches: AbstractSet[str]


# [LAW:no-ambient-temporal-coupling] exception: test modules that test hands against a real party that runs on the
# machine's time, and the modules the suite reaches one through, each with why a clock the test advances cannot stand in
# for it. They are never moved, and a run that collects a test of one not marked outside fails: the unit layer would run it,
# off the watch.
PERMANENT: Mapping[str, Permanent] = {
    "drain.py": Permanent(PYTEST_TIMEOUT, {"time"}),
    "test_runwatchdog_contract_spawned.py": Permanent(
        "pytester bounds a hung interpreter through Popen.wait(timeout), which polls on the POSIX clock", set()
    ),
    "test_timeouts_contract_spawned.py": Permanent("it runs suites in a process of their own under pytest-timeout, whose timer only the machine's time fires", {"time", "time.sleep"}),
    "timeouts.py": Permanent(PYTEST_TIMEOUT, {"time"}),
    "runwatchdog.py": Permanent("it ends a run whose test's bound cannot end it, from a process of its own, on the machine's time, which runs on while the run's Python does not", {"time"}),
    "fixtures/brain_dies.py": Permanent("it starts a real brain, on the machine's clock its processes run on, as a hands killed outright, and only its lifeline's read, ended as the real terminal hands held closes, ends what it started", {"hands.clock.SYSTEM"}),
    "fixtures/lifeline_dies.py": Permanent("it arms a real lifeline, waiting on the machine's clock for the real shell to say its trap is set, as a hands that dies before it asks tmux for the session, and only the lifeline's read, ended as the real terminal hands held closes, takes the claim", {"hands.clock.SYSTEM"}),
    "test_children_contract_spawned.py": Permanent("its programs the OS runs, and SpawnedChildren kills at their limit, on the machine's time", {".wait", "hands.clock.SystemClock"}),
    "fetches.py": Permanent("it fetches the files the suite runs on from the network before any test, and says how long each took by the machine's clock", {"hands.clock.SYSTEM", "time"}),
    "pagefixtures.py": Permanent(REAL_CHROME, {"hands.clock.SYSTEM"}),
    "pinnedbrain.py": Permanent(REAL_CLAUDE_CODE, {"asyncio.sleep", "asyncio.timeout", "asyncio.wait_for", "hands.clock.SYSTEM"}),
    "test_deskdriver_models.py": Permanent("Smart Turn's own code reads the machine's time as it takes audio", set()),
    "test_native_call.py": Permanent("the real aiortc peers exchange ICE, DTLS and RTP on the event loop on the machine clock", {"asyncio.timeout", "hands.clock.SYSTEM"}),
    "test_hostlink.py": Permanent("aiohttp pings each end of a host's websocket, and finds a silent one dead, on the loop's time, the machine's", {"asyncio.timeout", "hands.clock.SYSTEM"}),
    "test_lsappinfo_contract_mac.py": Permanent("it reads the app in front from the real lsappinfo, a child that runs in real time, so only the machine's time ends its limit on one that hangs", {"hands.clock.SYSTEM"}),
    "test_pages.py": Permanent(REAL_CHROME, {"hands.clock.SYSTEM"}),
    "test_phonewakepage.py": Permanent(REAL_CHROME, {"asyncio.sleep", "hands.clock.SYSTEM"}),
    "test_mac_transfers.py": Permanent(
        "the real aiohttp transport arms its socket deadline on the event loop clock while serving loopback ranges", set()
    ),
    "test_pinned_brain.py": Permanent(REAL_CLAUDE_CODE, set()),
    "test_wifi_listener.py": Permanent("OpenSSL checks the local listener certificate against the machine date supplied by RealWall", set()),
    "test_proxy_connect.py": Permanent("its clients verify the certificate the proxy's authority signs against the machine's own time, so the authority is made on it", {"hands.clock.SYSTEM"}),
    "test_pseudoterminals_contract_spawned.py": Permanent("its programs run on real terminals, and SpawnedChildren stops one within its grace, on the machine's time", {"hands.clock.SystemClock"}),
    "test_session_contract_pinned.py": Permanent("it shows a real Claude Code waits on an end's reply by holding the reply for seconds of the machine's time, the time Claude Code waits on", {"asyncio.sleep"}),
    "test_terminal_contract_pinned.py": Permanent(REAL_CLAUDE_CODE, set()),
    "test_terminals_contract_tmux.py": Permanent("its tmux server and programs say only by what they leave that they are up", {"hands.clock.SYSTEM"}),
    "test_whisper_recorded.py": Permanent(REAL_WHISPER, set()),
    "test_whisper_takes.py": Permanent(REAL_WHISPER, set()),
}  # fmt: skip


def methods(cls: type[object]) -> frozenset[str]:
    """The public functions `cls` defines itself, by name."""
    members: Mapping[str, object] = vars(cls)
    return frozenset(
        name for name, member in members.items() if inspect.isfunction(member) and not name.startswith("_")
    )


# Each of SystemClock's methods: a reach whatever it is handed, but a wait `WAITS` says it was handed no seconds for.
CLOCK = frozenset(f"hands.clock.SystemClock.{name}" for name in methods(SystemClock))


@dataclass(frozen=True)
class Own:
    """A test's own work, or a fixture's that serves its module alone, charged to that module."""

    module: str


@dataclass(frozen=True)
class Harness:
    """Work the run does that is no test's own, charged to no one and named by where the run was doing it."""

    where: str


# Work outside every test's phases: collection, a session's start and end, and a thread's, which starts in a context of
# its own.
UNPHASED = Harness("outside every test's phases, or on a thread")

# Whose work runs here, named as that work starts.
OWNER = contextvars.ContextVar[Own | Harness]("clockwatch.owner", default=UNPHASED)

# The scopes a fixture serves one module's tests alone at, set up and torn down for them: a package's or the session's is
# shared by every module that asks for it.
ONE_MODULE = ("function", "class", "module")


@contextlib.contextmanager
def owning(owner: Own | Harness) -> Generator[None]:
    """Work run here, and what it starts in its context, as `owner`'s."""
    token = OWNER.set(owner)
    try:
        yield
    finally:
        OWNER.reset(token)


class _Within(threading.local):
    """Whether this thread is inside a call of a wait the watch stands in for: the thread's, not a context's, as a task a
    call makes runs once the call has returned."""

    wait = False


_WITHIN = _Within()


class Watch:
    """The record of one run: each module under `tests` with what it was charged, and what was reached as no test's."""

    def __init__(
        self,
        tests: Path,
        patch: pytest.MonkeyPatch,
        to_move: Mapping[str, AbstractSet[str]],
        permanent: Mapping[str, Permanent],
        outside: Callable[[pytest.Item], bool],
    ) -> None:
        self.tests = tests
        # [LAW:single-enforcer] a module is held one way, to move or for good.
        if both := sorted(to_move.keys() & permanent.keys()):
            raise pytest.UsageError(f"held both to move and for good (tests/clockwatch.py): {both}")
        # Every module that may reach the machine's time, held to move or for good, with what its source is held to reach.
        self.held: Mapping[str, AbstractSet[str]] = {
            **to_move,
            **{module: entry.reaches for module, entry in permanent.items()},
        }
        self.permanent = permanent
        self.outside = outside
        # Each module held for good with the tests collected from it that are not marked outside, which the unit layer runs.
        self.unmarked: defaultdict[str, list[str]] = defaultdict(list)
        self._patch = patch
        # What each module's tests' own work was seen to reach as the run went, which `verdict` takes apart from what the code
        # scan reads in its source, by name: only the scan's reads are the same on every run.
        self.seen: defaultdict[str, set[str]] = defaultdict(set)
        # [LAW:no-silent-failure] what was reached as no test's own work, by where the run was: outside what the watch proves,
        # and named for it.
        self.unowned: defaultdict[str, set[str]] = defaultdict(set)
        self.verdict = Verdict({}, frozenset(), {}, Unchecked(("the session has not finished",)), {})
        self._ran: set[str] = set()
        self._skipped = False
        self._deselected = False

    def _of(self, path: Path) -> str | None:
        """The module at `path`, relative to tests/; None for one outside it.

        [LAW:one-source-of-truth] every path the watch compares is resolved, so a checkout a run reaches through a symlink,
        by the paths it names or by its --rootdir, is one checkout, spelled as each is."""
        path = path.resolve()
        return path.relative_to(self.tests).as_posix() if path.is_relative_to(self.tests) else None

    def _reached(self, facility: str) -> None:
        """A reach of `facility` charged to the test whose own work runs here, or recorded as the harness's."""
        match OWNER.get():
            case Own(module=module):
                if module not in CLOCK_TESTS:
                    self.seen[module].add(facility)
            case Harness(where=where):
                self.unowned[where].add(facility)

    def wrap(
        self, facility: str, function: Callable[..., object], place: Place | None, called_on: int
    ) -> Callable[..., object]:
        """`function`, each call a reach of `facility` but a wait handed no seconds at `place`; its first `called_on`
        arguments are the instance it is called on."""

        @functools.wraps(function)
        def reached(*args: object, **kwargs: object) -> object:
            # [LAW:single-enforcer] the reach is the call the work made: a wait the watch stands in for, made inside
            # another, is that one's.
            if _WITHIN.wait:
                return function(*args, **kwargs)
            if place is None or place.waits(place.handed(args[called_on:], kwargs)):
                self._reached(facility)
            _WITHIN.wait = True
            try:
                return function(*args, **kwargs)
            finally:
                _WITHIN.wait = False

        # [LAW:types-are-the-program] a coroutine function's stand-in is one too, as asyncio and mock ask of it.
        if inspect.iscoroutinefunction(function):
            _ = inspect.markcoroutinefunction(reached)
        return reached

    def install(self) -> None:
        for facility in WAITS.keys() | CLOCK:
            target = resolved(facility)
            # A class waits as it is made.
            holder, _, attribute = facility.rpartition(".")
            owner, attribute = (target, "__init__") if inspect.isclass(target) else (resolved(holder), attribute)
            # Every row of `WAITS` and every method of the clock names something called.
            function: Callable[..., object] = getattr(owner, attribute)
            # A function a class holds is called on its instance first.
            self._patch.setattr(
                owner, attribute, self.wrap(facility, function, WAITS.get(facility), int(inspect.isclass(owner)))
            )

    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_setup(self, item: pytest.Item) -> Generator[None, object, object]:
        with owning(Harness(f"setting up {item.nodeid.partition('::')[0]}")):
            return (yield)

    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_call(self, item: pytest.Item) -> Generator[None, object, object]:
        # [LAW:single-enforcer] a test's own work is named here, and at the setup and teardown of the fixtures that serve
        # its module alone, and nowhere else.
        module = self._of(item.path)
        if module is not None:
            self._ran.add(module)
        with owning(Own(module) if module is not None else UNPHASED):
            return (yield)

    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_teardown(self, item: pytest.Item) -> Generator[None, object, object]:
        with owning(Harness(f"tearing down {item.nodeid.partition('::')[0]}")):
            return (yield)

    @pytest.hookimpl(wrapper=True)
    def pytest_fixture_setup(
        self, fixturedef: pytest.FixtureDef[object], request: pytest.FixtureRequest
    ) -> Generator[None, object, object]:
        module = self._of(request.path) if fixturedef.scope in ONE_MODULE else None
        owner = (
            Own(module)
            if module is not None
            else Harness(f"the {fixturedef.scope}-scoped fixture {fixturedef.argname}")
        )
        return (yield from bracketed(request, lambda _when: owning(owner)))

    def pytest_itemcollected(self, item: pytest.Item) -> None:
        # [LAW:single-enforcer] which tests need the outside is the layer's to say, by the one predicate it selects on, asked
        # of every test collected, a layer's run deselecting it or not: one the unit layer runs is off the watch with its module.
        if (module := self._of(item.path)) is not None and module in self.permanent and not self.outside(item):
            self.unmarked[module].append(item.nodeid)

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        # An xfail ran, and its report says skipped.
        self._skipped |= report.skipped and not hasattr(report, "wasxfail")

    def pytest_deselected(self, items: Sequence[pytest.Item]) -> None:
        # [LAW:dataflow-not-control-flow] what the hook carries decides, not that it fired: a run that deselects nothing may say so.
        self._deselected |= bool(items)

    def pytest_sessionfinish(self, session: pytest.Session) -> None:
        present = {path.relative_to(self.tests).as_posix() for path in self.tests.rglob("*.py")}
        self.verdict = verdict(
            present=present,
            # The scan reads the whole of tests/, whatever this run ran.
            scanned=offenders(self.tests, (*CLOCK_TESTS, Path(__file__).name)),
            seen=self.seen,
            held=self.held,
            unmarked=self.unmarked,
            ran=coverage(
                passed=session.exitstatus == pytest.ExitCode.OK,
                skipped=self._skipped,
                deselected=self._deselected,
                unran=len({module for module in present if Path(module).name.startswith("test_")} - self._ran),
            ),
        )
        # Only a run that would pass fails for the watch: an interrupted or empty one keeps its own status.
        if self.verdict.fails() and session.exitstatus == pytest.ExitCode.OK:
            session.exitstatus = pytest.ExitCode.TESTS_FAILED

    def pytest_terminal_summary(self, terminalreporter: pytest.TerminalReporter) -> None:
        _section(
            terminalreporter,
            "reached the machine's time beyond what TO_MOVE or PERMANENT hold",
            _reaches(self.verdict.unheld),
        )
        _section(
            terminalreporter,
            "in TO_MOVE or PERMANENT, and no module under tests/ by that name",
            sorted(self.verdict.absent),
        )
        _section(
            terminalreporter,
            "in TO_MOVE or PERMANENT for a reach its source no longer makes",
            _reaches(self.verdict.stale_reaches),
        )
        match self.verdict.stale:
            case Unchecked(why=why):
                # [LAW:no-silent-failure] a run that could not tell says so, so it never reads as one that checked and found none.
                _section(
                    terminalreporter,
                    "not checked: whether each module TO_MOVE or PERMANENT holds for its run's reaches alone still reaches anything",
                    [f"this run could not tell: {'; '.join(why)}"],
                    red=False,
                )
            case Checked(stale=stale):
                _section(
                    terminalreporter,
                    "checked by the whole suite's run: each module TO_MOVE or PERMANENT holds for its run's reaches alone that it saw reach nothing",
                    sorted(stale) or ["none"],
                    red=bool(stale),
                )
        _section(
            terminalreporter,
            "in PERMANENT, not marked outside",
            [
                line
                for module, tests in sorted(self.verdict.unmarked.items())
                for line in (f"{module}, held for good: {self.permanent[module].why}", *tests)
            ],
        )
        _section(
            terminalreporter,
            "reached as no test's own work, outside what the watch proves",
            _reaches(self.unowned),
            red=False,
        )


def _reaches(found: Mapping[str, AbstractSet[str]]) -> list[str]:
    """A line for each module, or place in the run, with the facilities found for it."""
    return [f"{where}: {sorted(facilities)}" for where, facilities in sorted(found.items())]


def _section(reporter: pytest.TerminalReporter, heading: str, lines: Sequence[str], *, red: bool = True) -> None:
    """A section of the watch's summary, there when it has a line to say."""
    if lines:
        reporter.section(f"{heading} (tests/clockwatch.py)", red=red)
        reporter.line("\n".join(lines))


@dataclass(frozen=True)
class Whole:
    """A run of the whole suite that passed, every test module run with no test in it skipped or deselected: it sees every
    run's reaches."""


@dataclass(frozen=True)
class Checked:
    """A run that could tell, as it ran the whole suite and passed: each module held for its run's reaches alone that it saw
    reach nothing."""

    stale: AbstractSet[str]

    def fails(self) -> bool:
        return bool(self.stale)


@dataclass(frozen=True)
class Unchecked:
    """A run that could not tell whether a module held for its run's reaches alone still reaches anything, with each reason:
    it sees only the reaches of the tests it ran through."""

    why: tuple[str, ...]

    def fails(self) -> bool:
        return False


def coverage(*, passed: bool, skipped: bool, deselected: bool, unran: int) -> Whole | Unchecked:
    """How much of the suite a run saw: the whole of it, or not, with each reason it cannot tell whether a module held for
    its run's reaches alone still reaches anything."""
    # [LAW:dataflow-not-control-flow] each fact that keeps a run from telling is a row, read alike.
    why = tuple(
        reason
        for reason, holds in (
            ("it did not pass", not passed),
            ("a test was skipped", skipped),
            ("tests were deselected", deselected),
            (f"{unran} test modules did not run", unran > 0),
        )
        if holds
    )
    return Unchecked(why) if why else Whole()


@dataclass(frozen=True)
class Verdict:
    """What a run's watch finds wrong with TO_MOVE and PERMANENT.

    [LAW:types-are-the-program] each fact in its own shape: each module with what it reached beyond its entry, each entry
    whose module is gone, each module with what its entry holds that its source no longer reaches, whether the run could
    tell which modules held for their run's reaches alone reached nothing, and each module held for good with its tests
    the unit layer would run."""

    unheld: Mapping[str, AbstractSet[str]]
    absent: AbstractSet[str]
    stale_reaches: Mapping[str, AbstractSet[str]]
    stale: Checked | Unchecked
    unmarked: Mapping[str, Sequence[str]]

    def fails(self) -> bool:
        """[LAW:single-enforcer] whether the run fails for the watch."""
        return bool(self.unheld or self.absent or self.stale_reaches or self.unmarked) or self.stale.fails()


def verdict(
    *,
    present: AbstractSet[str],
    scanned: Mapping[str, AbstractSet[str]],
    seen: Mapping[str, AbstractSet[str]],
    held: Mapping[str, AbstractSet[str]],
    unmarked: Mapping[str, Sequence[str]],
    ran: Whole | Unchecked,
) -> Verdict:
    """The verdict on what the code scan read each module `present` under tests/ reach, and what the run saw each module's
    tests' own work reach, against the facilities each `held` module's source is held to, as the module's docstring says."""
    nothing: AbstractSet[str] = frozenset()
    charged = scanned.keys() | seen.keys()

    def beyond(module: str) -> AbstractSet[str]:
        source = scanned.get(module, nothing) - held.get(module, nothing)
        return source | (nothing if module in held else seen.get(module, nothing))

    # [LAW:one-source-of-truth] a gone module is a fact of the tree, the same on every run, as the scan's reads are.
    kept = {module: reaches for module, reaches in held.items() if module in present}
    match ran:
        case Whole():
            stale: Checked | Unchecked = Checked(
                frozenset(module for module, reaches in kept.items() if not reaches and module not in charged)
            )
        case Unchecked():
            stale = ran
    return Verdict(
        unheld={module: found for module in charged if (found := beyond(module))},
        absent=frozenset(held.keys() - present),
        stale_reaches={
            module: gone for module, reaches in kept.items() if (gone := reaches - scanned.get(module, nothing))
        },
        stale=stale,
        unmarked=unmarked,
    )


def register(
    config: pytest.Config,
    to_move: Mapping[str, AbstractSet[str]],
    permanent: Mapping[str, Permanent],
    outside: Callable[[pytest.Item], bool],
) -> None:
    """The watch on this run, holding the modules `to_move` and the ones `permanent` holds for good, each to what its source
    reaches, whose tests must each be one `outside` says needs the outside."""
    patch = pytest.MonkeyPatch()
    config.add_cleanup(patch.undo)
    watch = Watch((config.rootpath / "tests").resolve(), patch, to_move, permanent, outside)
    watch.install()
    config.pluginmanager.register(watch, "clockwatch")
