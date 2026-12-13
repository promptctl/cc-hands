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

Outside both, nothing is charged and nothing is proven: a library's read of the clock, a wait `WAITS` does not name, the
hooks around a test's phases, a package's or the session's fixture, collection, and a thread's work, which starts in a
context of its own.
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
# each moves onto a VirtualClock it advances. Which facilities a module reaches is not recorded: a library reaches some
# only on a race, as subprocess's communicate sleeps only while its child still runs, and a module is moved whole or not
# at all.
TO_MOVE = frozenset({
    "conftest.py",
    "fixtures/standin_daemon.py",
    "fixtures/watched_run.py",
    "test_answer_permission.py",
    "test_asides.py",
    "test_atdesk.py",
    "test_attention.py",
    "test_audit.py",
    "test_backlogpage.py",
    "test_brain.py",
    "test_brain_turns.py",
    "test_brainpage.py",
    "test_catch_up.py",
    "test_child.py",
    "test_clipowner.py",
    "test_command_event.py",
    "test_command_imports.py",
    "test_conversation.py",
    "test_conversationpage.py",
    "test_cues.py",
    "test_daemon_config.py",
    "test_delta.py",
    "test_devices.py",
    "test_display.py",
    "test_echoscore.py",
    "test_filing.py",
    "test_focus.py",
    "test_front.py",
    "test_gallerypage.py",
    "test_hermetic.py",
    "test_input_tools.py",
    "test_library.py",
    "test_liveness.py",
    "test_microphone.py",
    "test_naming.py",
    "test_narrator.py",
    "test_npm_registry.py",
    "test_occurrences.py",
    "test_offline.py",
    "test_otlp.py",
    "test_own_model.py",
    "test_patience.py",
    "test_phone.py",
    "test_phone_listening.py",
    "test_phonepage.py",
    "test_phonewake.py",
    "test_pinned.py",
    "test_pinnedfile_served.py",
    "test_playback.py",
    "test_progress.py",
    "test_proxy.py",
    "test_read_session.py",
    "test_readiness.py",
    "test_recall.py",
    "test_recorded_turns.py",
    "test_recorder.py",
    "test_refocus.py",
    "test_render.py",
    "test_restart.py",
    "test_sentences.py",
    "test_pushtotalk.py",
    "test_smoke.py",
    "test_spoken.py",
    "test_spotify.py",
    "test_stage.py",
    "test_start.py",
    "test_startsession.py",
    "test_status.py",
    "test_steps.py",
    "test_streaming.py",
    "test_subagents.py",
    "test_summary_store.py",
    "test_system.py",
    "test_tail.py",
    "test_talking_over.py",
    "test_tool_runs.py",
    "test_transcript.py",
    "test_transcription_weights.py",
    "test_typing.py",
    "test_update.py",
    "test_usage.py",
    "test_utterance.py",
    "test_vocabulary.py",
    "test_voice_turns.py",
    "test_voiceprints.py",
    "test_voices.py",
    "test_wake.py",
    "test_watchdog.py",
    "test_whisper.py",
    "test_wide.py",
    "test_wrapper.py",
})  # fmt: skip

REAL_CLAUDE_CODE = "it runs a real Claude Code, and nothing tells it when Claude Code has done what it waits on"
REAL_CHROME = (
    "its verdict waits on a real Chrome drawing the pages on the machine's time, as the routes behind them run on it"
)
PYTEST_TIMEOUT = "it bounds each test's work by pytest-timeout's timer, which runs on the machine's time, and says by the same clock how long the work ran"
REAL_WHISPER = (
    "numba compiles the real Whisper's word timing as the model loads, and times each compile by the machine's clock"
)

# [LAW:no-ambient-temporal-coupling] exception: test modules that test hands against a real party that runs on the
# machine's time, and the modules the suite reaches one through, each with why a clock the test advances cannot stand in
# for it. They are never moved, and a run that collects a test of one not marked outside fails: the unit layer would run it,
# off the watch.
PERMANENT = {
    "drain.py": PYTEST_TIMEOUT,
    "test_timeouts_contract_spawned.py": "it runs suites in a process of their own under pytest-timeout, whose timer only the machine's time fires",
    "timeouts.py": PYTEST_TIMEOUT,
    "fixtures/brain_dies.py": "it starts a real brain, on the machine's clock its processes run on, as a hands killed outright, and only its lifeline's read, ended as the real terminal hands held closes, ends what it started",
    "fixtures/lifeline_dies.py": "it arms a real lifeline, waiting on the machine's clock for the real shell to say its trap is set, as a hands that dies before it asks tmux for the session, and only the lifeline's read, ended as the real terminal hands held closes, takes the claim",
    "test_children_contract_spawned.py": "its programs the OS runs, and SpawnedChildren kills at their limit, on the machine's time",
    "fetches.py": "it fetches the files the suite runs on from the network before any test, and says how long each took by the machine's clock",
    "pagefixtures.py": REAL_CHROME,
    "pinnedbrain.py": REAL_CLAUDE_CODE,
    "test_deskdriver_models.py": "Smart Turn's own code reads the machine's time as it takes audio",
    "test_native_call.py": "the real aiortc peers exchange ICE, DTLS and RTP on the event loop on the machine clock",
    "test_hostlink.py": "aiohttp pings each end of a host's websocket, and finds a silent one dead, on the loop's time, the machine's",
    "test_launchservices_lsappinfo.py": "it reads the app in front from the real lsappinfo, a child that runs in real time, so only the machine's time ends its limit on one that hangs",
    "test_pages.py": REAL_CHROME,
    "test_phonewakepage.py": REAL_CHROME,
    "test_pinned_brain.py": REAL_CLAUDE_CODE,
    "test_proxy_connect.py": "its clients verify the certificate the proxy's authority signs against the machine's own time, so the authority is made on it",
    "test_pseudoterminals_contract_spawned.py": "its programs run on real terminals, and SpawnedChildren stops one within its grace, on the machine's time",
    "test_session_contract_pinned.py": "it shows a real Claude Code waits on an end's reply by holding the reply for seconds of the machine's time, the time Claude Code waits on",
    "test_terminal_contract_pinned.py": REAL_CLAUDE_CODE,
    "test_terminals_contract_tmux.py": "its tmux server and programs say only by what they leave that they are up",
    "test_timeouts_session.py": "it holds the suite's bound to a pytest run in a process of its own, whose test pytest-timeout's timer ends on the machine's time",
    "test_whisper_recorded.py": REAL_WHISPER,
    "test_whisper_takes.py": REAL_WHISPER,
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
        to_move: frozenset[str],
        permanent: Mapping[str, str],
        outside: Callable[[pytest.Item], bool],
    ) -> None:
        self.tests = tests
        # Every module that may reach the machine's time, held to move or for good: a run that sees any other reach it fails.
        self.held = to_move.union(permanent)
        self.permanent = permanent
        self.outside = outside
        # Each module held for good with the tests collected from it that are not marked outside, which the unit layer runs.
        self.unmarked: defaultdict[str, list[str]] = defaultdict(list)
        self._patch = patch
        self.record: defaultdict[str, set[str]] = defaultdict(set)
        # [LAW:nothing-unseen] what was reached as no test's own work, by where the run was: outside what the watch proves,
        # and named for it.
        self.unowned: defaultdict[str, set[str]] = defaultdict(set)
        self.new: dict[str, set[str]] = {}
        self.stale: set[str] = set()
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
                    self.record[module].add(facility)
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
        # The whole suite ran when every test module did, each test in it neither skipped nor deselected.
        modules = {path.relative_to(self.tests).as_posix() for path in self.tests.rglob("test_*.py")}
        whole = session.exitstatus == 0 and not self._skipped and not self._deselected and modules <= self._ran
        for module, found in offenders(self.tests, (*CLOCK_TESTS, Path(__file__).name)).items():
            self.record[module] |= found
        self.new, self.stale = verdict(self.record, self.held, whole)
        # Only a run that would pass fails for the watch: an interrupted or empty one keeps its own status.
        if (self.new or self.stale or self.unmarked) and session.exitstatus == pytest.ExitCode.OK:
            session.exitstatus = pytest.ExitCode.TESTS_FAILED

    def pytest_terminal_summary(self, terminalreporter: pytest.TerminalReporter) -> None:
        if self.new:
            terminalreporter.section(
                "reached the machine's time, in neither TO_MOVE nor PERMANENT (tests/clockwatch.py)", red=True
            )
            for module, facilities in sorted(self.new.items()):
                terminalreporter.line(f"{module}: {sorted(facilities)}")
        if self.stale:
            terminalreporter.section(
                "in TO_MOVE or PERMANENT, reached nothing the watch sees of the machine's time (tests/clockwatch.py)",
                red=True,
            )
            terminalreporter.line(", ".join(sorted(self.stale)))
        if self.unmarked:
            terminalreporter.section("in PERMANENT, not marked outside (tests/clockwatch.py)", red=True)
            for module, tests in sorted(self.unmarked.items()):
                terminalreporter.line(f"{module}, held for good: {self.permanent[module]}")
                terminalreporter.line("\n".join(tests))
        if self.unowned:
            terminalreporter.section(
                "reached as no test's own work, outside what the watch proves (tests/clockwatch.py)"
            )
            for where, facilities in sorted(self.unowned.items()):
                terminalreporter.line(f"{where}: {sorted(facilities)}")


def verdict(record: dict[str, set[str]], held: frozenset[str], whole: bool) -> tuple[dict[str, set[str]], set[str]]:
    """Each module a run saw reach the machine's time that is not `held`, with what it reached, and, from a run of the
    whole suite, each held that never did. A part of the suite sees only its part's reaches, so only the whole
    can prove an entry stale."""
    return {module: found for module, found in record.items() if module not in held}, set(
        held - record.keys()
    ) if whole else set()


def register(
    config: pytest.Config, to_move: frozenset[str], permanent: Mapping[str, str], outside: Callable[[pytest.Item], bool]
) -> None:
    """The watch on this run, holding the modules `to_move` and the ones `permanent` holds for good, whose tests must each be
    one `outside` says needs the outside."""
    if both := sorted(to_move & permanent.keys()):
        raise pytest.UsageError(f"held both to move and for good (tests/clockwatch.py): {both}")
    patch = pytest.MonkeyPatch()
    config.add_cleanup(patch.undo)
    watch = Watch((config.rootpath / "tests").resolve(), patch, to_move, permanent, outside)
    watch.install()
    config.pluginmanager.register(watch, "clockwatch")
