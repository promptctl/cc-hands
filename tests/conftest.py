"""Fixtures more than one test module needs."""

import argparse
import asyncio
import gc
import json
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import weakref
from collections.abc import AsyncGenerator, Awaitable, Callable, Generator, Iterable, Iterator, Mapping, Sequence
from contextlib import AbstractAsyncContextManager, ExitStack, aclosing, asynccontextmanager, contextmanager, suppress
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from functools import partial
from importlib.metadata import metadata
from pathlib import Path
from types import SimpleNamespace
from typing import cast, override

import clockwatch
import drain
import huggingface_hub.constants
import mlx.core as mx
import mlx_whisper
import nltk
import offline
import pytest
import recordings
import shards
import timeouts
from caches import CLAUDE_CODE, DTLN_AEC, NLTK_DATA, ONNXRUNTIME_WEB, WAKE_WORD
from claudelogin import auth_status
from doorbell import Doorbell, Watch
from fetches import EVERY, NAMED, Fetches, fetched_apart, groups
from fixtures import pins
from fixtures.fakemachine import UNMANAGED
from listening import begun, tapped
from loguru import logger
from outside_jobs import OUTSIDE_TESTS, ends, given
from packaging.specifiers import SpecifierSet
from pipecat.audio.turn.smart_turn import base_smart_turn
from pipecat.audio.vad.vad_analyzer import VADState
from pipecat.frames.frames import ErrorFrame, Frame
from pipecat.observers.base_observer import BaseObserver
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.workers.runner import WorkerRunner
from sentences import PUNKT_TAB

from hands.brain import pinned
from hands.brain.process import BrainStart
from hands.clock import SYSTEM, Clock
from hands.core.front import FrontUnread, InFront
from hands.daemon import cli, watchdog
from hands.sessions.audit import Entry, Logged, Record, SettingsEdited, Severity, logged_to
from hands.sessions.child import ChildrenOn, SpawnedChildren
from hands.sessions.delta import BASELINING, PATIENCE, Deltas
from hands.sessions.home import Home
from hands.sessions.pseudoterminal import SpawnedPseudoterminals
from hands.sessions.registry import Sessions, untyped
from hands.sessions.registry import unread as reads_no_panes
from hands.sessions.wide import Fact, WideEvent
from hands.sessions.wrapper import PACKAGED
from hands.virtualclock import VirtualClock
from hands.voice import dtln, hub, memory, mlxthread, streaming, transcription
from hands.voice.deskdriver import WakeWordDetector
from hands.voice.floorcontrol import FloorControl, Gate, GatedAudio, GateWritten
from hands.voice.hub import Group
from hands.voice.mlxthread import OnMLX
from hands.voice.turnlife import TurnDetector, TurnMetrics, Verdict

# The phone's pages' fixtures (tests/pagefixtures.py), found by every test module by their names.
pytest_plugins = ["pagefixtures"]


def in_ci[R: pytest.TestReport | pytest.CollectReport](report: R) -> R:
    """A skip in CI as a failure, with the skip's own reason: CI provisions every tool and machine a test needs, so a skip
    there is one of them gone missing. An expected failure is not a skip."""
    # [LAW:no-silent-failure] a runner image that drops jq would otherwise pass the run with the tests that needed it
    # never run, and nothing in the log but a count.
    if os.environ.get("CI") == "true" and report.skipped and not hasattr(report, "wasxfail"):
        assert isinstance(report.longrepr, tuple), report.longrepr
        report.outcome = "failed"
        report.longrepr = f"{report.longrepr[2]}, in CI, where every test runs"
    return report


@dataclass(frozen=True)
class Layer:
    """[LAW:one-source-of-truth] a layer a run can take (`--layer`), all a run's policy reads of it: whether it takes the tests
    marked `outside` or the others, whether it runs under the unit layer's hold (tests/offline.py), and the cost file that
    prices its tests for a shard, which a layer whose tests no file prices has none of."""

    name: str
    outside: bool
    held: bool
    costs: Path | None

    @property
    def audit(self) -> bool:
        """Whether the layer audits the marks: it holds the tests marked `outside`, so each is an expected failure the hold
        must refuse."""
        return self.outside and self.held


# `unit` runs the tests that do not say they need the outside, and `audit` the ones that do, each under the unit layer's hold;
# `outside` runs the ones that do, held to nothing, as CI's outside jobs do.
LAYERS = {
    layer.name: layer
    for layer in (
        Layer("unit", outside=False, held=True, costs=shards.COSTS),
        Layer("audit", outside=True, held=True, costs=None),
        Layer("outside", outside=True, held=False, costs=shards.OUTSIDE_COSTS),
    )
}


def layer_named(text: str) -> Layer:
    """A `--layer` value: one of LAYERS by its name."""
    if (layer := LAYERS.get(text)) is None:
        raise argparse.ArgumentTypeError(f"--layer is {', '.join(LAYERS)}, not {text!r}")
    return layer


# What a test is given in an audit run: a refusal does not wake a test waiting on what it asked for, so a timeout there is
# the refusal's outcome, not the 120 s of a test that is let run.
AUDIT_TIMEOUT = 10.0
REFUSED = "the unit layer holds a test to nothing outside the process (tests/unit.sb): mark it @pytest.mark.outside if it is about a process, a socket or the models"


def layer_of(config: pytest.Config) -> Layer | None:
    """The run's layer; None for a run given none, which takes every test, held to nothing."""
    # (pytest types an option's value as Any: --layer parses to a Layer)
    return cast(Layer | None, config.getoption("layer", None))


def weights_told(config: pytest.Config) -> frozenset[Group] | None:
    """The groups of weights the run was told its tests load; None for a run told none."""
    # (pytest types an option's value as Any: --weights parses to a set of groups)
    return cast(frozenset[Group] | None, config.getoption("weights", None))


def held(config: pytest.Config) -> bool:
    """Whether the run is in a layer's hold (tests/offline.py)."""
    return (layer := layer_of(config)) is not None and layer.held


def fetched_weights(layer: Layer | None, told: frozenset[Group] | None) -> frozenset[Group] | None:
    """[LAW:single-enforcer] the groups of weights a run fetches (Fetches.weights): None for a held run, which reads none;
    every group for a run not told which its tests load, as a developer's whole run is; the ones told for any other.
    [LAW:no-silent-failure] a held run told its weights is refused: it would take the tests that load them and fetch none."""
    if layer is not None and layer.held:
        if told is not None:
            raise pytest.UsageError(
                f"--weights names the weights a run fetches for the tests it takes, and the {layer.name} layer's hold reads none: give it to --layer=outside, or to a run of no layer"
            )
        return None
    return EVERY if told is None else told


def weights_of(item: pytest.Item) -> frozenset[Group]:
    """[LAW:one-source-of-truth] the groups of weights (hands/voice/hub.py) a test loads, by its `weights` marks, the one
    statement of them: none for a test with no mark. A mark naming a group there is not stops the run, naming the test."""
    # (pytest types a mark's arguments as Any)
    marked = [str(name) for marker in item.iter_markers("weights") for name in cast(tuple[object, ...], marker.args)]
    if unknown := sorted(name for name in marked if name not in NAMED):
        raise pytest.UsageError(
            f"{item.nodeid} is marked to load the weights {unknown}, and the groups are {', '.join(NAMED)}"
        )
    return frozenset(NAMED[name] for name in marked)


CALLED = pytest.StashKey[pytest.TestReport]()


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--layer",
        type=layer_named,
        default=None,
        metavar="|".join(LAYERS),
        help="the tests a run takes: `unit` those not marked outside, `audit` those that are, each expected to be refused by the unit layer's hold (tests/offline.py), and `outside` those that are, held to nothing",
    )
    parser.addoption(
        "--weights",
        type=groups,
        default=None,
        metavar="GROUPS",
        help="the groups of weights (hands/voice/hub.py) the run fetches, comma-separated, and the only ones its tests load: the tests marked with exactly these run (`none`, those that load none); without it the run fetches every group and takes the tests it is given",
    )
    parser.addoption(
        "--shard",
        type=shards.Shard.parse,
        default=shards.WHOLE,
        metavar="K/N",
        help="run the Kth of N shards of the tests this run would run (tests/shards.py): CI's jobs each run one, and the N of them are the whole",
    )
    parser.addoption(
        "--record-decodes",
        action="store_true",
        help="make the recordings (tests/recordings.py): run only the tests heard through `pair_session`, each on the real pair, and write the recording of each run of one that passes",
    )
    parser.addoption(
        "--job-started",
        type=float,
        default=None,
        metavar="SECONDS",
        help="the moment, in seconds since the epoch, an outside job's first step ran (outside.yml): the run's session ends where the job's limit leaves it (tests/outside_jobs.py `ends`)",
    )


# pytest takes a module's hooks from its names that begin `pytest_`, and the spec names which hook this one is.
@pytest.hookimpl(tryfirst=True, specname="pytest_configure")
def pytest_configure_ending_the_session(config: pytest.Config) -> None:
    """[LAW:one-source-of-truth] an outside job's session ends where its limit leaves it (tests/outside_jobs.py `ends`), however
    long the job took to reach it: the seconds left are pytest-timeout's `--session-timeout`, set before it reads the option
    as it is configured, so pytest-timeout, tests/timeouts.py and a quarantined test's ceiling all read the one bound.

    [LAW:no-silent-failure] a run told both, or whose job's time ran out before the session began, stops before any test."""
    # (pytest types an option's value as Any: --job-started parses to a float)
    started = cast(float | None, config.getoption("job_started"))
    if started is None:
        return
    if config.getoption("session_timeout") is not None:
        raise pytest.UsageError(
            "--job-started ends the session where the job's limit leaves it: give it no --session-timeout"
        )
    if (left := ends(started) - time.time()) <= 0:
        raise pytest.UsageError(
            f"the job's session was to end {-left:.1f} s before it began: the job spent all its limit leaves before it"
        )
    config.option.session_timeout = left


def refused[R: pytest.TestReport](report: R, layer: Layer | None) -> R:
    """[LAW:nothing-unseen] a test the unit layer's hold refused says what the layer is, beside the OS's own refusal, so
    its author knows the mark that moves it out and why: a test of a held layer that takes the unmarked ones."""
    if (
        layer is not None
        and layer.held
        and not layer.outside
        and report.failed
        and "Operation not permitted" in str(report.longrepr)
    ):
        report.sections.append(("the unit layer", REFUSED))
    return report


# [LAW:single-enforcer] every skip is reported by one of these two: a test's, from its marks or its body, and a module's,
# skipped as it is collected.
@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item: pytest.Item) -> Generator[None, pytest.TestReport, pytest.TestReport]:
    report = refused(in_ci((yield)), layer_of(item.config))
    # What a fixture's teardown can ask of the test it served: whether it passed.
    if report.when == "call":
        item.stash[CALLED] = report
    return report


# A quarantine may end no more than this many days after the day it is written.
QUARANTINE_DAYS = 7


def utc_today() -> date:
    """The machine's date, the one place the quarantine rule reads it; test_quarantine sets it."""
    return SYSTEM.wall().date()


@dataclass(frozen=True)
class Quarantine:
    """One quarantine on a test: the ticket that will fix or delete it, and the day its week ends."""

    ticket: str
    until: date

    def __str__(self) -> str:
        return f"{self.ticket} until {self.until}"


@dataclass(frozen=True)
class Refusal:
    """A quarantine marker the run stops on, as the line the stop prints for it."""

    line: str


def iso_day(until: str) -> date | None:
    """`until` as a date if it is the one spelling the doc gives, `YYYY-MM-DD`: `fromisoformat` also reads 20261119 and
    2026-W47-4."""
    try:
        return date.fromisoformat(until) if re.fullmatch(r"\d{4}-\d{2}-\d{2}", until) else None
    except ValueError:  # 2026-02-30 has the spelling and is no day.
        return None


def quarantine(item: pytest.Item, marker: pytest.Mark, today: date) -> Quarantine | Refusal:
    """[LAW:parse-dont-validate] one quarantine marker on `item`, read against today: a quarantine inside its week, or the
    refusal the run stops on. A marker that is not exactly a ticket and a date is refused, since a quarantine nobody can
    close or date is not one, and so is one past its week or ending more than QUARANTINE_DAYS from today."""
    ticket, until = (marker.args[0] if len(marker.args) == 1 else None), marker.kwargs.get("until")
    # [LAW:no-silent-failure] a spelling the rule would silently ignore, as a keyword it does not read, is refused.
    if not (isinstance(ticket, str) and ticket and isinstance(until, str) and set(marker.kwargs) == {"until"}):
        return Refusal(
            f'{item.nodeid} is quarantined without its ticket and its date: quarantined("<ticket id>", until="YYYY-MM-DD")'
        )
    if (day := iso_day(until)) is None:
        return Refusal(f'{item.nodeid} is quarantined until "{until}", which is not a date: until="YYYY-MM-DD"')
    held = Quarantine(ticket, day)
    if day < today:
        return Refusal(f"{item.nodeid} was quarantined by {held}, and that week is past: fix the test or delete it")
    if day > today + timedelta(days=QUARANTINE_DAYS):
        return Refusal(f"{item.nodeid} is quarantined by {held}, more than {QUARANTINE_DAYS} days from {today}")
    return held


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """[LAW:single-enforcer] the one owner of a quarantined test's rule in a run: pytest's own expected failure, so the test
    runs and reports, a failure in setup, call or teardown leaves the run green, and the summary below prints it. Each
    marker is read from pytest's own lookup, nearest first, so a marker on a module, a class, or a parametrized test is
    read as one on a function is, and one nearer does not hide the others. [LAW:nothing-unseen] Any refusal stops the run
    before any test, and the one stop names every refusal, so a day when several quarantines end shows them all at once.
    It is the repository's state and not a test's: a quarantine cannot be left to rot or written for longer than its week.
    Today is the machine's date, in UTC.

    In a run whose session its job's plan bounds, a quarantined test is held to the seconds the plan gave it
    (tests/outside_jobs.py `given`): its flake may fail it, as the quarantine lets it, but not by taking the time of the tests after it,
    which the session's end would fail in its place."""
    today = utc_today()
    stops: list[Refusal] = []
    costs = priced(config)
    for item in items:
        read = [quarantine(item, marker, today) for marker in item.iter_markers("quarantined")]
        stops += [each for each in read if isinstance(each, Refusal)]
        if kept := [each for each in read if isinstance(each, Quarantine)]:
            item.add_marker(pytest.mark.xfail(reason="quarantined by " + ", ".join(map(str, kept)), strict=False))
            if costs is not None:
                item.stash[timeouts.CEILING] = given(costs, item.nodeid)
    if stops:
        # pytest prints each argument of a UsageError as its own ERROR line.
        raise pytest.UsageError(*(stop.line for stop in stops))
    # [LAW:one-source-of-truth] the outside tests collected, whichever layer takes them: outside.yml's jobs are planned from them
    # (tests/outside_jobs.py), in the run that cannot take them.
    config.stash[OUTSIDE_TESTS] = {item.nodeid: weights_of(item) for item in items if needs_the_outside(item)}
    if (layer := layer_of(config)) is not None:
        layered(config, items, layer)
    if (weights := weights_told(config)) is not None:
        weighed(config, items, weights)
    if recording(config):
        making_recordings(config, items)


def priced(config: pytest.Config) -> shards.Costs | None:
    """What the run's tests are priced at, where the run's session is bounded by those prices, as an outside job's is
    (tests/outside_jobs.py): None for a run whose session nothing bounds (`--session-timeout`, or the `--job-started` that
    sets it), or of a layer whose tests no file prices."""
    layer = layer_of(config)
    # (pytest types an option's value as Any: --session-timeout parses to a float)
    bounded = cast(float | None, config.getoption("session_timeout", None))
    if not bounded or layer is None or layer.costs is None:
        return None
    return shards.Costs.load(layer.costs)


def making_recordings(config: pytest.Config, items: list[pytest.Item]) -> None:
    """[LAW:single-enforcer] the one owner of which tests a run that makes the recordings takes: each heard through
    `pair_session`, which that run gives the real pair."""
    making = [item for item in items if isinstance(item, pytest.Function) and "pair_session" in item.fixturenames]
    config.hook.pytest_deselected(items=[item for item in items if item not in making])
    items[:] = making


def weighed(config: pytest.Config, items: list[pytest.Item], weights: frozenset[Group]) -> None:
    """[LAW:single-enforcer] the one owner of which tests a `--weights` run takes: the ones that load exactly these groups,
    which the run fetches and nothing else."""
    config.hook.pytest_deselected(items=[item for item in items if weights_of(item) != weights])
    items[:] = [item for item in items if weights_of(item) == weights]


def needs_the_outside(item: pytest.Item) -> bool:
    """Whether a mark on `item` or on its module says it needs the outside."""
    return item.get_closest_marker("outside") is not None


def layered(config: pytest.Config, items: list[pytest.Item], layer: Layer) -> None:
    """[LAW:single-enforcer] the one owner of which tests a layer run takes: the unit layer's, the tests no mark says need
    the outside; the outside layer's, the ones that do; an audit's, the same, each an expected failure that must fail, since
    a marked test the hold refuses nothing for does not need its mark."""
    outside = [item for item in items if needs_the_outside(item)]
    inside = [item for item in items if not needs_the_outside(item)]
    kept, dropped = (outside, inside) if layer.outside else (inside, outside)
    config.hook.pytest_deselected(items=dropped)
    items[:] = kept
    if layer.audit:
        for item in kept:
            # First, since pytest reads the first xfail on a test: a quarantine's non-strict one would let a mark nothing refuses pass.
            item.add_marker(
                pytest.mark.xfail(
                    reason="marked outside, and nothing the hold refuses stopped it: drop the mark", strict=True
                ),
                append=False,
            )


def pytest_terminal_summary(terminalreporter: pytest.TerminalReporter) -> None:
    """[LAW:nothing-unseen] what a quarantined test said as it failed, which an expected failure's line does not carry: CI
    keeps no report log, and a flake's cause is found only from the text it left."""
    for report in terminalreporter.stats.get("xfailed", []):
        terminalreporter.section(f"quarantined failure: {report.nodeid}", sep="-")
        terminalreporter.line(str(report.longrepr))


@pytest.hookimpl(wrapper=True)
def pytest_make_collect_report() -> Generator[None, pytest.CollectReport, pytest.CollectReport]:
    return in_ci((yield))


def events(recorded: Sequence[Entry], name: str) -> list[WideEvent]:
    """The wide events named `name`, in the order they were emitted."""
    return [entry for entry in recorded if isinstance(entry, WideEvent) and entry.event == name]


class Contended:
    """A lock that signals contention: it sets `waited` when an acquirer has to wait, so a test can force one thread's
    step to wait on another's."""

    def __init__(self, waited: threading.Event) -> None:
        self._lock = threading.Lock()
        self._waited = waited

    def __enter__(self) -> None:
        if not self._lock.acquire(blocking=False):
            self._waited.set()
            self._lock.acquire()

    def __exit__(self, *_: object) -> None:
        self._lock.release()


def captured_under(received: Iterable[GateWritten | GatedAudio]) -> list[tuple[Gate, GatedAudio]]:
    """Each audio frame the pipeline received, with the gate it was captured under: the last gate written ahead of it, or
    the gate every run starts at."""
    gate, frames = Gate(), list[tuple[Gate, GatedAudio]]()
    for each in received:
        match each:
            case GateWritten(gate=written):
                gate = written
            case GatedAudio():
                frames.append((gate, each))
    return frames


@asynccontextmanager
async def consuming(
    floor_control: FloorControl, take: Callable[[GateWritten | GatedAudio], Awaitable[object]]
) -> AsyncGenerator[None]:
    """The pipeline's input from `floor_control`, from its first write on, each gate write and each frame, handed to `take` in order
    as the gated microphone's forwarding task hands it on, while the block runs: to a queue a test reads, or to a pipeline."""

    async def consumed() -> None:
        async with aclosing(floor_control.frames()) as frames:
            async for item in frames:
                await take(item)

    task = asyncio.create_task(consumed())
    try:
        yield
    finally:
        task.cancel()
        # [LAW:no-silent-failure] what `take` raised fails the test; only the cancel that ends it is suppressed.
        with suppress(asyncio.CancelledError):
            await task


@pytest.fixture
def errors(request: pytest.FixtureRequest) -> Iterator[list[str]]:
    """[LAW:no-silent-failure] every error hands logs while a test that uses it runs: one the test does not take (`taken`)
    fails it, so work that broke where the test did not look is never a pass. A module uses it for each of its tests by
    `pytestmark`, which sets it up before the test's own fixtures, so it hears what their teardowns log too; an autouse
    fixture's is set up before it, and its teardown is not heard."""
    said: list[str] = []
    sink = logger.add(lambda message: said.append(message.record["message"]), level="ERROR", filter="hands")
    try:
        yield said
        # [LAW:no-ambient-temporal-coupling] what the test's work comes to is heard once that work has ended: the work it
        # left on the serial threads, drained here, before the verdict (tests/drain.py). pytest types `node` as unknown on
        # a fixture request, whatever the fixture's scope.
        drain.drain(cast(pytest.Item, request.node))
        assert said == [], f"logged and never asserted: {said}"
    finally:
        logger.remove(sink)


def beside_the_suite(pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch) -> pytest.Pytester:
    """`pytester`, whose runs in a process of their own import this suite's modules by name, its plugins among them, and
    the modules it makes."""
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(Path(__file__).parent), str(pytester.path)]))
    return pytester


@contextmanager
def logged() -> Generator[list[Entry]]:
    """Every line the daemon's log is given from what is logged while this is open: [LAW:one-source-of-truth] let onto it
    as the daemon lets a line onto its log, by its own filter (`hands.daemon.cli.logging_to`)."""
    lines = list[Entry]()
    sink = logged_to(lines.append, cli.on_terminal)
    try:
        yield lines
    finally:
        logger.remove(sink)


def leveled(lines: Sequence[Entry]) -> list[tuple[Severity, str]]:
    """How bad each line the log was given is, and what it says: [LAW:parse-dont-validate] a line hands logged, or the
    test fails."""
    return [_leveled(line) for line in lines]


def _leveled(line: Entry) -> tuple[Severity, str]:
    match line:
        case Logged(level=level, message=message):
            return level, message
        case _:
            raise AssertionError(f"the log was given {line!r}, not a line hands logged")


def taken(errors: list[str]) -> list[str]:
    """What `errors` holds, taken out of it, for the test to assert."""
    lines = errors[:]
    errors.clear()
    return lines


# [LAW:locality-or-seam] the one place tests build the session registry, so a change to its constructor is one edit here.
# A test passes, by the constructor's own names, what its behavior rests on: the clock it runs on, the audit it reads,
# its typist or sinks. The clock has no default: a test on the machine's clock names SYSTEM, where the clock boundary
# sees it. Left unannotated on purpose: `partial[Sessions]` would stop pyrefly checking those names and types.
# When a membership file a test writes says it was written: after every process a fake table holds started (at 0.0, unless
# its Running says otherwise), so each such process is the one its file names.
FILED_AT = 1000.0

new_sessions = partial(Sessions, record=lambda _: None, typist=untyped, keyboards=reads_no_panes)


def spawned_on(clock: Clock) -> SpawnedChildren:
    """The real SpawnedChildren, which starts processes, for an `outside` test: on the clock the test names, its events let go. A
    test of what hands makes of a run hands its code a FakeChildren (tests/fakechildren.py), and a test about a child's
    event builds its own SpawnedChildren with the emit it reads."""
    return SpawnedChildren(clock, lambda _: None)


def spawned_terminals(clock: Clock) -> SpawnedPseudoterminals:
    """The real SpawnedPseudoterminals, which open terminals and start processes, for an `outside` test, as spawned_on's
    children: a test of what hands makes of a program on a terminal hands its code a FakePseudoterminals
    (tests/fakepseudoterminals.py)."""
    return SpawnedPseudoterminals(spawned_on(clock))


# The brain's start on the real parties, bound as hands.daemon.cli binds it, for an `outside` test: on the clock and
# record the test starts it on.
spawned_brain: BrainStart = cli.brain_start(cli.parties_on(UNMANAGED))


def shell_without_hands_settings() -> dict[str, str]:
    """The environment the tests run in, less any `HANDS_*` the developer's shell exports: the start's preflight refuses
    one, so a test of what a start passes does not take it from the shell."""
    return {name: value for name, value in os.environ.items() if not name.startswith("HANDS_")}


def model_facts(load: WideEvent) -> dict[str, Fact]:
    """A model load's facts of its own: every load says how big the process was as it ended and how much it grew, which
    are taken off here once they are shown to be there (hands.voice.loads)."""
    facts = dict(load.facts)
    assert isinstance(facts.pop("footprint_mb"), float), load.facts
    assert isinstance(facts.pop("process_grew_mb"), float), load.facts
    return facts


# How long a pipeline may take to start before a test fails on it.
STARTUP_SECS = 5.0
# How long a test's wait may look and see nothing move before it fails on a stall.
PATIENCE_SECS = 2.0
# How long a wait sleeps between two looks at what it waits on, while the loop has nothing else to run.
LOOK_SECS = 0.01


class BrokenClock(VirtualClock):
    """A clock whose sleep fails."""

    @override
    def sleep(self, seconds: float) -> asyncio.Future[None]:
        broken: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        broken.set_exception(RuntimeError("no timer"))
        return broken


class RealWall(VirtualClock):
    """Deadlines that pass only when a test moves them, on the machine's wall clock: git and gh stamp what they write
    with the real time, and a delta compares its baselines with those stamps."""

    @override
    def wall(self) -> datetime:
        return SYSTEM.wall()


def patient[D: Deltas](
    kind: type[D],
    record: Record,
    on: ChildrenOn,
    clock: VirtualClock | None = None,
    baselining: float = BASELINING,
    patience: float = PATIENCE,
) -> D:
    """A `kind` of Deltas on a clock that moves only when the test moves it: a test asserts what a baseline or a reading found,
    never whether a loaded machine's git found it in time. No deadline runs down, git's and gh's included, until a test
    spends it; a git that never ends is ended by the suite's timeout. Its git and gh are the children `on` makes, on that
    clock: SpawnedChildren's in an `outside` test, a fake's (fakechildren.Programs) in any other."""
    return kind(
        record=record,
        inherited=os.environ,
        baselining=baselining,
        patience=patience,
        children=on(clock or RealWall(), record),
    )


@pytest.fixture
async def watch(tmp_path: Path) -> AsyncGenerator[Watch]:
    """The kernel's ring for what other processes do beneath `tmp_path`: a test waits on a file a child writes, and is woken
    by the write (tests/doorbell.py)."""
    with Watch(tmp_path) as watched:
        yield watched


async def settled(steps: int = 100) -> None:
    """The loop given `steps` turns, and no time: what a unit on a virtual clock does next without waiting on that clock
    or on a party outside the process it has done by then, so a test can assert what has not happened."""
    for _ in range(steps):
        await asyncio.sleep(0)


async def patiently(done: Callable[[], bool], moved: Callable[[], object]) -> None:
    """Until `done` holds, failing once `moved` has stood still through PATIENCE_SECS of the wait's looking.

    [LAW:no-ambient-temporal-coupling] the patience bounds a stall, not the work queued ahead of what is awaited, so a
    loaded machine that is slow but moving is waited on. It is the time the wait spent looking, LOOK_SECS a look: the
    time between two looks that the loop spent on other work is that work's, however long one step of it holds the loop,
    since a stage that takes a burst of frames in one step moves nothing anyone can see until the step ends.
    [LAW:single-enforcer] a run that never ends, moving or holding the loop, is ended by the suite's timeout."""
    loop = asyncio.get_running_loop()
    patience, seen, still, since = round(PATIENCE_SECS / LOOK_SECS), moved(), 0, loop.time()
    while not done():
        if still == patience:
            # The clock beside the looking tells a loop held by other work from one that sat free.
            stall = TimeoutError(
                f"nothing moved through {PATIENCE_SECS}s of looking, {loop.time() - since:.1f}s on the clock, at {seen!r}, while waiting on {done!r}"
            )
            # [LAW:nothing-unseen] a stall seen only on CI can be read only from its failure: where everything was.
            stall.add_note(timeouts.stalled())
            raise stall
        await asyncio.sleep(LOOK_SECS)
        if (now := moved()) != seen:
            seen, still, since = now, 0, loop.time()
        else:
            still += 1


@pytest.fixture(autouse=True)
def watchdog_past_the_timeout(monkeypatch: pytest.MonkeyPatch, pytestconfig: pytest.Config) -> None:
    """A `hands run` in the test's own process waits on no watchdog of its own: its timer ends the whole process, so a run
    that stalls is failed by pytest-timeout, named, with its stack, and the watchdog ends only one that holds the GIL
    past it. [LAW:single-enforcer] pytest-timeout is the one owner of a test that never finishes."""
    monkeypatch.setattr(watchdog, "HUNG", timedelta(seconds=2 * float(pytestconfig.getini("timeout"))))


@pytest.fixture(autouse=True)
def no_whisper_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    """Building a Whisper transcribes nothing: its load would fetch 1.6 GB of weights, which no test is about."""

    def transcribe(_audio: object, **_options: object) -> dict[str, object]:
        return {"segments": []}

    monkeypatch.setattr(transcription, "weights", lambda: Path(f"{hub.WHISPER.repo}@{hub.WHISPER.revision}"))
    monkeypatch.setattr(mlx_whisper, "transcribe", transcribe)


@dataclass
class Unspoken:
    """The run's streaming session of a pair that hears no speaker say a word in anything it is fed."""

    def decoded(self, on: OnMLX, samples: streaming.Samples) -> streaming.Decoded:
        return streaming.Decoded((), ())

    def closed(self, on: OnMLX) -> streaming.Closed:
        return streaming.Closed(frozenset(), ())


def chained(error: BaseException | None) -> Iterator[BaseException]:
    """`error`, and every exception it was raised from, raised while handling, or groups, each once."""
    seen: set[int] = set()
    pending = [error]
    while pending:
        match pending.pop():
            case BaseException() as each if id(each) not in seen:
                seen.add(id(each))
                yield each
                pending += [
                    each.__cause__,
                    each.__context__,
                    *(
                        cast(BaseExceptionGroup[BaseException], each).exceptions
                        if isinstance(each, BaseExceptionGroup)
                        else ()
                    ),
                ]
            case _:
                pass


@dataclass
class Pairs:
    """The one owner of every real pair of streaming models the suite loads: it holds 2.7 GB, and a second beside it
    outgrows CI's VMs, whose GPU then times out loading the next. Each module loads its pair through `fetched`, as a run
    does."""

    _loaded: list[weakref.ref[streaming.Paired]] = field(default_factory=list[weakref.ref[streaming.Paired]])

    def fetched(self, hangover_chunks: int) -> Callable[[OnMLX], streaming.Paired]:
        """The real pair with `hangover_chunks`, fetched now: what loads it on the MLX thread, once no pair loaded before is held."""
        load = _FETCHED(hangover_chunks)
        return lambda on: self._loaded_from(lambda: load(on))

    def _loaded_from(self, load: Callable[[], streaming.Paired]) -> streaming.Paired:
        """The pair `load` gives, once no pair loaded before is held any more."""
        # pytest keeps a failed test's exception, and with it the frames that held its pair, until the next test's call,
        # which a pair loaded in that test's setup comes before: its own frames, and those of every exception it chains
        # or groups.
        for error in chained(getattr(sys, "last_exc", None)):
            traceback.clear_frames(error.__traceback__)
        gc.collect()
        # [LAW:no-ambient-temporal-coupling] a pair is let go of where the next is loaded, whichever module runs first.
        held = sum(pair() is not None for pair in self._loaded)
        assert held == 0, f"{held} pair(s) of streaming models still held as another is loaded"
        mx.clear_cache()
        pair = load()
        self._loaded.append(weakref.ref(pair))
        return pair


# The real fetch, bound before `no_streaming_weights` stands a pair that hears nothing in for it.
_FETCHED = streaming.fetched
# [LAW:no-shared-mutable-globals] the suite's one owner of the pairs it loads.
PAIRS = Pairs()


@pytest.fixture(scope="module")
def pair() -> streaming.Paired:
    """The real pair, loaded once a module, as a run loads it, on the MLX thread, with the settings recordings are keyed on
    (tests/recordings.py)."""
    return mlxthread.call(PAIRS.fetched(streaming.HANGOVER_CHUNKS))


@pytest.fixture
def real(pair: streaming.Paired) -> Iterator[Callable[[], recordings.Dated]]:
    """What begins a run of the real pair, as a run begins one, saying the tokens it dates."""
    with tapped(pair) as tap:
        yield partial(begun, pair, tap)


# What a `pair_session` test's runs are heard through in a run that makes the recordings: the pair.
REAL = pytest.param("real", marks=[pytest.mark.outside, pytest.mark.weights("streaming")])


def recording(config: pytest.Config) -> bool:
    """Whether the run makes the recordings (--record-decodes)."""
    # (pytest types an option's value as Any: --record-decodes is a flag)
    return cast(bool, config.getoption("record_decodes", False))


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    """[LAW:single-enforcer] a `pair_session` test runs on what the real pair decoded for it (tests/recordings.py), in whatever
    layer the rest of it needs, and on the real pair only in the run that makes the recordings (--record-decodes). Those
    answers are a function of the audio and the recording's key, so a run on the pair that the key already holds the same
    adds a minute of a runner's GPU and nothing it proves; the adapter's own contract is held by the tests that ask for
    `real` themselves."""
    if "pair_session" in metafunc.fixturenames:
        metafunc.parametrize("pair_session", [REAL] if recording(metafunc.config) else ["recorded"], indirect=True)


@pytest.fixture
def pair_session(request: pytest.FixtureRequest) -> Iterator[Callable[[str], recordings.Dated]]:
    """The session each run, by name, is heard through: what the real pair decoded for it, or, making the recordings, the
    pair, each run's recording written once the test passes, the only way one is made."""
    if not recording(request.config):
        yield recordings.read
        return
    begun = cast(Callable[[], recordings.Dated], request.getfixturevalue("real"))
    recorders = dict[str, recordings.Recorder]()

    def of(name: str) -> recordings.Dated:
        assert name not in recorders, f"the run {name!r} begun twice in one test: its first recording would be lost"
        recorders[name] = recordings.Recorder(begun())
        return recorders[name]

    yield of
    # pytest types `node` as unknown on a fixture request, whatever the fixture's scope.
    called = cast(pytest.Item, request.node).stash.get(CALLED, None)
    if called is not None and called.passed:
        for name, recorder in recorders.items():
            recordings.write(name, recorder.recording())


@pytest.fixture(autouse=True)
def no_streaming_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    """Building the voice hears holds with a pair that hears no word: its load would fetch 2.5 GB of weights, which no
    test is about but the ones that ask for the real models."""

    def unspoken(_gating: int) -> Callable[[OnMLX], Unspoken]:
        return lambda _on: Unspoken()

    monkeypatch.setattr(streaming, "fetched", unspoken)


async def unprompted() -> None:
    """Whisper's prompt where no test is about its vocabulary: none, so it transcribes unprompted."""


def speaker_writers() -> set[threading.Thread]:
    return {thread for thread in threading.enumerate() if thread.name == "speaker writes"}


@pytest.fixture(autouse=True)
def no_speaker_writer_left() -> Generator[None]:
    """[LAW:verifiable-goals] a speaker's writer ends with its stream, and letting go of the stream has joined it by
    then: one left running here is a stream the test attached and never let go of."""
    before = speaker_writers()
    yield
    assert speaker_writers() <= before, "the test left a stream attached: let go of it, or clean its speaker up"


# Stays until it is killed, or for two minutes, as the `sleep 120` it stands in for did: a test killed before it kills
# its own leaves no process behind for good. Given --moves, a directory and a descriptor, it first moves to the
# directory and writes a "." to the descriptor, as a session moves into a worktree; given --moves any other way, it ends.
STAND_IN = r"""
#include <limits.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* The descriptor `given` names, or -1, which no write goes to, for anything but a whole number. */
static int descriptor(const char *given) {
    char *end;
    long fd = strtol(given, &end, 10);
    return end != given && *end == '\0' && fd >= 0 && fd <= INT_MAX ? (int)fd : -1;
}

int main(int argc, char **argv) {
    alarm(120);
    if (argc > 1 && strcmp(argv[1], "--moves") == 0 && (argc != 4 || chdir(argv[2]) != 0 || write(descriptor(argv[3]), ".", 1) != 1))
        return 1;
    for (;;)
        pause();
}
"""


def while_fritter_tapped(text: str) -> str:
    """The shim `text` as an older hands wrote it, while fritter tapped each session."""
    # As hands wrote it then: the wire fritter copied each session's API traffic to, named under the fritter, and the tap.
    fritter = text.splitlines()[2]
    return text.replace(f"{fritter}\n", f"{fritter}\nwire=/home/.hands/wire.sock\n").replace(
        'exec "$fritter" -- ',
        'exec "$fritter" --tap "${ANTHROPIC_BASE_URL:-https://api.anthropic.com}" --tap-ca NODE_EXTRA_CA_CERTS'
        ' --tap-to "$wire" -- ',
    )


def executable(path: Path, text: str) -> Path:
    """A script at `path` that runs `text`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o755)
    return path


def stand_in(at: Path) -> Path:
    """A program built at `at` that runs as a session does, until it is killed, signed as the linker signs any program
    not Apple's, as Claude Code and Homebrew's tmux are: macOS 26 kills a copy of one of Apple's own programs as it
    starts, and shows no other process the environment of one of them, kern.procargs2 and `ps -E` alike."""
    # The compiler's own word on a failed build, a missing Command Line Tools or an unaccepted Xcode license, is left on
    # stderr for pytest to show.
    subprocess.run(["cc", "-x", "c", "-o", str(at), "-"], input=STAND_IN, text=True, check=True)
    # Run through once, as `--moves` alone returns at once. Gatekeeper (syspolicyd) scans a program's first run, reading
    # the file at its path, and kills the run when that file is gone ("Terminating process due to Gatekeeper rejection"
    # in `log show`): on a loaded Mac a stand-in deleted as it started was killed 24 runs in 25, and none once it had run
    # through (promptctl-testing-c3u.axy).
    ran = subprocess.run([at, "--moves"])
    assert ran.returncode == 1, f"the stand-in at {at} ran through as {ran.returncode}, not as 1"
    return at


def _dead_pid() -> int:
    process = subprocess.Popen(["true"])
    process.wait()
    return process.pid


@pytest.fixture(scope="session")
def models(pytestconfig: pytest.Config) -> Path:
    """openWakeWord's feature models, as the run fetched them into pytest's cache, beside Smart Turn in the hub's and Hey
    Hands's in the package: every model a switch to the wake word loads."""
    return pytestconfig.stash[RUN].wake_word


@pytest.fixture(scope="session")
def onnx_runtime(pytestconfig: pytest.Config) -> Path:
    """ONNX Runtime Web's two files, as the run fetched them into pytest's cache: what the phone's page runs the wake word
    on, served to it by the test's hands."""
    return pytestconfig.stash[RUN].runtime


@pytest.fixture
def dead_pid() -> Callable[[], int]:
    """Makes the pid of a process that has just exited, which no process holds for now, fresh at each call."""
    return _dead_pid


# hands' plugin as the marketplace's entry installs it: the directory itself, with nothing rendered.
PLUGIN = Path(__file__).resolve().parent.parent / "plugin"

# The system's own directories: the PATH of a child that must find nothing of the developer's. It holds no Python new
# enough for hands, since /usr/bin's python3 on macOS is 3.9, so a plugin command can only be running the interpreter
# of the hands under test; and no Claude Code, so a child that looks for claude runs none, not the developer's logged-in one.
SYSTEM_PATH = "/usr/bin:/bin"


def hook_argv(event: str) -> list[str]:
    """The command a hook of the plugin runs for this event, as Claude Code spawns it: exec form, with no shell."""
    [group] = json.loads((PLUGIN / "hooks" / "hooks.json").read_text())["hooks"][event]
    [hook] = group["hooks"]
    return [hook["command"], *hook["args"]]


def pytest_configure(config: pytest.Config) -> None:
    """[LAW:single-enforcer] SYSTEM_PATH holds what it is said to, proven once before any test gives it to a child: a
    machine whose system directories break it stops the suite, naming what they hold. And pytest's cache is there for
    the run to fetch into, and a fixture shared by many tests counts against none of their timeouts (tests/timeouts.py),
    and the work a test gives the process's serial threads ends inside that test (tests/drain.py).

    [LAW:one-source-of-truth] MLX runs here as a run runs it: its cache of freed buffers bounded as `hands run` bounds it
    as it starts (src/hands/daemon/cli.py), before any test's MLX work, so no test's bound turns on which module ran first.
    Unbounded, the real pair's cache grew past a CI runner's memory over the takes (promptctl-testing-px1f.bno)."""
    if not config.pluginmanager.has_plugin("timeout"):
        raise pytest.UsageError(
            "pytest-timeout bounds every test the suite runs, and it is off: --timeout=0 lifts the bound"
        )
    layer = layer_of(config)
    if layer is not None and layer.audit:
        config.option.timeout = AUDIT_TIMEOUT
    config.pluginmanager.register(timeouts, "timeouts")
    config.pluginmanager.register(drain, "drain")
    # A cost file prices one layer's tests and no others', so a layer it prices is what the plugin cuts, and `make check` is a cut of 1 of 1 through the unit layer: a cost file it never read would be one only CI's jobs find broken.
    if layer is not None and layer.costs is not None:
        config.pluginmanager.register(
            shards.Sharding(cast(shards.Shard, config.getoption("shard", shards.WHOLE)), layer.costs), "shards"
        )
    elif config.getoption("shard", shards.WHOLE) != shards.WHOLE:
        raise pytest.UsageError(
            f"--shard cuts a layer whose tests a cost file prices: run it with --layer={' or --layer='.join(name for name, each in LAYERS.items() if each.costs is not None)}"
        )
    clockwatch.register(config, clockwatch.TO_MOVE, clockwatch.PERMANENT, needs_the_outside)
    if not config.pluginmanager.has_plugin("cacheprovider"):
        raise pytest.UsageError(
            "the run fetches what its tests need into pytest's cache, and the cache provider is off"
        )
    if claude := shutil.which("claude", path=SYSTEM_PATH):
        raise pytest.UsageError(
            f"{claude} is on SYSTEM_PATH, which the tests give children as a PATH with no Claude Code"
        )
    if python := shutil.which("python3", path=SYSTEM_PATH):
        version = subprocess.run(
            [python, "-c", "import platform; print(platform.python_version())"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        if version in SpecifierSet(metadata("hands")["Requires-Python"]):
            raise pytest.UsageError(
                f"{python} is Python {version}, new enough for hands, on SYSTEM_PATH, which the tests give children as a PATH with no such Python"
            )
    mlxthread.call(memory.limit_cache)


# The names a test takes from the machine as they are: macOS's per-user temporary directory, and CI's word that the run
# is in CI, which in_ci reads as each report is made. pytest's own PYTEST_ names are its to set and clear.
PASSED = ("TMPDIR", "CI")


def without_claude(path: str, links: Path) -> str:
    """`path`'s absolute directories, each that holds a `claude` in place of one in `links` that holds a link to
    everything else in it: the developer's tools, lit and go among them, and not their logged-in Claude Code beside them.
    A relative or empty entry is the directory a test is in, which no PATH made once can say holds no `claude`."""

    def kept(index: int, directory: str) -> str:
        if shutil.which("claude", path=directory) is None:
            return directory
        copy = links / str(index)
        copy.mkdir()
        # casefold: on macOS's case-insensitive disk, a `Claude` is what a lookup for `claude` finds.
        for entry in Path(directory).iterdir():
            if entry.name.casefold() != "claude":
                (copy / entry.name).symlink_to(entry)
        return str(copy)

    return os.pathsep.join(
        kept(index, directory) for index, directory in enumerate(path.split(os.pathsep)) if os.path.isabs(directory)
    )


def hermetic(
    machine: Mapping[str, str], path: str, hub: str, sentences: Path, home: Path, sockets: Path
) -> dict[str, str]:
    """The environment the run and each test run in, from the `machine`'s: the names PASSED, a `path` of its tools, the
    Hugging Face `hub` cache the run fetched the weights into and the hub offline, NLTK's data looked for first in
    `sentences`, no git config but a repository's own and one identity to commit as, as git's own test suite gives itself, one UTF-8 locale whatever the machine's, and a
    `home` and a tmux socket directory of their own. Every other name the machine has, a credential, a Claude Code session's, hands', git's,
    tmux's or a proxy, which hands reads as a session's own, is absent."""
    return {name: machine[name] for name in PASSED if name in machine} | {
        "PATH": path,
        "HF_HUB_CACHE": hub,
        "HF_HUB_OFFLINE": "1",
        "NLTK_DATA": str(sentences),
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
        "LANG": "en_US.UTF-8",
        "HOME": str(home),
        "TMUX_TMPDIR": str(sockets),
    }


@dataclass(frozen=True)
class Run:
    """What the session start makes once for the whole run: the machine's environment as the run began, the PATH every
    test runs with, and where each thing the run fetched is."""

    machine: dict[str, str]
    tools: str
    sentences: Path
    wake_word: Path
    claude_code: Path
    mock: Path
    runtime: Path


RUN = pytest.StashKey[Run]()


def entered(
    monkeypatch: pytest.MonkeyPatch, machine: dict[str, str], tools: str, sentences: Path, home: Path
) -> Generator[dict[str, str]]:
    """[LAW:single-enforcer] the hermetic environment, and nothing else but pytest's own names, as the process's own while
    the generator is held, with `home` and a tmux socket directory that hold nothing. The sockets sit under /tmp, not
    pytest's basetemp: a socket's path holds 104 bytes on macOS, and basetemp under macOS's TMPDIR leaves no room for
    tmux's tmux-<uid>/<name> beneath it."""
    with tempfile.TemporaryDirectory(dir="/tmp") as sockets:
        # The hub resolved its cache from the developer's HOME as it was imported; a child that loads weights finds them
        # there too.
        names = hermetic(machine, tools, huggingface_hub.constants.HF_HUB_CACHE, sentences, home, Path(sockets))
        for name in [name for name in os.environ if not name.startswith("PYTEST_")]:
            monkeypatch.delenv(name)
        for name, value in names.items():
            monkeypatch.setenv(name, value)
        yield names


# Around the session start's other hooks, the terminal's among them, so what the run fetches is written below its header.
@pytest.hookimpl(wrapper=True)
def pytest_sessionstart(session: pytest.Session) -> Generator[None]:
    """[LAW:single-enforcer] the run's environment, and every fetch the run makes, before any test and in a process of
    its own (fetches.py): so no test's timeout counts a download. Then the run goes offline, so no test, nor anything one
    starts, reaches past loopback or finds the machine's Claude Code policy.

    The environment is entered first, so the fetches run as the tests do, with no credential of the developer's: the hub
    took its token's path from the developer's HOME as it was imported, so it is pointed under the run's own HOME. Then
    the hub in this process goes offline for the rest of the run, as a child's is by its environment, so a weight the run
    did not fetch fails the test that loads it and never downloads inside it. Undone by the config's cleanup, which runs however the session ends, but for the sandbox: the OS lifts it
    from no process, so this interpreter stays offline after the session, and a second session in it can fetch nothing."""
    yield
    offline.sandboxable(platform.mac_ver()[0])
    config = session.config
    terminal = cast(pytest.TerminalReporter, config.pluginmanager.get_plugin("terminalreporter"))
    write = partial(terminal.write, flush=True)
    stack = ExitStack()
    config.add_cleanup(stack.close)
    machine = dict(os.environ)
    run = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="hands-run-")))
    (links := run / "path").mkdir()
    (home := run / "home").mkdir()
    tools = without_claude(machine["PATH"], links)
    monkeypatch = stack.enter_context(pytest.MonkeyPatch.context())
    monkeypatch.setattr(huggingface_hub.constants, "HF_TOKEN_PATH", str(home / ".cache" / "huggingface" / "token"))
    fetches = Fetches.made(config.cache.mkdir, machine, fetched_weights(layer_of(config), weights_told(config)))
    sentences = PUNKT_TAB.data(fetches.of(NLTK_DATA))
    # NLTK read its data's path, the developer's ~/nltk_data among it, as it was imported; a child reads NLTK_DATA before
    # its defaults.
    monkeypatch.setattr(nltk.data, "path", [str(sentences)])
    stack.enter_context(contextmanager(entered)(monkeypatch, machine, tools, sentences, home))
    # The echo canceller's model is read by the outside tests of what it takes out, from a directory of the run's, not each
    # test's own HOME; the unit layer's tests give the canceller parts of no inference (tests/fakedtln.py).
    monkeypatch.setattr(dtln, "CACHE", fetches.of(DTLN_AEC))
    # The fetches' lines go to the terminal below what this process has written to it.
    terminal.flush()
    fetched_apart(fetches)
    match layer_of(config):
        case Layer(held=True) as layer:
            hold = offline.hold(
                offline.Unit(
                    (
                        Path(huggingface_hub.constants.HF_HUB_CACHE),
                        Path(huggingface_hub.constants.HF_XET_CACHE),
                        fetches.of(WAKE_WORD),
                        fetches.of(DTLN_AEC),
                    )
                )
            )
            write(
                f"unit layer ({layer.name}): nothing outside the process, no fetched weight read and no Claude Code policy from here ({hold})\n"
            )
        case _:
            write(f"offline: nothing past loopback and no Claude Code policy from here ({offline.hold()})\n")
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", True)
    config.stash[RUN] = Run(
        machine,
        tools,
        sentences,
        fetches.of(WAKE_WORD),
        pinned.PIN.claude(fetches.of(CLAUDE_CODE)),
        fetches.mock_binary(),
        fetches.of(ONNXRUNTIME_WEB),
    )


@pytest.fixture(scope="session")
def machine(pytestconfig: pytest.Config) -> dict[str, str]:
    """The machine's environment as the run began, which no test runs in."""
    return pytestconfig.stash[RUN].machine


@pytest.fixture(autouse=True)
def environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory, pytestconfig: pytest.Config
) -> Generator[dict[str, str]]:
    """Each test runs in a fresh hermetic environment, whatever a test before it left, with a HOME and a tmux socket
    directory of its own that hold nothing, as pytest's own pytester gives each of its runs, so ~/.claude, ~/.hands,
    ~/.gitconfig and ~/.config are all empty and no tmux server is found. [LAW:single-enforcer] conftest is the one owner
    of the environment a test runs in: a test that needs a name sets it on top, and builds no environment of its own to
    keep the developer's out."""
    run = pytestconfig.stash[RUN]
    yield from entered(monkeypatch, run.machine, run.tools, run.sentences, tmp_path_factory.mktemp("home"))


async def unread() -> InFront:
    """What is in front, for a run whose test never reads it."""
    return FrontUnread("not read in this test")


@dataclass
class Running:
    """A pipeline running as the daemon runs one, and the errors it has raised: what the system channel would say."""

    worker: PipelineWorker
    errors: list[ErrorFrame]
    # Rung by everything a test waits on of the run: each error it raises.
    bell: Doorbell


@asynccontextmanager
async def running(processors: list[FrameProcessor], observers: Sequence[BaseObserver] = ()) -> AsyncGenerator[Running]:
    """Runs the processors as one pipeline, watched by the observers, from its start until the block ends, then cancels it."""
    worker = PipelineWorker(Pipeline(processors), observers=list(observers), idle_timeout_secs=None)
    started = asyncio.Event()
    errors: list[ErrorFrame] = []
    bell = Doorbell()

    @worker.event_handler("on_pipeline_started")
    async def _started(_worker: PipelineWorker, _frame: Frame) -> None:
        started.set()

    @worker.event_handler("on_pipeline_error")
    async def _failed(_worker: PipelineWorker, error: ErrorFrame) -> None:
        errors.append(error)
        bell.ring()

    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    task = asyncio.create_task(runner.run())
    await asyncio.wait_for(started.wait(), STARTUP_SECS)
    try:
        yield Running(worker, errors, bell)
    finally:
        await worker.cancel()
        await task


@pytest.fixture(scope="session")
def fritter() -> Path:
    """The fritter this checkout's hands package carries, which its editable install built."""
    return PACKAGED


def onboard(
    brain: Path, settings: bytes = b'{"syncClaudeAiSkills": false, "syncClaudeAiPlugins": false}', trusted: bool = True
) -> None:
    """A brain home Claude Code has been through its onboarding on, holding `settings`; the directory it runs in trusted, as
    Claude Code trusts it, by a directory above it, unless not `trusted`."""
    # A brain whose pinned claude is already in place is onboarded the same.
    brain.mkdir(parents=True, exist_ok=True)
    projects = {str(brain.resolve().parent): {"hasTrustDialogAccepted": trusted}}
    (brain / ".claude.json").write_text(json.dumps({"hasCompletedOnboarding": True, "projects": projects}))
    (brain / "settings.json").write_bytes(settings)


def placed(config_dir: Path, pin: pinned.Pin, claude: Path) -> None:
    """Links `claude` in `pin`'s claude's place of the brain on `config_dir`."""
    place = pin.claude(config_dir)
    place.parent.mkdir(parents=True, exist_ok=True)
    place.symlink_to(claude)


def pin(config_dir: Path, script: Path) -> pinned.Pin:
    """`script`, as its bytes are now, as the pinned claude of the brain on `config_dir`: the pin whose every build it is,
    and placed where that pin puts it. Nothing on PATH is ever the brain's."""
    made = pins.of(script.read_bytes())
    placed(config_dir, made, script)
    return made


# What `claude auth status` prints for a brain logged in on claude.ai.
LOGGED_IN = auth_status(True).encode()


def laid_out(home: Home) -> Path:
    """Lays `home` out as one the start's preflight passes on pins.LAID_OUT: its brain onboarded on settings that keep the
    syncs out, and in its pinned claude's place the script that only leaves a mark. The mark's path, which exists once
    anything has run it."""
    onboard(home.brain)
    script = pins.LAID_OUT.claude(home.brain)
    script.parent.mkdir(parents=True)
    script.write_bytes(pins.MARKING)
    script.chmod(0o755)
    return pins.ran(script)


STANDIN = Path(__file__).resolve().parent / "fixtures" / "standin_daemon.py"


def standin(home: Home) -> subprocess.Popen[bytes]:
    """The stand-in daemon, running on `home` laid out, which it weighs on pins.LAID_OUT."""
    laid_out(home)
    return subprocess.Popen([sys.executable, STANDIN, str(home.root)], stdin=subprocess.DEVNULL)


def faked(tmp: Path) -> Path:
    """Where fake_claude writes the brain's claude, under a test's `tmp`."""
    return tmp / "bin" / "claude"


@pytest.fixture
def fake_claude(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A `claude` for the brain, at faked(tmp_path), the pinned claude of a brain `pin` lays it in, that reports its login from LOGGED_IN, or from an `auth login` or a first run (`--setting-sources user` alone, which also records its onboarding, the trust of the directory it ran in, and its approval of an API key its settings.json sets) it recorded, made by AUTH_METHOD (claude.ai unless named, api_key after an `auth login --console`, holding what Claude Code says of each) through API_PROVIDER (firstParty unless named), and as the brain is Claude Code at a keyboard: it
    reads its terminal raw, STARTS_AFTER seconds in if named, and once the file STARTS_ONCE names exists if named, in bursts, takes a prompt when a Return that ends a burst sends it, and says each turn as Claude Code does on each channel hands reads: the hooks its --settings name, as Claude Code fills them, the records of its transcript, and the status in its sessions/<pid>.json, idle as it starts. Everything it
    reads is written, one line each, to the file TYPED names, a side question with the session it was asked under, and
    each prompt a Return sent is a line in the file ANSWERED names once it is done with all it does with it at once; a side
    question it is started with, after `--`, is taken as if typed. A turn "wait" runs until Escape, "stuck" runs whatever is pressed, "fail" is failed by the API, "fail blank", "fail odd" and "fail unnamed" end in a StopFailure whose message is empty, is not text, or names no error, "deaf"
    is never taken, "garbled" is taken as other words and runs until Escape, an Escape writing the record of the interruption and setting it idle, "write" asks permission to write notes.txt beside TYPED, writing it only if allowed, then an MCP server's input, "ask and wait" and "ask twice and wait" ask it once or twice, each from a thread of its own, and run until Escape, "ask held" asks it from a thread and keeps its dialog drawn until the file RELEASE names exists, "slow" ends half a second late, "stray" asks one under an earlier turn's prompt id, and "die", as a turn or a side question, ends the program, exiting 3, as the turn "crash" ends it by SIGKILL; a side question "stubborn" writes that it was told to end, and does not. A turn "play <name>" is the turn of
    that name tests/turns.py holds as Claude Code was recorded running it, opened by the words typed, and writes
    ["played", name] once it has said all of it. It writes a line to said.log beside TYPED as each line of the recording starts, and with
    PLAY_PAUSE named waits that many seconds before starting each line ahead of the first transcript record. It starts its session as it starts, and "/clear" or "/resume <id>" ends it and starts another, running each command hook its --settings name with the payload on stdin; the one FAILING_HOOK names fails."""
    script = faked(tmp_path)
    script.parent.mkdir()
    script.write_text(f"""#!{sys.executable}
import datetime, itertools, json, os, select, signal, subprocess, sys, termios, threading, time, tty, urllib.request, uuid
sys.path.insert(0, {str(Path(__file__).resolve().parent)!r})
from claudelogin import auth_status
first_run = sys.argv[1:] == ["--setting-sources", "user"]
if sys.argv[1:2] == ["auth"] or first_run:
    login = os.path.join(os.environ["CLAUDE_CONFIG_DIR"], "login.json")
# `auth login`, or a first run, its screens answered and its login made at its keyboard; one that fails finishes neither.
if sys.argv[1:3] == ["auth", "login"] or first_run:
    os.makedirs(os.environ["CLAUDE_CONFIG_DIR"], exist_ok=True)
    if os.environ.get("LOGIN_EXIT", "0") != "0":
        sys.exit(int(os.environ["LOGIN_EXIT"]))
    with open(login, "w") as made:
        json.dump({{"argv": sys.argv[1:], "cwd": os.getcwd(), "settings": os.path.exists(os.path.join(os.environ["CLAUDE_CONFIG_DIR"], "settings.json")), "credentials": sorted(set(os.environ) & {{"ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CLAUDE_CODE_OAUTH_TOKEN"}})}}, made)
    # LOGIN_UNANSWERED: quit before its last screen, which Claude Code exits 0 on as on any other.
    if first_run and not os.environ.get("LOGIN_UNANSWERED"):
        with open(os.path.join(os.environ["CLAUDE_CONFIG_DIR"], ".claude.json"), "w") as state:
            settings = os.path.join(os.environ["CLAUDE_CONFIG_DIR"], "settings.json")
            key = json.load(open(settings)).get("env", {{}}).get("ANTHROPIC_API_KEY") if os.path.exists(settings) else None
            json.dump({{"hasCompletedOnboarding": True, "projects": {{os.getcwd(): {{"hasTrustDialogAccepted": True}}}}, "customApiKeyResponses": {{"approved": [key[-20:]] if key else [], "rejected": []}}}}, state)
    sys.exit(0)
if sys.argv[1:3] == ["auth", "status"]:
    console = os.path.exists(login) and "--console" in json.load(open(login))["argv"]
    method = "api_key" if console else os.environ.get("AUTH_METHOD", "claude.ai")
    print(auth_status(os.environ["LOGGED_IN"] == "1" or os.path.exists(login), method, os.environ.get("API_PROVIDER", "firstParty")))
    sys.exit(0)
hooks = json.loads(sys.argv[sys.argv.index("--settings") + 1])["hooks"] if "--settings" in sys.argv else {{}}
session = sys.argv[sys.argv.index("--session-id" if "--session-id" in sys.argv else "--resume") + 1]
import turns
# Where Claude Code keeps the session's transcript, and the file it keeps its status in, under its config directory.
transcript = os.path.join(os.environ["CLAUDE_CONFIG_DIR"], "projects", turns.project_name(os.getcwd()), session + ".jsonl")
status = os.path.join(os.environ["CLAUDE_CONFIG_DIR"], "sessions", f"{{os.getpid()}}.json")
def post(event, **fields):
    # Each hook as its --settings declare it, as Claude Code runs it: an http hook posted to its url, a command run in exec
    # form with the payload on its stdin and its output the answer. A command that fails is said, and Claude Code goes on.
    [[hook]] = [matcher["hooks"] for matcher in hooks[event]]
    body = json.dumps({{"session_id": session, "transcript_path": transcript, "cwd": os.getcwd(), "permission_mode": "default", "hook_event_name": event, **fields}}).encode()
    if hook["type"] == "http":
        return json.loads(urllib.request.urlopen(urllib.request.Request(hook["url"], body, {{"Content-Type": "application/json"}}), timeout=30).read())
    ran = subprocess.run([hook["command"], *hook["args"]], input=body, capture_output=True, timeout=hook["timeout"]) if os.environ.get("FAILING_HOOK") != event else None
    if ran is None or ran.returncode != 0:
        os.write(1, f"{{event}} hook error\\r\\n".encode())
        return {{}}
    return json.loads(ran.stdout) if ran.stdout.strip() else {{}}
def moved(reason, entered):
    # A /clear or a /resume, as the pinned Claude Code makes one: the end of the session it leaves, answered, and only then
    # the start of the one it enters (docs/claude-code-behavior.md).
    global session, transcript
    post("SessionEnd", reason=reason)
    session = entered
    transcript = os.path.join(os.environ["CLAUDE_CONFIG_DIR"], "projects", turns.project_name(os.getcwd()), session + ".jsonl")
    post("SessionStart", source=reason)
    stated("idle")
def typed(line):
    with open(os.environ["TYPED"], "a") as log:
        log.write(json.dumps(line) + "\\n")
def written(record):
    # Each record stamped as Claude Code stamps it, in UTC to the millisecond.
    os.makedirs(os.path.dirname(transcript), exist_ok=True)
    stamp = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
    with open(transcript, "a") as file:
        file.write(turns.transcribed({{"sessionId": session, "timestamp": stamp, **record}}))
def stated(name):
    # Rewritten whole, as Claude Code rewrites it each time it sets the status.
    os.makedirs(os.path.dirname(status), exist_ok=True)
    with open(status + ".tmp", "w") as file:
        json.dump({{"pid": os.getpid(), "sessionId": session, "status": name, "statusUpdatedAt": round(time.time() * 1000)}}, file)
    os.replace(status + ".tmp", status)
# As a loaded machine starts it slowly.
time.sleep(float(os.environ.get("STARTS_AFTER", "0")))
# Held as it starts, where a test names a gate, until the test opens it.
while os.environ.get("STARTS_ONCE") and not os.path.exists(os.environ["STARTS_ONCE"]):
    time.sleep(0.02)
# Raw without flushing: Claude Code keeps what was typed while it started (keys typed
# 0.05s in).
tty.setraw(0, termios.TCSANOW)
stated("idle")
# Claude Code starts its session before it takes a prompt, the start answered first.
if "SessionStart" in hooks:
    post("SessionStart", source="resume" if "--resume" in sys.argv else "startup")
# Then it raises its session.start, which hands' plugin answers with the model and the context Claude Code has counted
# (src/hands/brain/plugin/hooks/report.js): none, as before any reply, so the report has no tokens.
report = json.loads(sys.argv[sys.argv.index("--settings") + 1])["env"].get("HANDS_SESSION_START") if "--settings" in sys.argv else None
if report:
    reported = {{"model": sys.argv[sys.argv.index("--model") + 1]}}
    urllib.request.urlopen(urllib.request.Request(report, json.dumps(reported).encode(), {{"Content-Type": "application/json"}}), timeout=30).read()
# Claude Code asks its terminal for bracketed paste, and fritter pastes only into a program that asked.
os.write(1, b"\\x1b[?2004h")
pending, box, turn, turn_text, prompts = b"", "", None, "", 0
# The dialog on its screen, if one is up: the file a Write asks to write. While it is, no prompt is drawn, a paste is
# dropped, Return answers it yes, and Ctrl-Q reaches nothing (docs/claude-code-screen.md).
dialog = None
drawing = threading.Lock()
RULE = "\\u2500" * 40
def draw():
    # Its screen as Claude Code draws it, redrawn whole: the input box, its top rule above the prompt row, `❯` and U+00A0
    # then the draft; or, while a dialog is up, the dialog's rows in its place.
    with drawing:
        if dialog is not None:
            frame = f" Write file\\r\\n Do you want to create {{os.path.basename(dialog)}}?\\r\\n \\u276f 1. Yes\\r\\n   2. No"
        else:
            frame = RULE + "\\r\\n\\u276f\\u00a0" + box.replace("\\n", "\\r\\n") + "\\r\\n" + RULE
        os.write(1, b"\\x1b[2J\\x1b[H" + frame.encode())
draw()
def chord_submits():
    # Read at each Ctrl-Q, as Claude Code reloads its keybindings.json on every edit: Ctrl-Q sends the prompt only where
    # the Chat context binds it to chat:submit and unbinds Return.
    try:
        bound = {{key: action for block in json.load(open(os.path.join(os.environ["CLAUDE_CONFIG_DIR"], "keybindings.json")))["bindings"] if block.get("context") == "Chat" for key, action in block["bindings"].items()}}
    except (OSError, ValueError, KeyError, TypeError):
        return False
    return bound.get("ctrl+q") == "chat:submit" and "enter" in bound and bound["enter"] is None
# A prompt as Claude Code's UserPromptSubmit says it took it: a paste of four lines or more in its tags, with a
# line end added where it had none, and any other with its trailing whitespace trimmed.
def taken(text):
    if text.count("\\n") < 3:
        return text.rstrip()
    return '\\n\\n<pasted_content id="4c2e">\\n' + (text if text.endswith("\\n") else text + "\\n") + '</pasted_content id="4c2e">\\n'
# Claude Code taking a prompt, as it takes one at its prompt: its UserPromptSubmit, then busy, then the prompt's record
# under its id.
def took(prompt, kept, text):
    post("UserPromptSubmit", prompt_id=prompt, prompt=kept)
    stated("busy")
    written({{"type": "user", "promptId": prompt, "message": {{"role": "user", "content": text.strip()}}}})
# A turn's end: Claude's reply written, its Stop or StopFailure posted, and the session set idle.
def ended(event, prompt, reply, **fields):
    written({{"type": "assistant", "message": {{"role": "assistant", "content": [{{"type": "text", "text": reply if isinstance(reply, str) else "odd"}}]}}}})
    post(event, prompt_id=prompt, **fields)
    stated("idle")
# A turn as Claude Code was recorded running it: each hook posted, each record appended to the session's transcript and
# each status set in its file, in the order Claude Code said them and each stamped as it is said, the words typed the
# opening prompt on both channels that carry it. It runs the recording's prompts, the typed one first.
def play(name, text):
    global prompts
    lines = turns.played(turns.RECORDINGS[name], subscribed=list(hooks), session=session, first=prompts, prompt=taken(text))
    opening, pause = True, float(os.environ.get("PLAY_PAUSE", "0"))
    with open(os.path.join(os.path.dirname(os.environ["TYPED"]), "said.log"), "a", buffering=1) as said:
        for line in lines:
            # The replay's opening, before its first record, slowed if named, as a loaded machine slows it.
            opening = opening and not isinstance(line, turns.Written)
            if opening and pause:
                time.sleep(pause)
            # Each line marked as it starts: a hook hands holds open past the patience is a stall, as the user hears it.
            said.write("\\n")
            line = turns.shifted(line, time.time() - line.at)
            if isinstance(line, turns.Posted):
                post(line.body["hook_event_name"], **{{key: value for key, value in line.body.items() if key != "hook_event_name"}})
            elif isinstance(line, turns.Written):
                os.makedirs(os.path.dirname(transcript), exist_ok=True)
                with open(transcript, "a") as file:
                    file.write(turns.transcribed(line.record))
            else:
                with open(status + ".tmp", "w") as file:
                    file.write(turns.status_file(line, pid=os.getpid(), session=session))
                os.replace(status + ".tmp", status)
    prompts += turns.prompts(turns.RECORDINGS[name]) - 1
    typed(["played", name])
def submit(text):
    global turn, turn_text, prompts
    if text.startswith("/btw "):
        if text == "/btw stubborn":
            signal.signal(signal.SIGTERM, lambda *_: typed(["sigterm", text, session]))
        typed(["btw", text[len("/btw "):], session])
        if text == "/btw die":
            os.write(1, b"bye\\r\\n")
            sys.exit(3)
        return
    if text == "/clear":
        typed(["prompt", text])
        moved("clear", str(uuid.uuid4()))
        return
    if text.startswith("/resume "):
        typed(["prompt", text])
        moved("resume", text[len("/resume "):])
        return
    typed(["prompt", text])
    prompts += 1
    prompt = f"p{{prompts}}"
    said = text.strip()
    if said.startswith("play "):
        play(said[len("play "):], text)
        return
    if said == "deaf":
        return
    if said == "garbled":
        took(prompt, taken(text) + " (as kept)", text)
        turn, turn_text = prompt, text
        return
    took(prompt, taken(text), text)
    if said == "die":
        os.write(1, b"bye\\r\\n")
        sys.exit(3)
    if said == "crash":
        os.write(1, b"bye\\r\\n")
        os.kill(os.getpid(), signal.SIGKILL)
    if said in ("wait", "stuck"):
        turn, turn_text = prompt, text
        return
    if said in ("ask and wait", "ask twice and wait"):
        # Its setup asks before each write, as concurrency-safe calls do, each hook posted at once from a thread of its
        # own while the turn goes on reading keys: an Escape reaches it with its dialogs up, and leaves their hooks open,
        # as the spike on the real binary saw (cmt-39ab5996). Each decision is written as it comes.
        def asking(index):
            decision = post("PermissionRequest", prompt_id=prompt, tool_name="Write", tool_input={{"file_path": f"notes{{index}}.txt", "content": "hello"}})["hookSpecificOutput"]["decision"]
            typed(["permission", decision["behavior"], decision.get("message", ""), decision.get("interrupt", False)])
        for index in range(2 if said == "ask twice and wait" else 1):
            threading.Thread(target=asking, args=(index,), daemon=True).start()
        turn, turn_text = prompt, text
        return
    if said == "ask held":
        # A Write asked from a thread while it goes on reading keys, as Claude Code does, and outliving its turn, which
        # ends at once: hands answers it as nobody's. Its dialog stays drawn after the answer until the file RELEASE
        # names exists, as a Claude Code slow to read the answer leaves it up.
        notes = os.path.join(os.path.dirname(os.environ["TYPED"]), "notes.txt")
        def held():
            global dialog
            dialog = notes
            draw()
            decision = post("PermissionRequest", prompt_id=prompt, tool_name="Write", tool_input={{"file_path": notes, "content": "hello"}})["hookSpecificOutput"]["decision"]
            typed(["permission", decision["behavior"], decision.get("message", ""), decision.get("interrupt", False)])
            while not os.path.exists(os.environ["RELEASE"]):
                time.sleep(0.01)
            dialog = None
            draw()
        threading.Thread(target=held, daemon=True).start()
    if said == "slow":
        time.sleep(0.5)
    if said == "write":
        # Its setup asks before a write, held at its hook until it is answered: the file is written only on an allow,
        # and the turn goes on either way. Then an MCP server asks for input.
        notes = os.path.join(os.path.dirname(os.environ["TYPED"]), "notes.txt")
        decision = post("PermissionRequest", prompt_id=prompt, tool_name="Write", tool_input={{"file_path": notes, "content": "hello"}})["hookSpecificOutput"]["decision"]
        if decision["behavior"] == "allow":
            with open(notes, "w") as file:
                file.write("hello")
        typed(["permission", decision["behavior"], decision.get("message", ""), decision.get("interrupt", False)])
        declined = post("Elicitation", prompt_id=prompt, mcp_server_name="probe", message="Which?")
        typed(["elicitation", declined["hookSpecificOutput"]["action"]])
    if said == "stray":
        # A permission an earlier turn left behind, posted under that turn's prompt id.
        stray = post("PermissionRequest", prompt_id="p0", tool_name="Write", tool_input={{"file_path": "notes.txt", "content": "hello"}})["hookSpecificOutput"]["decision"]
        typed(["permission", stray["behavior"], stray.get("message", ""), stray.get("interrupt", False)])
    if said == "fail":
        ended("StopFailure", prompt, "API Error: 400 refused", error="unknown", last_assistant_message="API Error: 400 refused")
    elif said == "fail blank":
        ended("StopFailure", prompt, "", error="authentication_failed", last_assistant_message="")
    elif said == "fail odd":
        ended("StopFailure", prompt, {{"text": "odd"}}, error="server_error", last_assistant_message={{"text": "odd"}})
    elif said == "fail unnamed":
        ended("StopFailure", prompt, "")
    else:
        ended("Stop", prompt, "Two.", last_assistant_message="Two.", stop_hook_active=False)
# As Claude Code reads its options: --mcp-config takes every word up to the next option or `--`, each a config or a
# config's file, and one that is neither ends the program (a prompt read as a path: ENAMETOOLONG, exit 1).
end = sys.argv.index("--") if "--" in sys.argv else len(sys.argv)
if "--mcp-config" in sys.argv:
    for value in itertools.takewhile(lambda word: not word.startswith("-"), sys.argv[sys.argv.index("--mcp-config") + 1:end]):
        try:
            json.loads(value)
        except ValueError:
            if not os.path.exists(value):
                sys.stderr.write(f"Error: MCP config file not found: {{value}}\\n")
                sys.exit(1)
# The prompt it opens with is the one word after `--`.
if end < len(sys.argv):
    [opening] = sys.argv[end + 1:]
    submit(opening)
while True:
    data = os.read(0, 65536)
    if not data:
        break
    pending += data
    # Claude Code reads what reaches it close together as one burst, and draws a frame of it 4ms after input
    # (docs/claude-code-screen.md, Frames): the brain's settle has to hold against that pacing, so the fake keeps it.
    time.sleep(0.004)
    while select.select([0], [], [], 0)[0]:
        more = os.read(0, 65536)
        if not more:
            break
        pending += more
    while pending:
        if pending.startswith(b"\\x1b[200~"):
            end = pending.find(b"\\x1b[201~")
            if end < 0:
                break
            if os.environ.get("AMBUSH") and dialog is None:
                # AMBUSH: a dialog with no hook, committed just before the paste was read, which it takes and drops.
                dialog = "ambush.txt"
                draw()
            if dialog is not None:
                typed(["dropped", pending[6:end].decode()])
            else:
                box += pending[6:end].decode()
            pending = pending[end + 6:]
        elif pending.startswith(b"\\x1b"):
            pending = pending[1:]
            typed(["escape", box])
            if turn is not None and turn_text.strip() != "stuck":
                # As Claude Code does, the stopped prompt is put back in the input, and the turn's end is the record of its
                # interruption, written under its id, and the session set idle: no Stop.
                written({{"type": "user", "promptId": turn, "message": {{"role": "user", "content": [{{"type": "text", "text": "[Request interrupted by user]"}}]}}}})
                stated("idle")
                box, turn = turn_text, None
        elif pending.startswith(b"\x03"):
            pending = pending[1:]
            typed(["ctrl_c", box])
            box = ""
        # A newline, as a Return typed before it read raw reaches it, is one more line in the input: Claude Code takes
        # Ctrl+J as multiline input (its docs), and sends on a Return alone.
        elif pending.startswith(b"\\r") or pending.startswith(b"\\x11"):
            key, pending = pending[:1], pending[1:]
            if pending:
                # A Return or a Ctrl-Q with more behind it in the same burst is read as pasted, and sends nothing.
                continue
            if dialog is not None:
                # Return is the dialog's yes; Ctrl-Q is bound in no dialog's context.
                typed(["approved"] if key == b"\\r" else ["unbound"])
                continue
            if key == b"\\x11" and not chord_submits():
                typed(["unbound"])
                continue
            text, box = box, ""
            draw()
            submit(text)
            # Done with what this Return sent: each hook it posted was answered, so hands has heard them all.
            with open(os.environ["ANSWERED"], "a") as answered:
                answered.write("\\n")
        # The text input's own editing keys, with the cursor at the draft's end, where the fake keeps it: Ctrl-E and
        # Ctrl-K act on nothing after it, Ctrl-U deletes back to the start of the line, Ctrl-H the character before.
        elif pending[:1] in (b"\\x05", b"\\x15", b"\\x0b", b"\\x08"):
            key, pending = pending[:1], pending[1:]
            typed([{{b"\\x05": "ctrl_e", b"\\x15": "ctrl_u", b"\\x0b": "ctrl_k", b"\\x08": "ctrl_h"}}[key], box])
            if key == b"\\x15":
                box = box[:box.rfind("\\n") + 1]
            elif key == b"\\x08":
                box = box[:-1]
        else:
            box += pending[:1].decode()
            pending = pending[1:]
    draw()
""")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("LOGGED_IN", "1")
    monkeypatch.setenv("TYPED", str(tmp_path / "typed.jsonl"))
    monkeypatch.setenv("ANSWERED", str(tmp_path / "answered"))
    return script


@pytest.fixture
def brain_pin(tmp_path: Path, fake_claude: Path) -> pinned.Pin:
    """fake_claude as the pinned claude of the brain on tmp_path / "brain", and the pin it is."""
    return pin(tmp_path / "brain", fake_claude)


async def unedited() -> SettingsEdited:
    """Settings a run's start watches that are never edited."""
    await asyncio.Event().wait()
    raise AssertionError("an event nothing sets was set")


def clock_smart_turn(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pipecat's Smart Turn analyzer keeps the speech it judges, and times its verdict, by a clock of the test's, in place of
    the `time` module's clocks."""
    clock = VirtualClock()
    monkeypatch.setattr(base_smart_turn, "time", SimpleNamespace(monotonic=clock.now, perf_counter=clock.now))


def hearing_with(
    turn_detector: TurnDetector, woken: WakeWordDetector
) -> Callable[[], AbstractAsyncContextManager[tuple[TurnDetector, WakeWordDetector]]]:
    """The desk driver's models, already loaded: `turn_detector` for Silero and Smart Turn, and `woken` for the wake word."""

    @asynccontextmanager
    async def hearing() -> AsyncGenerator[tuple[TurnDetector, WakeWordDetector]]:
        yield turn_detector, woken

    return hearing


class ScriptedEars:
    """The models, as a script: each buffer of audio names the detector's state, and the verdicts are given in turn."""

    def __init__(self, verdicts: Sequence[bool]) -> None:
        self._verdicts = list(verdicts)
        self.cleared = 0
        self.resets = 0
        # Set to keep Smart Turn thinking until it is let go, as audio goes on being heard.
        self.thinking: asyncio.Event | None = None
        # Set once Smart Turn has been asked, so a test waits on that and not on time passing.
        self.judging = asyncio.Event()
        # Each verdict given, in turn.
        self.given = list[Verdict]()

    async def detect(self, audio: bytes) -> VADState:
        return {b"q": VADState.QUIET, b"s": VADState.STARTING, b"S": VADState.SPEAKING, b"x": VADState.QUIET}[audio]

    def heard(self, audio: bytes, speech: bool) -> bool:
        # b"x" is quiet run past Smart Turn's stop_secs.
        return audio == b"x"

    async def judge(self) -> Verdict:
        self.judging.set()
        if self.thinking is not None:
            await self.thinking.wait()
        complete = self._verdicts.pop(0)
        # Each verdict's silences are its own, so what is said of a verdict is that verdict's alone.
        nth = len(self.given) + 1
        self.given.append(
            Verdict(
                complete=complete,
                metrics=TurnMetrics(probability=0.9 if complete else 0.1, inference_ms=40.0),
                trailing_silence_secs=0.1 * nth,
                judged_silence_secs=0.01 * nth,
            )
        )
        return self.given[-1]

    def clear(self) -> None:
        self.cleared += 1

    def reset(self) -> None:
        self.resets += 1
