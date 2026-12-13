"""What an outside job spends of its minutes, and the jobs outside.yml runs for the outside tests to fit them.

A job pays for its checkout, environment and caches before its tests' step, the restore of the weights its tests load, the start
of uv and pytest inside the step, the session's fetches and the collection of its own modules, and after the session the stopped
test's release, the process's exit, the report and the post steps. Its session ends at a moment on the job's own clock (`ends`),
all its limit leaves after its first step once what follows the session is paid, so the session has whatever the job did not
spend before it, and tests/timeouts.py holds every test's setup and call to that end, and its teardown to the release past it:
a test that outgrew its price is stopped there and named, and the report still prints each finished test's seconds, where the
job's own limit would cancel everything and leave a cancellation to read.

A job collects only the modules it runs: each set of tests that load the same groups of weights is cut along module lines, whole
modules packed into as few jobs as hold them, and a module too big for one job cut by test across as few jobs as hold it, every
one of them collecting that module alone.

The plan packs each job's tests into the session a runner slow at everything would leave them. Every fixed cost is the median
the runs docs/testing.md names measured, where it also says which step times each one is, and MARGIN covers a runner slower than
the median at all of them at once. A test and a module's setup are priced at the most any run measured them
(tests/shard-costs-outside.json), and SLOWER covers a job whose tests all ran slower than that.

[LAW:one-source-of-truth] the jobs are planned as the run starts (`--outside-plan`, outside.yml's `plan` job), from the outside
tests the tree collects and their costs, so the workflow holds no copy of them that could part from the suite.
"""

import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import pytest
from caches import Cache, weights
from costs import module
from shards import OUTSIDE_COSTS, Costs, Shard, partition
from timeouts import RELEASE

from hands.voice.hub import Group

# Each outside test the run collected, by id, and the groups of weights it loads: conftest's collection writes it, whichever
# layer the run takes, and the plan reads it.
OUTSIDE_TESTS = pytest.StashKey[dict[str, frozenset[Group]]]()
# The limit every job is held to, in minutes: a job that does not fit is a slow job to make faster, not a limit to raise.
LIMIT = 5
# Seconds on a runner for each second of a fixed cost's median: the slowest job of runs 49155556398 and 49160007811 paid 1.23
# times the medians before its session.
MARGIN = 1.25
# Seconds a job's tests take for each second they are packed at: a job's session ran up to 1.36 times them (run 48012571705,
# cold), though each test and setup is priced at the most any run measured it.
SLOWER = 1.4
# The runner setting the job up, before its first step reads the job's clock (`--job-started`).
SETTING_UP = 1.0
# From the first step, the checkout, the environment (prepare), the testbed and the small caches: what a job pays before it
# restores weights.
BEFORE = 66.0
# What each group's restore adds to that: the cache of a group is as large as its weights.
RESTORING: Mapping[Group, float] = {"streaming": 38.5, "smart_turn": 1.5, "whisper": 30.0, "voiceprint": 2.0}
# The step's start to pytest's configuration, where the session's time starts to run: make, uv, and the imports of the suite's
# conftest.
STARTING = 24.2
# Inside the session, before the first test: the session's fetches and the collection of the job's own modules.
COLLECTING = 4.1
# After the stopped test's release, when a test runs into the session's end: pytest's summary, the process's exit, the cost
# report, the upload and the post steps.
EXITING = 25.0
# The seconds after a job's first step by which its session ends: what LIMIT leaves once the job's setting up and what follows
# the session are paid at MARGIN, and the release a stopped test's teardown is given past it (tests/timeouts.py), which is a
# bound and so no slower on a slow runner.
ENDING = LIMIT * 60 - (SETTING_UP + EXITING) * MARGIN - RELEASE


def restoring(held: frozenset[Group]) -> float:
    return sum(RESTORING[group] for group in held)


def ends(started: float) -> float:
    """[LAW:one-source-of-truth] the moment a job's session ends, on the clock its first step read `started` from: ENDING
    after it. Whatever the job spent before its session, quick or slow, the session has the rest, and a session that ends
    there leaves the job its teardown, its report and its post steps inside LIMIT."""
    return started + ENDING


def session(held: frozenset[Group]) -> int:
    """The seconds of session the plan packs a job's tests into: what ENDING leaves once everything the job spends before its
    session is paid at MARGIN, to the whole second below. A runner quicker than that at them gives the session more (`ends`)."""
    return math.floor(ENDING - (BEFORE + restoring(held) + STARTING) * MARGIN)


def room(held: frozenset[Group]) -> float:
    """The priced seconds of setups and tests a job's session holds once it has fetched and collected, each at SLOWER."""
    return (session(held) - COLLECTING * MARGIN) / SLOWER


def needed(costs: Costs, test: str) -> float:
    """The priced seconds `test` needs of a job: its price and its module's setup, which the job pays before it."""
    return costs.setup(module(test)) + costs.of(test)


def given(costs: Costs, test: str) -> float:
    """[LAW:one-source-of-truth] the seconds of its job's session the plan gives `test`: what it needs, at SLOWER, which a
    quarantined test is held to (conftest), so its flake cannot spend the time of the tests after it."""
    return needed(costs, test) * SLOWER


@dataclass(frozen=True)
class Entry:
    """A job of outside.yml's `tests`: the tests of `paths` that load exactly the groups `weights`, cut as `shard`."""

    weights: tuple[Group, ...]
    paths: tuple[str, ...]
    shard: Shard

    def row(self) -> dict[str, object]:
        """The job as outside.yml's matrix gives it: the groups comma-joined, `none` for no group, the paths space-joined, and
        the cache of the weights it restores, none for a job whose tests load none."""
        held = frozenset(self.weights)
        cache = weights(held) if held else None
        return {
            "weights": ",".join(self.weights) or "none",
            "paths": " ".join(self.paths),
            "shard": str(self.shard),
            "cache_path": None if cache is None else "\n".join(cache.paths),
            "cache_key": None if cache is None else cache.key,
        }


def sized(tests_by_set: Mapping[frozenset[Group], Sequence[str]], costs: Costs) -> list[Entry]:
    """The jobs that run every test of each set once, each inside its session: whole modules packed into as few jobs as hold
    them, largest first into the first job with room (first-fit decreasing), and a module bigger than a job cut by test across
    the fewest that hold it."""
    entries: list[Entry] = []
    for held, tests in tests_by_set.items():
        names = tuple(sorted(held))
        fits = room(held)
        by_module: dict[str, list[str]] = defaultdict(list)
        for test in tests:
            by_module[module(test)].append(test)
        whole = {name: costs.setup(name) + sum(costs.of(test) for test in its) for name, its in by_module.items()}
        bins: list[tuple[float, list[str]]] = []
        for name in sorted(whole, key=lambda name: (-whole[name], name)):
            if whole[name] > fits:
                entries += cut(names, name, by_module[name], costs, fits)
                continue
            index = next((index for index, (load, _) in enumerate(bins) if load + whole[name] <= fits), len(bins))
            if index == len(bins):
                bins.append((0.0, []))
            load, packed = bins[index]
            bins[index] = (load + whole[name], [*packed, name])
        entries += [Entry(names, tuple(sorted(packed)), Shard(1, 1)) for _, packed in bins]
    return sorted(entries, key=lambda entry: (entry.weights, entry.paths, entry.shard.index))


def cut(names: tuple[Group, ...], name: str, tests: Sequence[str], costs: Costs, fits: float) -> list[Entry]:
    """A module too big for one job, cut by test (shards.partition) across the fewest jobs whose every one holds its share and
    the module's setup.

    [LAW:no-silent-failure] a test that does not fit a job with its module's setup is refused by name: no cut of the tests
    shortens its job, so it is a test to make cheaper."""
    if alone := [test for test in sorted(tests) if needed(costs, test) > fits]:
        raise ValueError(
            f"{alone} each need more than the {fits:.0f} priced seconds a {LIMIT}-minute job of the weights {list(names)} holds, with their module's setup: make them cheaper"
        )
    # One test a job always fits, so the count is found by len(tests) at the latest.
    total = next(
        total
        for total in range(2, len(tests) + 1)
        if all(packed.tests and packed.seconds <= fits for packed in partition(tests, costs, total))
    )
    return [Entry(names, (name,), Shard(index, total)) for index in range(1, total + 1)]


def planned(outside: Mapping[str, frozenset[Group]], costs: Costs) -> list[Entry]:
    """The jobs that run the `outside` tests, each id by the groups of weights it loads."""
    by_set: dict[frozenset[Group], list[str]] = defaultdict(list)
    for test, held in outside.items():
        by_set[held].append(test)
    return sized(by_set, costs)


def filled(entries: Sequence[Entry]) -> list[dict[str, str]]:
    """The cache of each set of weights `entries` restore, as outside.yml's `weights` jobs fill it: the groups, comma-joined,
    and the cache's paths and key."""
    held = sorted({entry.weights for entry in entries if entry.weights})
    caches: list[tuple[tuple[Group, ...], Cache]] = [(names, weights(frozenset(names))) for names in held]
    return [{"groups": ",".join(names), "path": "\n".join(cache.paths), "key": cache.key} for names, cache in caches]


def github_output(entries: Sequence[Entry]) -> str:
    """The plan as GITHUB_OUTPUT takes it: `tests`, the matrix of the test jobs, and `weights`, the caches the `weights` jobs
    fill, each a line of JSON."""
    return f"tests={json.dumps([entry.row() for entry in entries])}\nweights={json.dumps(filled(entries))}\n"


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--outside-plan",
        type=Path,
        required=True,
        metavar="PATH",
        help="append the outside jobs this run's collection asks for to PATH, as GITHUB_OUTPUT takes them: run with --collect-only",
    )


def pytest_collection_finish(session: pytest.Session) -> None:
    """[LAW:single-enforcer] the one place the outside jobs are planned, run as a plugin of its own (`-p outside_jobs`): from
    every outside test the run collected, whatever its layer takes, and what each costs."""
    # (pytest types an option's value as Any: --outside-plan parses to a Path)
    path = cast(Path, session.config.getoption("outside_plan"))
    with path.open("a") as output:
        _ = output.write(github_output(planned(session.config.stash[OUTSIDE_TESTS], Costs.load(OUTSIDE_COSTS))))
