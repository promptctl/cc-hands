"""What an outside job spends of its minutes, and the jobs outside.yml's matrix has to have for the tests to fit them.

A job pays for its checkout, environment and caches before its tests' step, the restore of the groups of weights its tests
load, the start of uv and pytest inside the step, the session's fetches and the collection of its own modules, and after the step
the report and the post steps. Its tests' step is bounded in seconds by `--session-timeout`, which tests/timeouts.py holds every
test's setup and call to: a test that outgrew its price is stopped there and named, and the report still prints each finished
test's seconds, where the job's own limit would cancel everything and leave a cancellation to read.

A job collects only the modules it runs: each set of tests that load the same groups of weights is cut along module lines, whole
modules packed into as few jobs as hold them, and a module too big for one job cut by test across as few jobs as hold it, every
one of them collecting that module alone.

Every fixed cost is the median the runs docs/testing.md names measured, where it also says which step times each one is, and
MARGIN covers a runner slower than the median at all of them at once. A test and a module's setup are priced at the most any run
measured them (tests/shard-costs-outside.json), which is already the slowest runner's: so the margin is applied to the fixed
costs alone, and a slow runner is counted once. tests/test_outside_jobs.py holds outside.yml's matrix to `sized` of the outside
tests a run collects, and prints the one it asks for.
"""

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from costs import module
from shards import Costs, Shard, partition

from hands.voice.hub import Group

# The limit every job is held to, in minutes: a job that does not fit is a slow job to make faster, not a limit to raise.
LIMIT = 5
# Seconds on a runner for each second of a fixed cost's median: the slowest job of run 47809739124 paid 1.26 times the medians
# before its session (1.43 times on a job with no weights, whose fixed costs are smaller: about 40 s past them in either).
MARGIN = 1.25
# Setting up the job, the checkout, the environment (prepare), the testbed and the small caches: what a job pays before it
# restores weights.
BEFORE = 55.0
# What each group's restore adds to that: the cache of a group is as large as its weights.
RESTORING: Mapping[Group, float] = {"streaming": 51.0, "smart_turn": 2.0, "whisper": 33.0, "voiceprint": 2.0}
# The step's start to pytest's configuration, where `--session-timeout` starts counting: make, uv, and the imports of the
# suite's conftest.
STARTING = 25.0
# Inside the session, before the first test: the session's fetches and the collection of the job's own modules.
COLLECTING = 5.5
# After the session's bound, when a test runs into it: the bound firing in the middle of the test's work, the stopped test's
# teardown, the process's exit, the cost report, the upload and the post steps.
AFTER = 38.0


def restoring(held: frozenset[Group]) -> float:
    return sum(RESTORING[group] for group in held)


def session(held: frozenset[Group]) -> int:
    """The seconds a job's pytest session is given, `--session-timeout`: what LIMIT leaves once everything the job spends
    outside the session is paid at MARGIN, to the whole second below."""
    return math.floor(LIMIT * 60 - (BEFORE + restoring(held) + STARTING + AFTER) * MARGIN)


def room(held: frozenset[Group]) -> float:
    """The measured seconds of setups and tests a job's session holds once it has fetched and collected, at MARGIN."""
    return session(held) - COLLECTING * MARGIN


@dataclass(frozen=True)
class Entry:
    """An entry of outside.yml's matrix: the tests of `paths` that load exactly the groups `weights`, cut as `shard`."""

    weights: tuple[Group, ...]
    paths: tuple[str, ...]
    shard: Shard

    def row(self) -> dict[str, object]:
        """The entry as outside.yml writes it: the groups comma-joined, `none` for no group, and the paths space-joined."""
        return {
            "weights": ",".join(self.weights) or "none",
            "paths": " ".join(self.paths),
            "shard": str(self.shard),
            "session": session(frozenset(self.weights)),
        }

    def line(self) -> str:
        row = self.row()
        return f'          - {{ weights: "{row["weights"]}", paths: "{row["paths"]}", shard: {row["shard"]}, session: {row["session"]} }}'


def sized(tests_by_set: Mapping[frozenset[Group], Sequence[str]], costs: Costs) -> list[Entry]:
    """The jobs that run every test of each set once, each inside its session: whole modules packed into as few jobs as hold
    them, largest first into the first job with room (first-fit decreasing), and a module bigger than a job cut by test across
    the fewest that hold it."""
    entries: list[Entry] = []
    for held, tests in tests_by_set.items():
        weights = tuple(sorted(held))
        fits = room(held)
        by_module: dict[str, list[str]] = defaultdict(list)
        for test in tests:
            by_module[module(test)].append(test)
        whole = {name: costs.setup(name) + sum(costs.of(test) for test in its) for name, its in by_module.items()}
        bins: list[tuple[float, list[str]]] = []
        for name in sorted(whole, key=lambda name: (-whole[name], name)):
            if whole[name] > fits:
                entries += cut(weights, name, by_module[name], costs, fits)
                continue
            index = next((index for index, (load, _) in enumerate(bins) if load + whole[name] <= fits), len(bins))
            if index == len(bins):
                bins.append((0.0, []))
            load, names = bins[index]
            bins[index] = (load + whole[name], [*names, name])
        entries += [Entry(weights, tuple(sorted(names)), Shard(1, 1)) for _, names in bins]
    return sorted(entries, key=lambda entry: (entry.weights, entry.paths, entry.shard.index))


def cut(weights: tuple[Group, ...], name: str, tests: Sequence[str], costs: Costs, fits: float) -> list[Entry]:
    """A module too big for one job, cut by test (shards.partition) across the fewest jobs whose every one holds its share and
    the module's setup.

    [LAW:no-silent-failure] a test that does not fit a job with its module's setup is refused by name: no cut of the tests
    shortens its job, so it is a test to make cheaper."""
    if alone := [test for test in sorted(tests) if costs.setup(name) + costs.of(test) > fits]:
        raise ValueError(
            f"{alone} each need more than the {fits:.0f} s a {LIMIT}-minute job of the weights {list(weights)} holds, with their module's setup: make them cheaper"
        )
    # One test a job always fits, so the count is found by len(tests) at the latest.
    total = next(
        total
        for total in range(2, len(tests) + 1)
        if all(packed.tests and packed.seconds <= fits for packed in partition(tests, costs, total))
    )
    return [Entry(weights, (name,), Shard(index, total)) for index in range(1, total + 1)]
