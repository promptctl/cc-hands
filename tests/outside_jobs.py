"""What an outside job spends of its minutes, and the jobs outside.yml's matrix has to be for the tests to fit them.

A job pays for its checkout, environment and caches before its tests, the weights' restore for the groups its tests load, pytest's
collection and session start inside the tests' own step, and the report and the post steps after it. The step carries its own
limit, all the job's limit leaves it, so a test that outgrew its price ends the step and the report still names it, where the
job's limit would cancel everything and leave a cancellation to read. A set's shards are as few as hold each one's tests inside
that step.

Every number is the most outside.yml's dispatched runs measured (docs/testing.md says which runs), the slowest of their jobs.

    uv run python tests/outside_jobs.py     the matrix the cost file (tests/shard-costs-outside.json) asks for, as the entries of outside.yml
"""

import itertools
import math
import sys
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass

import pytest

from hands.voice import pins
from shards import OUTSIDE_COSTS, Costs, Shard, partition

# The limit every job is held to, in minutes. A job pays as many as 4 of them besides its tests, so the limit decides how many jobs
# the tests take and how much of the runners' time goes to anything but tests: docs/testing.md has the measured tradeoff behind 10.
LIMIT = 10
# Checkout, the environment and the caches: what a job pays before it restores weights.
BEFORE = 98.0
# What each group's restore adds to that; the cache of a group is as large as its weights.
RESTORING: Mapping[str, float] = {"streaming": 59.0, "smart_turn": 3.0, "whisper": 40.0, "voiceprint": 3.0}
# uv's start, pytest's collection of the whole suite and the session's fetches, inside the step, which every job pays whatever its
# shard holds.
COLLECTION = 73.0
# What a step takes to end after its limit, then what the cost report, the upload and the post steps take after the step.
ENDING = 15.0
AFTER = 21.0
# Seconds on a runner for each second a shard is priced at. The prices are the most any run of the cost file's logs gave, so this is
# the room beyond the slowest run seen.
SLOWDOWN = 1.3


def restoring(held: frozenset[str]) -> float:
    return sum(RESTORING[group] for group in held)


def need(packed: float) -> float:
    """The seconds of step a shard priced at `packed` seconds needs: its tests on a slower runner than any seen, and the rest of
    the step."""
    return packed * SLOWDOWN + COLLECTION


def budget_of(held: frozenset[str], limit: int) -> float:
    """The minutes of step a job of `limit` minutes leaves once it has paid for what comes before the step, the step's ending and
    what comes after it, to the half minute below: GitHub reads a limit as a number."""
    return math.floor((limit * 60 - BEFORE - restoring(held) - ENDING - AFTER) / 30) / 2


def limit_of(held: frozenset[str], packed: float) -> int:
    """The fewest minutes of job, from LIMIT, whose step holds a shard priced at `packed` seconds."""
    return next(limit for limit in itertools.count(LIMIT) if budget_of(held, limit) * 60 >= need(packed))


def alone(held: frozenset[str], test: str, costs: Costs) -> int:
    """The minutes of job a test needs on its own."""
    return limit_of(held, partition([test], costs, 1)[0].seconds)


@dataclass(frozen=True)
class Entry:
    weights: frozenset[str]
    shard: Shard
    limit: int

    @property
    def budget(self) -> float:
        return budget_of(self.weights, self.limit)

    def line(self) -> str:
        return f'          - {{ weights: "{",".join(sorted(self.weights)) or "none"}", shard: {self.shard}, budget: {self.budget}, limit: {self.limit} }}'


def allowed(held: frozenset[str], tests: frozenset[str], costs: Costs) -> int:
    """The minutes of job a shard may take: LIMIT, or the most the longest test it holds needs on its own, which is the reason a
    job runs past LIMIT: no cut of the tests makes it shorter."""
    return max([LIMIT, *(alone(held, test, costs) for test in tests)])


def sized(tests_by_set: Mapping[frozenset[str], list[str]], costs: Costs) -> list[Entry]:
    """The fewest shards of each set whose every job is inside what it is allowed."""
    entries: list[Entry] = []
    for held, ids in sorted(tests_by_set.items(), key=lambda item: sorted(item[0])):
        for total in range(1, len(ids) + 1):
            packed = partition(ids, costs, total)
            made = [Entry(held, Shard(index, total), limit_of(held, each.seconds)) for index, each in enumerate(packed, 1)]
            if all(entry.limit <= allowed(held, each.tests, costs) for entry, each in zip(made, packed)):
                entries += made
                break
    return entries


def collected() -> Mapping[frozenset[str], list[str]]:
    """The outside tests by the groups they load, as the unit run's collection finds them: it records them before its layer
    drops them, and fetches nothing, where the outside layer's would fetch every weight first."""
    found: dict[str, frozenset[str]] = {}

    class Grab:
        def pytest_collection_finish(self, session: pytest.Session) -> None:
            found.update(session.config.stash[sys.modules["conftest"].OUTSIDE_TESTS])

    pytest.main(["--layer=unit", "--collect-only", "-q", "-p", "no:randomly"], plugins=[Grab()])
    by_set: dict[frozenset[str], list[str]] = defaultdict(list)
    for test, groups in found.items():
        by_set[groups].append(test)
    return by_set


if __name__ == "__main__":
    assert set(RESTORING) == set(pins.GROUPS)
    wanted = sized(collected(), Costs.load(OUTSIDE_COSTS))
    print("--- matrix")
    for entry in wanted:
        print(entry.line())
    print(f"--- {len(wanted)} jobs, {sum(entry.limit for entry in wanted)} job minutes at most")
