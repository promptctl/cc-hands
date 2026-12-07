"""What an outside job spends of its minutes, and the shards outside.yml's matrix has to have for the tests to fit them.

A job pays for its checkout, environment and caches before its tests, the weights' restore for the groups its tests load, pytest's
collection and session start inside the tests' own step, and the report and the post steps after it. The step carries its own
limit, all the job's limit leaves it, so a test that outgrew its price ends the step and the report still names it, where the
job's limit would cancel everything and leave a cancellation to read. A set's shards are as few as hold each one's tests inside
that step.

Every number is the most outside.yml's dispatched runs measured, the slowest of their jobs: docs/testing.md says which runs, and
where each is read off a run.
tests/test_outside_jobs.py holds outside.yml's matrix to `sized` of the outside tests a run collects, and prints the one it asks for.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass

from shards import Costs, Packed, Shard, partition

from hands.voice.hub import Group

# The limit every job is held to, in minutes. A job pays as many as 4 of them besides its tests, so the limit decides how many jobs
# the tests take and how much of the runners' time goes to anything but tests: docs/testing.md has the measured tradeoff behind 10.
LIMIT = 10
# Checkout, the environment and the caches: what a job pays before it restores weights.
BEFORE = 98.0
# What each group's restore adds to that; the cache of a group is as large as its weights.
RESTORING: Mapping[Group, float] = {"streaming": 59.0, "smart_turn": 3.0, "whisper": 40.0, "voiceprint": 3.0}
# uv's start, pytest's collection of the whole suite and the session's fetches, inside the step, which every job pays whatever its
# shard holds.
COLLECTION = 73.0
# What a step takes to end after its limit, then what the cost report, the upload and the post steps take after the step.
ENDING = 15.0
AFTER = 21.0
# Seconds on a runner for each second a shard is priced at. The prices are the most any run of the cost file's logs gave, so this is
# the room beyond the slowest run seen.
SLOWDOWN = 1.3


def restoring(held: frozenset[Group]) -> float:
    return sum(RESTORING[group] for group in held)


def need(packed: float) -> float:
    """The seconds of step a shard priced at `packed` seconds needs: its tests on a slower runner than any seen, and the rest of
    the step."""
    return packed * SLOWDOWN + COLLECTION


def budget_of(held: frozenset[Group]) -> int:
    """The minutes of step a job leaves once it has paid for what comes before the step, the step's ending and what comes after
    it, to the whole minute below: GitHub cuts a step's limit to its whole minutes (run 45585411605 timed a step of 1.5 out
    after 1 minute and one of 2.5 after 2, the second as its tests had passed), so a fraction is time the step never has."""
    return math.floor((LIMIT * 60 - BEFORE - restoring(held) - ENDING - AFTER) / 60)


def fits(held: frozenset[Group], packed: Packed) -> bool:
    """Whether a shard of the tests that load `held` holds a test and fits its step: GitHub's job of a shard of none fails."""
    return bool(packed.tests) and need(packed.seconds) <= budget_of(held) * 60


@dataclass(frozen=True)
class Entry:
    """An entry of outside.yml's matrix: the shard of the tests that load the groups `weights`, and its step's minutes."""

    weights: frozenset[Group]
    shard: Shard

    def row(self) -> dict[str, object]:
        """The entry as outside.yml writes it, the groups sorted, `none` for none."""
        return {
            "weights": ",".join(sorted(self.weights)) or "none",
            "shard": str(self.shard),
            "budget": budget_of(self.weights),
        }

    def line(self) -> str:
        row = self.row()
        return f'          - {{ weights: "{row["weights"]}", shard: {row["shard"]}, budget: {row["budget"]} }}'


def sized(tests_by_set: Mapping[frozenset[Group], list[str]], costs: Costs) -> list[Entry]:
    """The fewest shards of each set of the tests that load those groups whose every one fits its step.

    [LAW:no-silent-failure] a test that does not fit a step alone is refused by name, since no cut of the tests shortens its job:
    a job longer than LIMIT is a budget brought to Brandon beside its reason and measured length, not an entry printed."""
    entries: list[Entry] = []
    for held, ids in sorted(tests_by_set.items(), key=lambda item: sorted(item[0])):
        if alone := [test for test in sorted(ids) if not fits(held, partition([test], costs, 1)[0])]:
            raise ValueError(
                f"{alone} each need more than the {budget_of(held)} minutes of step a {LIMIT}-minute job of the weights {sorted(held)} leaves, alone"
            )
        for total in range(1, len(ids) + 1):
            if all(fits(held, each) for each in partition(ids, costs, total)):
                entries += [Entry(held, Shard(index, total)) for index in range(1, total + 1)]
                break
        else:
            raise ValueError(
                f"no count of shards of the tests that load {sorted(held)} fits each one's tests in its step and holds one"
            )
    return entries
