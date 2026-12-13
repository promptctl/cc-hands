"""Which tests one CI job runs when the suite is cut across jobs: `--shard=K/N` keeps the tests the Kth of N shards holds.

A shard is a job, and a job's time is its tests' seconds plus a fixed cost the tests do not control (workflows' headers), so
the cut is made to give every job the same seconds. The partition is longest-processing-time packing over what each test
typically costs on CI (tests/prices.py), and it is a pure function of the collected test ids and that list: every job of a commit
computes it alone, and each test runs in exactly one job when the N of them collected the same ids, which each job records a
digest of (`DIGEST`) for test.yml's verdict to hold them to (tests/agreement.py). A stale file loses no test: it unbalances the
shards, which each prints the packed seconds of beside what it cost.

The cost model is tests/prices.py's: a test costs its call and teardown; a module's fixtures cost their setup once to each
shard that holds any of its tests; and a module is cut across shards only when it is more than a share, since a cut pays
its setup again.
"""

import argparse
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Self

import pytest
from agreement import digest
from costs import module
from prices import Prices

# A test of this many seconds the price list does not name makes the shard's summary say the list is stale.
UNPRICED = 0.5
# The key of pytest's cache a run records the digest of the test ids it collected under: `.pytest_cache/v/shards/collected`.
DIGEST = "shards/collected"


class ShardError(argparse.ArgumentTypeError, ValueError):
    """A `--shard` that is not K/N: an ArgumentTypeError, so argparse prints its text instead of 'invalid parse value'."""


@dataclass(frozen=True)
class Shard:
    index: int
    total: int

    def __post_init__(self) -> None:
        if not 1 <= self.index <= self.total:
            raise ShardError(f"shard {self.index}/{self.total}: K is a number from 1 to N")

    @classmethod
    def parse(cls, text: str) -> Self:
        index, slash, total = text.partition("/")
        if not (slash and index.isdecimal() and total.isdecimal()):
            raise ShardError(f"--shard is K/N, as in 2/4, not {text!r}")
        return cls(int(index), int(total))

    def __str__(self) -> str:
        return f"{self.index}/{self.total}"


# The run that is not cut: the one of 1, which every inner session of a test runs as.
WHOLE = Shard(1, 1)


@dataclass(frozen=True)
class Packed:
    tests: frozenset[str]
    seconds: float


def partition(tests: Sequence[str], costs: Prices, total: int) -> list[Packed]:
    by_module: dict[str, list[str]] = defaultdict(list)
    for test in sorted(set(tests)):
        by_module[module(test)].append(test)
    share = (
        sum(costs.of(test) for held in by_module.values() for test in held)
        + sum(costs.setup(name) for name in by_module)
    ) / total
    units: list[tuple[float, list[str]]] = []
    for name, held in by_module.items():
        whole = costs.setup(name) + sum(costs.of(test) for test in held)
        units += [(whole, held)] if whole <= share else [(costs.of(test), [test]) for test in held]
    loads = [0.0] * total
    kept: list[set[str]] = [set() for _ in loads]
    holding: list[set[str]] = [set() for _ in loads]
    for _, held in sorted(units, key=lambda unit: (-unit[0], unit[1][0])):
        shard = min(range(total), key=lambda each: (loads[each], each))
        for test in held:
            if module(test) not in holding[shard]:
                holding[shard].add(module(test))
                loads[shard] += costs.setup(module(test))
            loads[shard] += costs.of(test)
            kept[shard].add(test)
    return [Packed(frozenset(held), seconds) for held, seconds in zip(kept, loads, strict=True)]


@dataclass
class Sharding:
    """The plugin of a run that is one shard of the suite. It runs after every other hook that drops tests, so the partition
    is of the tests this run would have run whole."""

    shard: Shard
    costs: Prices
    # None until the collection is cut: a run that stops in collection has packed nothing, and says so by printing no panel.
    packed: Packed | None = None
    digest: str = ""
    spent: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    setups: dict[str, float] = field(default_factory=lambda: defaultdict(float))

    @pytest.hookimpl(trylast=True)
    def pytest_collection_modifyitems(self, config: pytest.Config, items: list[pytest.Item]) -> None:
        ids = [item.nodeid for item in items]
        self.digest = digest(ids)
        # [LAW:single-enforcer] "each test is in exactly one shard" holds when every job collected these same ids: the jobs
        # record the digest, and test.yml's verdict holds them to one (tests/agreement.py).
        config.cache.set(DIGEST, {"shard": self.shard.index, "total": self.shard.total, "digest": self.digest})
        self.packed = packed = partition(ids, self.costs, self.shard.total)[self.shard.index - 1]
        kept = [item for item in items if item.nodeid in packed.tests]
        # [LAW:no-silent-failure] a shard with no test is a job that passes having run nothing.
        if items and not kept:
            raise pytest.UsageError(
                f"shard {self.shard} holds none of the {len(items)} tests collected: it is a shard of more jobs than there are tests"
            )
        config.hook.pytest_deselected(items=[item for item in items if item.nodeid not in packed.tests])
        items[:] = kept

    @property
    def uncut(self) -> str:
        return f"shard {self.shard}: not cut, the collection stopped before its tests were chosen"

    def pytest_report_collectionfinish(self, items: Sequence[pytest.Item]) -> str:
        if self.packed is None:
            return self.uncut
        return f"shard {self.shard}: {len(items)} tests, packed at {self.packed.seconds:.1f} s, of the ids digest {self.digest[:12]}"

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        if report.when == "setup":
            self.setups[module(report.nodeid)] += report.duration
        else:
            self.spent[report.nodeid] += report.duration

    def pytest_terminal_summary(self, terminalreporter: pytest.TerminalReporter) -> None:
        """[LAW:nothing-unseen] what the shard cost against what it was packed at, setups and all, and the tests and modules
        that are slow and are not in the file: it is stale, and `uv run python tests/prices.py` writes it from recent runs."""
        terminalreporter.section(f"shard {self.shard}")
        if self.packed is None:
            terminalreporter.line(self.uncut)
            return
        terminalreporter.line(
            f"setup, call and teardown: {sum(self.setups.values()) + sum(self.spent.values()):.1f} s, packed at {self.packed.seconds:.1f} s"
        )
        for test in sorted(
            test for test, seconds in self.spent.items() if seconds >= UNPRICED and test not in self.costs.tests
        ):
            terminalreporter.line(f"cost {self.spent[test]:.1f} s and not in tests/prices.json: {test}")
        for name in sorted(
            name for name, seconds in self.setups.items() if seconds >= UNPRICED and name not in self.costs.setups
        ):
            terminalreporter.line(f"setup cost {self.setups[name]:.1f} s and not in tests/prices.json: {name}")
