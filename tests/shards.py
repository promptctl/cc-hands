"""Which tests one CI job runs when the suite is cut across jobs: `--shard=K/N` keeps the tests the Kth of N shards holds.

A shard is a job, and a job's time is its tests' seconds plus a fixed cost the tests do not control (workflows' headers), so
the cut is made to give every job the same seconds. The partition is longest-processing-time packing over what each test
cost on CI (tests/shard-costs.json), and it is a pure function of the collected test ids and that file: every job of a commit
computes it alone, and each test runs in exactly one job when the N of them collected the same ids, which each job records a
digest of (`DIGEST`) for test.yml's verdict to hold them to (tests/agreement.py). A stale file loses no test: it unbalances the
shards, which each prints the packed seconds of beside what it cost.

The cost model: a test costs its call and teardown; a module's fixtures cost their setup once to each shard that holds any of
its tests; and a module is cut across shards only when it is more than a share, since a cut pays its setup again.

    uv run python tests/shards.py JOBLOG... > tests/shard-costs.json
    uv run python tests/shards.py --listed 0 --onto tests/shard-costs-outside.json JOBLOG... > costs && mv costs tests/shard-costs-outside.json

The outside layer's file (OUTSIDE_COSTS) names every test a run measured, since its tests are few and slow and a job holds only a
handful: one it does not name yet costs the mean of those it does, a module's setup the same, and outside.yml's jobs are planned
from it (tests/outside_jobs.py). Each run is folded onto it (`--onto`, `most`), so a price is the most any run has measured.

JOBLOG is the text of a CI job whose log holds tests/costs.py's report (`gh run view --job <id> --log`), and a log with no row
of it is refused by name; a test costs the most any log gives it, so the shards hold on a slow runner too, and a test that
failed in it is no row, since its seconds are its failure's.
"""

import argparse
import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Self

import pytest
from agreement import digest
from costs import module, rows

from hands.voice.hub import Group

COSTS = Path(__file__).with_name("shard-costs.json")
# What the outside layer's tests cost, every one a run measured listed: a new one costs their mean until a run measures it.
OUTSIDE_COSTS = Path(__file__).with_name("shard-costs-outside.json")
# A test is named in the file from this many seconds; the ones under it cost what the rest of them did on average.
LISTED = 0.05
# A test of this many seconds the file does not name makes the shard's summary say the file is stale, and a test that ran this
# many seconds past its price in the file is named there as one that has grown.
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
class Costs:
    tests: Mapping[str, float]
    setups: Mapping[str, float]
    # What a test, and a module's setup, that the file does not name cost (costs_from).
    fallback: float
    setup_fallback: float

    @classmethod
    def load(cls, path: Path) -> Self:
        try:
            data = json.loads(path.read_text())
            seconds = [data["fallback"], data["setup_fallback"], *data["tests"].values(), *data["setups"].values()]
            if not all(
                isinstance(each, (int, float)) and not isinstance(each, bool) and math.isfinite(each) and each >= 0
                for each in seconds
            ):
                raise ValueError(
                    "the fallbacks, and each test's and each module's setup, are seconds: numbers from 0, and nothing else"
                )
            return cls(**data)
        except (ValueError, KeyError, TypeError, AttributeError) as error:
            raise ValueError(f"{path}: {type(error).__name__}: {error}") from error

    def of(self, test: str) -> float:
        return self.tests.get(test, self.fallback)

    def setup(self, name: str) -> float:
        return self.setups.get(name, self.setup_fallback)


@dataclass(frozen=True)
class Packed:
    tests: frozenset[str]
    seconds: float


def partition(tests: Sequence[str], costs: Costs, total: int) -> list[Packed]:
    """A module whose tests and setup are no more than a share is one unit, and a bigger one is a unit per test. Each unit,
    costliest first, goes where its shard's load after it is least, its module's setup counted where the shard does not pay
    it yet: so a cut module's tests go where its setup is paid as far as the balance allows."""
    by_module: dict[str, list[str]] = defaultdict(list)
    for test in sorted(set(tests)):
        by_module[module(test)].append(test)
    share = (
        sum(costs.of(test) for held in by_module.values() for test in held)
        + sum(costs.setup(name) for name in by_module)
    ) / total
    units: list[tuple[float, str, list[str]]] = []
    for name, held in by_module.items():
        whole = costs.setup(name) + sum(costs.of(test) for test in held)
        units += [(whole, name, held)] if whole <= share else [(costs.of(test), name, [test]) for test in held]
    loads = [0.0] * total
    kept: list[set[str]] = [set() for _ in loads]
    holding: list[set[str]] = [set() for _ in loads]
    for _, name, held in sorted(units, key=lambda unit: (-unit[0], unit[2][0])):
        cost = sum(costs.of(test) for test in held)
        # The load each shard would have with this unit on it: its module's setup is paid once per shard that holds it.
        after = [loads[each] + cost + (0.0 if name in holding[each] else costs.setup(name)) for each in range(total)]
        shard = min(range(total), key=after.__getitem__)
        loads[shard] = after[shard]
        holding[shard].add(name)
        kept[shard].update(held)
    return [Packed(frozenset(held), seconds) for held, seconds in zip(kept, loads, strict=True)]


@dataclass
class Sharding:
    """The plugin of a run that is one shard of the suite. It runs after every other hook that drops tests, so the partition
    is of the tests this run would have run whole."""

    shard: Shard
    # The cost file the shard is packed by, which the summary names where it says the file is stale.
    file: Path
    costs: Costs = field(init=False)
    # None until the collection is cut: a run that stops in collection has packed nothing, and says so by printing no panel.
    packed: Packed | None = None
    digest: str = ""
    spent: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    setups: dict[str, float] = field(default_factory=lambda: defaultdict(float))

    def __post_init__(self) -> None:
        self.costs = Costs.load(self.file)

    @pytest.hookimpl(trylast=True)
    def pytest_collection_modifyitems(self, config: pytest.Config, items: list[pytest.Item]) -> None:
        ids = [item.nodeid for item in items]
        self.digest = digest(ids)
        # [LAW:single-enforcer] "each test is in exactly one shard" holds when every job of a collection collected these same
        # ids: the jobs record the digest, and the verdict holds them to one in each collection, the groups of weights named
        # sorted and the paths given (tests/agreement.py).
        weights: frozenset[Group] | None = config.getoption("weights", None)
        config.cache.set(
            DIGEST,
            {
                "shard": self.shard.index,
                "total": self.shard.total,
                "digest": self.digest,
                "weights": None if weights is None else sorted(weights),
                "paths": sorted(config.args),
            },
        )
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
        """[LAW:nothing-unseen] what the shard cost against what it was packed at, setups and all; the tests that ran past
        their price, most past first, which a session bounded by the prices (tests/outside_jobs.py) ran out on; and the tests
        and modules that are slow and are not in the file: it is stale, and `uv run python tests/shards.py` writes it from
        these jobs' logs."""
        terminalreporter.section(f"shard {self.shard}")
        if self.packed is None:
            terminalreporter.line(self.uncut)
            return
        terminalreporter.line(
            f"setup, call and teardown: {sum(self.setups.values()) + sum(self.spent.values()):.1f} s, packed at {self.packed.seconds:.1f} s"
        )
        grown = {
            test: seconds - self.costs.tests[test]
            for test, seconds in self.spent.items()
            if test in self.costs.tests and seconds - self.costs.tests[test] >= UNPRICED
        }
        for test in sorted(grown, key=lambda test: (-grown[test], test)):
            terminalreporter.line(
                f"cost {self.spent[test]:.1f} s, {grown[test]:.1f} s past its price in tests/{self.file.name}: {test}"
            )
        for test in sorted(
            test for test, seconds in self.spent.items() if seconds >= UNPRICED and test not in self.costs.tests
        ):
            terminalreporter.line(f"cost {self.spent[test]:.1f} s and not in tests/{self.file.name}: {test}")
        for name in sorted(
            name for name, seconds in self.setups.items() if seconds >= UNPRICED and name not in self.costs.setups
        ):
            terminalreporter.line(f"setup cost {self.setups[name]:.1f} s and not in tests/{self.file.name}: {name}")


def costs_from(logs: Mapping[str, str], listed: float = LISTED) -> Costs:
    """The most any log gives each test, and the most any gives each module's setup. `logs` is each log's text by its name. A
    test is named in the result from `listed` seconds."""
    tests: dict[str, float] = defaultdict(float)
    setups: dict[str, float] = defaultdict(float)
    if not logs:
        raise ValueError("no log was given")
    for name, log in logs.items():
        found = rows(log)
        # [LAW:no-silent-failure] a log with no row is an expired log, a wrong job or a format the reader does not know: from it
        # every test costs the same, and the packing puts them all in one shard.
        if not found:
            raise ValueError(f"{name} holds no row of tests/costs.py's report")
        for cost in found:
            tests[cost.test] = max(tests[cost.test], cost.call + cost.teardown)
        by_module: dict[str, float] = defaultdict(float)
        for cost in found:
            by_module[cost.module] += cost.setup
        for each, seconds in by_module.items():
            setups[each] = max(setups[each], seconds)
    # A test the file does not name costs the mean of the ones it folds into that price, or of every one when it names them
    # all (the outside layer's), and a module's setup the same of the setups: a new one is packed as an average one, never as
    # one that costs no time.
    return Costs(
        {test: round(seconds, 2) for test, seconds in sorted(tests.items()) if seconds >= listed},
        {name: round(seconds, 2) for name, seconds in sorted(setups.items()) if seconds >= listed},
        folded_mean(list(tests.values()), listed),
        folded_mean(list(setups.values()), listed),
    )


def most(kept: Costs, measured: Costs) -> Costs:
    """[LAW:one-source-of-truth] a test is priced at the most any run measured it: the larger of the file's price and the
    logs' for each test, each module's setup and each fallback, so a run folded onto the file never prices anything below
    what an earlier run measured, and no one has to gather every earlier run's logs to keep it."""
    return Costs(
        {
            test: max(kept.tests.get(test, 0.0), measured.tests.get(test, 0.0))
            for test in sorted({*kept.tests, *measured.tests})
        },
        {
            name: max(kept.setups.get(name, 0.0), measured.setups.get(name, 0.0))
            for name in sorted({*kept.setups, *measured.setups})
        },
        max(kept.fallback, measured.fallback),
        max(kept.setup_fallback, measured.setup_fallback),
    )


def folded_mean(seconds: list[float], listed: float) -> float:
    """The mean of the seconds under `listed`, which a cost file folds into one price, or of all of them when it folds none."""
    folded = [each for each in seconds if each < listed] or seconds
    return round(sum(folded) / len(folded), 4)


class Chosen(argparse.Namespace):
    """The command line's logs, the seconds a test is named in the file from, and the cost file the logs are folded onto."""

    listed: float
    logs: list[str]
    onto: Path | None


if __name__ == "__main__":
    arguments = argparse.ArgumentParser(description="The cost file of CI job logs, on stdout.")
    _ = arguments.add_argument(
        "--listed", type=float, default=LISTED, metavar="SECONDS", help="name each test from this many seconds"
    )
    _ = arguments.add_argument(
        "--onto", type=Path, metavar="FILE", help="fold the logs onto this cost file: each price the most either gives"
    )
    _ = arguments.add_argument("logs", nargs="+", metavar="JOBLOG")
    chosen = arguments.parse_args(namespace=Chosen())
    measured = costs_from({each: Path(each).read_text(encoding="utf-8-sig") for each in chosen.logs}, chosen.listed)
    costs = measured if chosen.onto is None else most(Costs.load(chosen.onto), measured)
    print(json.dumps(asdict(costs), indent=1, sort_keys=True))
