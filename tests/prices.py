"""What a test, a module's setup and each phase of an outside job typically cost on CI: the one price list every cut of the
suite across CI's jobs is packed from, the unit layer's shards (tests/shards.py) and the outside layer's jobs
(tests/outsideplan.py). [LAW:one-source-of-truth] every price is the median of what recent complete runs measured, never a
maximum and never typed in: a test made cheaper is priced cheaper by the next recomputation, and a test that no longer
exists leaves the list.

    uv run python tests/prices.py [--runs N] [--branch WORKFLOW=BRANCH ...] > tests/prices.json

reads, with gh, the last N complete runs of test.yml and of outside.yml, each on its branch, master unless --branch names
another: each job's log, where tests/costs.py printed what each of its tests cost and when its tests ran, and each job's
steps, where it restored each speech model (a step named `Restore <model>`). So a branch that changes one workflow's tests
is priced from its own runs of that workflow and master's of the other. A test's price is its call and teardown; a module's
setup is priced once to each job that holds any of its tests, since a fixture shared by a module is set up once in each job
that runs it; and each layer is priced from its own jobs, test.yml's the unit layer and outside.yml's the outside layer.
"""

import argparse
import json
import math
import statistics
import subprocess
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Self, cast

from costs import ran, rows

PRICES = Path(__file__).with_name("prices.json")
# A test is named in the list from this many seconds; the ones under it are priced at what they typically cost together.
LISTED = 0.05
# The prefix of the name of the step of an outside job that restores a speech model's cache: `Restore <model>`.
RESTORE = "Restore "
# The workflows whose runs are priced, each with whether its jobs are outside jobs, whose phases are priced.
WORKFLOWS = {"test.yml": False, "outside.yml": True}


@dataclass(frozen=True)
class Phases:
    """What an outside job typically spends around its tests: from its start to its first test, its models' restores left
    out (`before`); each model's restore, by the model's name (`restores`); and from its last test's end to its own end
    (`after`)."""

    before: float
    after: float
    restores: Mapping[str, float]


@dataclass(frozen=True)
class Prices:
    """What a layer's tests typically cost on CI: each test's call and teardown, each module's setup in a job that holds
    any of its tests, and what a test the list does not name costs (`fallback`)."""

    tests: Mapping[str, float]
    setups: Mapping[str, float]
    fallback: float

    def of(self, test: str) -> float:
        return self.tests.get(test, self.fallback)

    def setup(self, module: str) -> float:
        return self.setups.get(module, 0.0)


@dataclass(frozen=True)
class PriceList:
    """The price list: the unit layer's prices, which test.yml's shards are cut by; the outside layer's, which outside.yml's
    jobs are planned by; and an outside job's phases. [LAW:one-source-of-truth] a module that holds tests of both layers is
    set up for each in the jobs of its own, a unit job setting up what its unit tests ask for and an outside job what its
    outside tests do, so each layer's setups are priced from its own jobs alone."""

    unit: Prices
    outside: Prices
    phases: Phases

    @classmethod
    def load(cls, path: Path) -> Self:
        """[LAW:parse-dont-validate] the list at `path`, every price a finite number of seconds from 0, or an error naming
        the file."""
        try:
            # Each a mapping as the list's writer writes it, which the patterns below hold it to.
            written: dict[str, dict[str, object]] = json.loads(path.read_text())
            match written:
                case {"unit": unit, "outside": outside, "phases": phases} if len(written) == 3:
                    return cls(layer(unit), layer(outside), phased(phases))
                case _:
                    raise ValueError(
                        "a price list is the unit layer's prices, the outside layer's and an outside job's phases"
                    )
        except ValueError as error:
            raise ValueError(f"{path}: {error}") from error


def seconds(value: object) -> float:
    match value:
        case bool():
            raise ValueError(f"a price is a number of seconds, not {value!r}")
        case int() | float() as number if math.isfinite(number) and number >= 0:
            return float(number)
        case _:
            raise ValueError(f"a price is a finite number of seconds from 0, not {value!r}")


def each(written: object) -> dict[str, float]:
    match written:
        case dict():
            return {str(name): seconds(value) for name, value in cast(dict[object, object], written).items()}
        case _:
            raise ValueError(f"prices are seconds by name, not {written!r}")


def layer(written: Mapping[str, object]) -> Prices:
    match written:
        case {"tests": tests, "setups": setups, "fallback": fallback} if len(written) == 3:
            return Prices(each(tests), each(setups), seconds(fallback))
        case _:
            raise ValueError("a layer's prices are its tests, its setups and its fallback, and nothing else")


def phased(written: Mapping[str, object]) -> Phases:
    match written:
        case {"before": before, "after": after, "restores": restores} if len(written) == 3:
            return Phases(seconds(before), seconds(after), each(restores))
        case _:
            raise ValueError("an outside job's phases are before, after and its restores, and nothing else")


@dataclass(frozen=True)
class Job:
    """A job of a complete run, as its prices are read off it: its name, its log, when it started and when it ended of
    itself (seconds since the epoch), the seconds it spent restoring each model by the model's name, and whether it is an
    outside job, whose phases are priced. A job cancelled at its limit has no end of its own (`ended` is None): the tests
    it finished and its steps before them are measured, and what it spent after them is the cancel's."""

    name: str
    log: str
    started: float
    ended: float | None
    restores: Mapping[str, float]
    outside: bool


def median(samples: Sequence[float]) -> float:
    return round(statistics.median(samples), 2)


def priced(jobs: Sequence[Job]) -> PriceList:
    """The median of what `jobs` measured of each price, each layer's from its own jobs. [LAW:no-silent-failure] a layer
    with no job with a test in its log, or no outside job that says when its tests ran, is an error naming what is
    missing: from nothing, every price is a guess."""
    outside = [job for job in jobs if job.outside]
    return PriceList(
        layer_priced("unit", [job for job in jobs if not job.outside]),
        layer_priced("outside", outside),
        phases_of(outside),
    )


def layer_priced(name: str, jobs: Sequence[Job]) -> Prices:
    """The median of what `jobs`, the jobs of one layer, measured of each test and each module's setup."""
    tests: dict[str, list[float]] = defaultdict(list)
    setups: dict[str, list[float]] = defaultdict(list)
    for job in jobs:
        by_module: dict[str, float] = defaultdict(float)
        for cost in rows(job.log):
            tests[cost.test].append(cost.call + cost.teardown)
            by_module[cost.module] += cost.setup
        for module, seconds in by_module.items():
            setups[module].append(seconds)
    if not tests:
        raise ValueError(f"no {name} job's log holds a row of tests/costs.py's report")
    prices = {test: median(samples) for test, samples in sorted(tests.items())}
    quick = [seconds for seconds in prices.values() if seconds < LISTED]
    return Prices(
        {test: seconds for test, seconds in prices.items() if seconds >= LISTED},
        {module: median(samples) for module, samples in sorted(setups.items()) if median(samples) >= LISTED},
        round(statistics.median(quick), 4) if quick else 0.0,
    )


def phases_of(jobs: Sequence[Job]) -> Phases:
    """The median of what `jobs`, outside jobs, spent around their tests: a job whose log says nothing of when its tests
    ran ran none, and one cancelled at its limit spent what came after them on the cancel."""
    before: list[float] = []
    after: list[float] = []
    restores: dict[str, list[float]] = defaultdict(list)
    for job in jobs:
        match ran(job.log):
            case []:
                continue
            case [(first, last)]:
                before.append(first - job.started - sum(job.restores.values()))
                after += [] if job.ended is None else [job.ended - last]
                for model, seconds in job.restores.items():
                    restores[model].append(seconds)
            case spans:
                raise ValueError(
                    f"{job.name}'s log says its tests ran {len(spans)} times: an outside job runs them once"
                )
    if not before:
        raise ValueError("no outside job's log says when its tests ran (tests/costs.py's report)")
    if not after:
        raise ValueError("every outside job that ran its tests was cancelled: none says what a job spends after them")
    return Phases(
        median(before), median(after), {model: median(samples) for model, samples in sorted(restores.items())}
    )


def gh(*arguments: str) -> str:
    """What gh printed. [LAW:no-silent-failure] one that fails raises with what gh said of why."""
    done = subprocess.run(["gh", *arguments], capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(f"gh {' '.join(arguments)} exited {done.returncode}: {done.stderr.strip()}")
    return done.stdout


def epoch(stamp: str) -> float:
    return datetime.fromisoformat(stamp).timestamp()


def jobs_of(run: int, outside: bool) -> list[Job]:
    """Every job of `run` that ran, as its prices are read off it."""
    pages = gh("api", f"repos/{{owner}}/{{repo}}/actions/runs/{run}/jobs", "--paginate", "--jq", ".jobs[]")
    listed = [cast(dict[str, object], json.loads(line)) for line in pages.splitlines()]
    jobs: list[Job] = []
    for job in listed:
        steps = cast(list[dict[str, object]], job["steps"])
        # What a job ran is its steps: one cancelled before a runner took it, as fail-fast cancels a matrix's queued jobs,
        # has a start from GitHub but no step and no log, so it measured nothing.
        if job["conclusion"] not in ("success", "failure", "cancelled") or not steps:
            continue
        restores = {
            str(step["name"]).removeprefix(RESTORE): epoch(str(step["completed_at"])) - epoch(str(step["started_at"]))
            for step in steps
            if str(step["name"]).startswith(RESTORE) and step["conclusion"] == "success"
        }
        # A job's log holds the terminal's colours, which gh prints only when told to.
        log = gh("api", "--allow-escape-sequences", f"repos/{{owner}}/{{repo}}/actions/jobs/{job['id']}/logs")
        ended = None if job["conclusion"] == "cancelled" else epoch(str(job["completed_at"]))
        jobs.append(Job(str(job["name"]), log, epoch(str(job["started_at"])), ended, restores, outside))
    return jobs


def complete_runs(workflow: str, branch: str, count: int) -> list[int]:
    """The last `count` runs of `workflow` on `branch` that ran to their end, red ones included: a run cancelled part way
    prices only what it reached."""
    listed = cast(
        list[dict[str, object]],
        json.loads(
            gh(
                *("run", "list", "--workflow", workflow, "--branch", branch, "--status", "completed", "--limit", "50"),
                *("--json", "databaseId,conclusion"),
            )
        ),
    )
    return [cast(int, run["databaseId"]) for run in listed if run["conclusion"] in ("success", "failure")][:count]


def branched(text: str) -> tuple[str, str]:
    """A WORKFLOW=BRANCH of `--branch`. [LAW:parse-dont-validate] a workflow the list is not priced from is refused,
    naming the ones it is."""
    workflow, equals, branch = text.partition("=")
    if not (equals and branch and workflow in WORKFLOWS):
        raise argparse.ArgumentTypeError(f"WORKFLOW=BRANCH, WORKFLOW one of {', '.join(WORKFLOWS)}, not {text!r}")
    return workflow, branch


class Options(argparse.Namespace):
    runs: int = 5
    branch: Sequence[tuple[str, str]] = ()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    _ = parser.add_argument("--runs", type=int, help="how many complete runs of each workflow to read")
    _ = parser.add_argument(
        "--branch", type=branched, nargs="+", help="WORKFLOW=BRANCH: the branch whose runs of WORKFLOW are read"
    )
    options = parser.parse_args(namespace=Options())
    branches = dict.fromkeys(WORKFLOWS, "master") | dict(options.branch)
    read = [
        job
        for workflow, outside in WORKFLOWS.items()
        for run in complete_runs(workflow, branches[workflow], options.runs)
        for job in jobs_of(run, outside)
    ]
    # [LAW:nothing-unseen] what the list was read from, on stderr beside the list itself on stdout.
    print(
        f"read {len(read)} jobs of {branches}: {sum(bool(rows(job.log)) for job in read)} with tests", file=sys.stderr
    )
    print(json.dumps(asdict(priced(read)), indent=1, sort_keys=True))
