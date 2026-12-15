"""What a test, a module's setup and each phase of an outside job typically cost on CI: the one price list every cut of the
suite across CI's jobs is packed from, the unit layer's shards (tests/shards.py) and the outside layer's jobs
(tests/outsideplan.py). [LAW:one-source-of-truth] every price is the median of what recent complete runs measured, never a
maximum and never typed in: a test made cheaper is priced cheaper by the next recomputation, and a test that no longer
exists leaves the list.

    uv run python tests/prices.py [--runs N] [--branch WORKFLOW=BRANCH ...] > tests/prices.json

reads, with gh, the last N complete runs of test.yml and of outside.yml, each on its branch, master unless --branch names
another: each job's log, where tests/costs.py printed what each of its tests cost and when its tests ran, and each job's
steps, where it restored each speech model (a step named `Restore <model>`). So a branch that changes one workflow's tests
is priced from its own runs of that workflow and master's of the other. A test's price is its call and teardown; a module's setup is priced once to
each job that holds any of its tests, since a fixture shared by a module is set up once in each job that runs it.
"""

import argparse
import json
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
    """Each test's call and teardown, each module's setup in a job that holds it, what a test the list does not name costs
    (`fallback`), and an outside job's phases."""

    tests: Mapping[str, float]
    setups: Mapping[str, float]
    fallback: float
    phases: Phases

    @classmethod
    def load(cls, path: Path) -> Self:
        """[LAW:parse-dont-validate] the list at `path`, every price a number of seconds from 0, or an error naming the
        file."""
        try:
            data = cast(dict[str, object], json.loads(path.read_text()))
            phases = cast(dict[str, object], data["phases"])
            tests, setups = cast(dict[str, object], data["tests"]), cast(dict[str, object], data["setups"])
            restores = cast(dict[str, object], phases["restores"])
            if set(data) != {"tests", "setups", "fallback", "phases"} or set(phases) != {"before", "after", "restores"}:
                raise ValueError("a price list is its tests, setups, fallback and phases, and nothing else")
            values = [data["fallback"], phases["before"], phases["after"], *tests.values(), *setups.values()]
            values += restores.values()
            if not all(isinstance(each, int | float) and not isinstance(each, bool) and each >= 0 for each in values):
                raise ValueError("every price is a number of seconds from 0, and nothing else")
            return cls(
                cast(dict[str, float], tests),
                cast(dict[str, float], setups),
                cast(float, data["fallback"]),
                Phases(cast(float, phases["before"]), cast(float, phases["after"]), cast(dict[str, float], restores)),
            )
        except (ValueError, KeyError, TypeError, AttributeError) as error:
            raise ValueError(f"{path}: {type(error).__name__}: {error}") from error

    def of(self, test: str) -> float:
        return self.tests.get(test, self.fallback)

    def setup(self, module: str) -> float:
        return self.setups.get(module, 0.0)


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


def priced(jobs: Sequence[Job]) -> Prices:
    """The median of what `jobs` measured of each price. [LAW:no-silent-failure] no job with a test in its log, or no
    outside job that says when its tests ran, is an error naming what is missing: from nothing, every price is a guess."""
    tests: dict[str, list[float]] = defaultdict(list)
    setups: dict[str, list[float]] = defaultdict(list)
    before: list[float] = []
    after: list[float] = []
    restores: dict[str, list[float]] = defaultdict(list)
    for job in jobs:
        found = rows(job.log)
        by_module: dict[str, float] = defaultdict(float)
        for cost in found:
            tests[cost.test].append(cost.call + cost.teardown)
            by_module[cost.module] += cost.setup
        for module, seconds in by_module.items():
            setups[module].append(seconds)
        if job.outside and (spans := ran(job.log)):
            [(first, last)] = spans
            before.append(first - job.started - sum(job.restores.values()))
            after += [] if job.ended is None else [job.ended - last]
            for model, seconds in job.restores.items():
                restores[model].append(seconds)
    if not tests:
        raise ValueError("no job's log holds a row of tests/costs.py's report")
    if not before:
        raise ValueError("no outside job's log says when its tests ran (tests/costs.py's report)")
    if not after:
        raise ValueError("every outside job that ran its tests was cancelled: none says what a job spends after them")
    prices = {test: median(samples) for test, samples in sorted(tests.items())}
    quick = [seconds for seconds in prices.values() if seconds < LISTED]
    return Prices(
        {test: seconds for test, seconds in prices.items() if seconds >= LISTED},
        {module: median(samples) for module, samples in sorted(setups.items()) if median(samples) >= LISTED},
        round(statistics.median(quick), 4) if quick else 0.0,
        Phases(median(before), median(after), {model: median(samples) for model, samples in sorted(restores.items())}),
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
