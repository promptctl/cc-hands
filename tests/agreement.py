"""Whether CI's jobs ran what they were to run between them, each test in exactly one of them, for the verdict of a run.

test.yml's unit shards each cut the collection alone (tests/shards.py), so a collection that differs between jobs loses or
doubles a test and no job fails: each shard records its number, the number of shards, and a digest of the test ids it
collected, and the verdict holds what they recorded to one.

outside.yml's jobs each run the tests a plan gave them (tests/outsideplan.py), so a test the plan gave no job, or one whose
job never reached it, is a test no job failed: each job keeps its report log, and the verdict holds every test of the plan to
exactly one outcome among them (tests/reportlogs.py), naming each test with none, each with two, each that failed, each
its job's deadline stopped (tests/timeouts.py) and each its log ends inside. It names too each test the plan gave a job of
its own for being more than half a job's test window (tests/planfile.py).

    python3 tests/agreement.py shards RECORD...
    python3 tests/agreement.py outside PLAN REPORTLOG...

It reads only the standard library and its own directory's modules that do, since the verdict job runs on a runner with no
environment built.
"""

import hashlib
import json
import sys
from collections import defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import planfile
import reportlogs
from planfile import Plan


def digest(ids: Iterable[str]) -> str:
    return hashlib.sha256("\n".join(sorted(set(ids))).encode()).hexdigest()


def held_to_one(records: Mapping[str, Mapping[str, Any]]) -> None:
    """Raise unless `records`, each shard's by its name, are every shard of one run, each once, and one digest."""
    if not records:
        raise ValueError("no shard recorded what it collected")
    totals = {record["total"] for record in records.values()}
    shards = sorted(record["shard"] for record in records.values())
    if len(totals) != 1 or shards != list(range(1, next(iter(totals)) + 1)):
        raise ValueError(f"the shards that recorded are {shards} of {sorted(totals)}, not each of 1 to N once")
    if len({record["digest"] for record in records.values()}) != 1 or not all(
        record["digest"] for record in records.values()
    ):
        listing = "\n".join(
            f"{name}: shard {record['shard']} collected {record['digest'] or 'nothing'}"
            for name, record in sorted(records.items())
        )
        raise ValueError(f"the shards collected different tests, so one may run in none:\n{listing}")


def ran_as_planned(plan: Plan, logs: Mapping[str, str]) -> list[str]:
    """What keeps `logs`, each job's report log by its name, from being every test of `plan` passed in exactly one job:
    one line a test, for each test with no outcome, with outcomes in two jobs, that failed, that the deadline stopped,
    that its log ends inside, or that no job was to run, each named by the job the plan gave it. [LAW:nothing-unseen]
    every such test is named, not the first, and a test with no outcome says whether its job stopped at its deadline
    before reaching it."""
    where: dict[str, list[tuple[str, reportlogs.Came]]] = defaultdict(list)
    for name, log in logs.items():
        for test, tested in reportlogs.read(log).tests.items():
            where[test].append((name, tested.came))
    jobs = {test: job.name for job in plan.jobs for test in job.tests}
    stopped = {jobs.get(test, name) for test, each in where.items() for name, came in each if came == "unfinished"}
    came_to = {
        "failed": "failed in {}",
        "unfinished": "not finished on its runner by the deadline of {}",
        "cut off": "cut off in {}: its report log ends inside it",
    }
    return [
        *(
            f"{test}: not started: {jobs[test]} stopped at its deadline before it"
            if jobs.get(test) in stopped
            else f"{test}: no outcome: {jobs.get(test, 'no job, planned to run it,')} reports none"
            for test in plan.collection
            if test not in where
        ),
        *(
            f"{test}: reported by {', '.join(name for name, _ in each)}"
            for test, each in sorted(where.items())
            if len(each) > 1
        ),
        *(
            f"{test}: {said.format(jobs.get(test, name))}"
            for said_of, said in came_to.items()
            for test, each in sorted(where.items())
            for name, came in each
            if came == said_of
        ),
        *(
            f"{test}: in no job's plan, reported by {each[0][0]}"
            for test, each in sorted(where.items())
            if test not in set(plan.collection)
        ),
        *(
            f"{test}: {job.packed:.1f} s with its module's setup, more than the half window of {job.capacity:.1f} s a"
            " job is packed to: it ran in a job of its own, and is to be made cheaper"
            for job in plan.jobs
            if job.over_half
            for test in job.tests
        ),
    ]


if __name__ == "__main__":
    try:
        match sys.argv[1:]:
            case ["shards", *records]:
                held_to_one({each: json.loads(Path(each).read_text()) for each in records})
            case ["outside", plan, *logs]:
                if problems := ran_as_planned(
                    planfile.read(Path(plan).read_text()), {each: Path(each).read_text() for each in logs}
                ):
                    sys.exit("\n".join(problems))
            case other:
                sys.exit(
                    f"usage: agreement.py shards RECORD... | agreement.py outside PLAN REPORTLOG..., not {other!r}"
                )
    except (ValueError, KeyError, TypeError) as error:
        sys.exit(f"{type(error).__name__}: {error}")
