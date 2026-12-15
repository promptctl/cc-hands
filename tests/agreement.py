"""Whether CI's jobs ran what they were to run between them, each test in exactly one of them, for the verdict of a run.

test.yml's unit shards each cut the collection alone (tests/shards.py), so a collection that differs between jobs loses or
doubles a test and no job fails: each shard records its number, the number of shards, and a digest of the test ids it
collected, and the verdict holds what they recorded to one.

outside.yml's jobs each run the tests a plan gave them (tests/outsideplan.py), so a test the plan gave no job, or one whose
job never reached it, is a test no job failed: each job keeps its report log, and the verdict holds every test of the plan to
exactly one outcome among them (tests/reportlogs.py), naming each test with none, each with two, each that failed, each
its job's deadline stopped (tests/timeouts.py) and each its log ends inside. A job runs only its share of the tests it
collects from its modules, so a test the plan's collection lacks would run in no job, and no job would fail: each job
records the ids it collected, and the verdict names each the plan lacks, with every job that collected it. It names too
each test the plan gave a job of its own for being more than half a job's test window (tests/planfile.py).

    python3 tests/agreement.py shards RECORD...
    python3 tests/agreement.py outside PLAN REPORTLOG...

Each outside REPORTLOG is the one the Kth job of the plan kept, in a directory named `report-K` as outside.yml's artifacts
of them are, and is named by that job. The record of the ids the job collected is beside it, where the artifact keeps the
job's pytest cache's `COLLECTED`.

It reads only the standard library and its own directory's modules that do, since the verdict job runs on a runner with no
environment built.
"""

import hashlib
import json
import re
import sys
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, assert_never

import planfile
import reportlogs
from planfile import Plan

# The directory of the report log the Kth job of a plan kept: outside.yml's artifact of it, `report-K`.
REPORT = re.compile(r"report-(\d+)")
# The key of pytest's cache an outside job records the ids it collected from its modules under (tests/outsideplan.py):
# `.pytest_cache/v/outside/collected`, which the job's artifact keeps beside its report log, `.pytest_cache/` its root.
COLLECTED = "outside/collected"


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


def logged(plan: Plan, paths: Sequence[Path]) -> dict[str, Path]:
    """[LAW:parse-dont-validate] each of `paths`, a report log in its job's `report-K` directory, by the name of the job of
    `plan` it is the log of. One in no such directory, or of a job the plan does not have, is refused, naming it."""
    named: dict[str, Path] = {}
    for path in paths:
        match REPORT.fullmatch(path.parent.name):
            case re.Match() as found if 1 <= int(found[1]) <= len(plan.jobs):
                named[plan.jobs[int(found[1]) - 1].name] = path
            case _:
                raise ValueError(f"{path} is the report log of no job of the plan's {len(plan.jobs)}")
    return named


def recorded(logs: Mapping[str, Path]) -> dict[str, frozenset[str]]:
    """The ids each job of `logs`, its report log by its name, recorded it collected, read from beside its log. A job whose
    run ended before it chose its tests recorded none, and is not among them."""
    records = {name: log.parent / "v" / COLLECTED for name, log in logs.items()}
    return {name: collection(record.read_text()) for name, record in records.items() if record.exists()}


def collection(text: str) -> frozenset[str]:
    """[LAW:parse-dont-validate] the ids a job recorded it collected, a list of them as outsideplan.Job records it."""
    match json.loads(text):
        case [*ids]:
            return frozenset(planfile.strings(ids))
        case other:
            raise ValueError(f"a job's record of what it collected is a list of test ids, not {other!r}")


def said(came: reportlogs.Came, job: str) -> str | None:
    """[LAW:types-are-the-program] what the verdict says of a test that came to `came` in `job`, a match over every outcome
    a test comes to, so an outcome added to it is a type error here until its line is written: None where it is green."""
    match came:
        case "passed" | "skipped":
            return None
        case "failed":
            return f"failed in {job}"
        case "unfinished":
            return f"not finished by the deadline of {job}"
        case "cut off":
            return f"cut off in {job}: its report log ends inside it"
        case unknown:
            assert_never(unknown)


def ran_as_planned(plan: Plan, logs: Mapping[str, str], collected: Mapping[str, frozenset[str]]) -> list[str]:
    """What keeps `logs`, each job's report log by the name of the job of `plan` that kept it, and `collected`, the ids each
    job recorded it collected, from being every test the jobs collected passed in exactly one job of `plan`: one line a
    test, for each test with no outcome, with outcomes in two jobs, that failed, that the deadline stopped, that its log
    ends inside, or that a job collected and no job was to run, each named by the jobs of the plan; and a line for each job
    that kept a log and no record of what it collected. [LAW:nothing-unseen] every such test is named, not the first, and a
    test with no outcome says whether its job stopped at its deadline before reaching it."""
    where: dict[str, list[tuple[str, reportlogs.Tested]]] = defaultdict(list)
    for name, log in logs.items():
        for test, tested in reportlogs.read(log).tests.items():
            where[test].append((name, tested))
    # [LAW:single-enforcer] a test the plan's collection lacks is deselected by each job that collects it (outsideplan.Job),
    # so this is where it is named: once, with every job that collected it. A test a job ran it had collected.
    unplanned: dict[str, list[str]] = defaultdict(list)
    for name, ids in sorted(collected.items()):
        for test in sorted(ids.difference(plan.collection)):
            unplanned[test].append(name)
    jobs = {test: job.name for job in plan.jobs for test in job.tests}
    # The jobs the deadline stopped, whatever the test it stopped came to: none after it started.
    stopped = {name for each in where.values() for name, tested in each if tested.unfinished}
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
            f"{test}: {line}"
            for test, each in sorted(where.items())
            for name, tested in each
            if (line := said(tested.came, name)) is not None
        ),
        *(f"{test}: in no job's plan, collected by {', '.join(by)}" for test, by in sorted(unplanned.items())),
        *(
            f"{name}: kept no record of the tests it collected: its run ended before it chose them"
            for name in sorted(logs.keys() - collected.keys())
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
            case ["outside", plan_path, *logs]:
                plan = planfile.read(Path(plan_path).read_text())
                named = logged(plan, [Path(each) for each in logs])
                if problems := ran_as_planned(
                    plan, {name: path.read_text() for name, path in named.items()}, recorded(named)
                ):
                    sys.exit("\n".join(problems))
            case other:
                sys.exit(
                    f"usage: agreement.py shards RECORD... | agreement.py outside PLAN REPORTLOG..., not {other!r}"
                )
    except (ValueError, KeyError, TypeError) as error:
        sys.exit(f"{type(error).__name__}: {error}")
