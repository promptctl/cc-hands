"""Whether CI's jobs ran what they were to run between them, each test in exactly one of them, for the verdict of a run.

test.yml's unit shards each cut the collection alone (tests/shards.py), so a collection that differs between jobs loses or
doubles a test and no job fails: each shard records its number, the number of shards, and a digest of the test ids it
collected, and the verdict holds what they recorded to one.

outside.yml's jobs each run the tests a plan gave them (tests/outsideplan.py), so a test the plan gave no job, or one whose
job never reached it, is a test no job failed: each job keeps its report log, and the verdict holds every test of the plan to
exactly one outcome among them, naming each test with none, each with two, each that failed, and each its job's deadline
stopped (tests/timeouts.py). It names too each test the plan gave a job of its own for being more than half a job's test
window.

    python3 -I tests/agreement.py shards RECORD...
    python3 -I tests/agreement.py outside PLAN REPORTLOG...

It reads only the standard library, since the verdict job runs on a runner with no environment built.
"""

import hashlib
import json
import sys
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any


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


# The name tests/timeouts.py records its deadline's stop under on the reports of the test it stopped (timeouts.UNFINISHED),
# which this module, reading only the standard library, cannot import.
UNFINISHED = "timeouts.unfinished"
# How a test came out, by its phases' outcomes: the latest of these any phase came to. A test the deadline stopped is
# unfinished, whatever else it came to, since it did not run to its end.
OUTCOMES = ("passed", "failed", "unfinished")


def outcomes(log: str) -> dict[str, str]:
    """Each test a report log has a record of, and how it came out: unfinished if the job's deadline stopped it, else
    failed if any of its phases failed, else passed (a quarantined test's expected failure among them). Only a line its
    writer finished is a record."""
    found: dict[str, str] = {}
    for line in log.split("\n")[:-1]:
        record: dict[str, object] = json.loads(line)
        match record:
            case {
                "$report_type": "TestReport",
                "nodeid": str(test),
                "when": "setup" | "call" | "teardown",
                "outcome": str(outcome),
                "user_properties": [*properties],
            }:
                came = "unfinished" if [UNFINISHED, True] in properties else outcome
                found[test] = max(found.get(test, "passed"), came, key=OUTCOMES.index)
            case _:
                pass
    return found


def collection(plan: str) -> list[str]:
    """Every test a plan's text says was collected (tests/outsideplan.py)."""
    planned: dict[str, object] = json.loads(plan)
    match planned:
        case {"collection": [*tests]} if all(isinstance(test, str) for test in tests):
            return [str(test) for test in tests]
        case _:
            raise ValueError("a plan names every test collected, as `collection`")


def over_half(plan: str) -> list[str]:
    """Each test a plan's text gave a job of its own because, with its module's setup, it is more than half a job's test
    window (tests/outsideplan.py): the jobs packed past the half window they were to be packed to, since nothing joins
    one. Each fails the run though it ran, to be made cheaper: a runner that slows it twice over cancels its job."""
    planned: dict[str, list[dict[str, object]]] = json.loads(plan)
    match planned:
        case {"jobs": [*jobs]}:
            pass
        case _:
            raise ValueError("a plan names its jobs, as `jobs`")
    found: list[str] = []
    for job in jobs:
        match job:
            case {"tests": [*tests], "packed": float(packed), "capacity": float(capacity)}:
                found += [
                    f"{test}: {packed:.1f} s with its module's setup, more than the half window of {capacity:.1f} s "
                    "a job is packed to: it ran in a job of its own, and is to be made cheaper"
                    for test in tests
                    if packed > capacity
                ]
            case _:
                raise ValueError(f"a plan's job names its tests, what it was packed at and its capacity, not {job!r}")
    return found


def ran_as_planned(collection: Sequence[str], logs: Mapping[str, str]) -> list[str]:
    """What keeps `logs`, each job's report log by its name, from being every test of `collection` passed in exactly one
    job: one line a test, for each test with no outcome, with outcomes in two jobs, that failed, or that no job was to
    run. [LAW:nothing-unseen] every such test is named, not the first."""
    where: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for name, log in logs.items():
        for test, outcome in outcomes(log).items():
            where[test].append((name, outcome))
    planned = set(collection)
    return [
        *(f"{test}: no job reports it" for test in sorted(planned - set(where))),
        *(
            f"{test}: reported by {', '.join(name for name, _ in each)}"
            for test, each in sorted(where.items())
            if len(each) > 1
        ),
        *(
            f"{test}: failed in {name}"
            for test, each in sorted(where.items())
            for name, outcome in each
            if outcome == "failed"
        ),
        *(
            f"{test}: not finished on its runner by the deadline of {name}"
            for test, each in sorted(where.items())
            for name, outcome in each
            if outcome == "unfinished"
        ),
        *(
            f"{test}: in no job's plan, reported by {each[0][0]}"
            for test, each in sorted(where.items())
            if test not in planned
        ),
    ]


if __name__ == "__main__":
    command, *paths = sys.argv[1:]
    try:
        if command == "shards":
            held_to_one({each: json.loads(Path(each).read_text()) for each in paths})
        elif command == "outside":
            plan, *logs = paths
            text = Path(plan).read_text()
            if problems := [
                *ran_as_planned(collection(text), {each: Path(each).read_text() for each in logs}),
                *over_half(text),
            ]:
                sys.exit("\n".join(problems))
        else:
            sys.exit(f"usage: agreement.py shards RECORD... | agreement.py outside PLAN REPORTLOG..., not {command!r}")
    except (ValueError, KeyError, TypeError) as error:
        sys.exit(f"{type(error).__name__}: {error}")
