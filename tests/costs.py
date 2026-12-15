"""What each test cost, read from the report log a run of the suite writes: the run, each module,
then each test, slowest first. CI prints this into the job's log, so `gh run view <id> --log` reads any run's, cancelled or
red ones too, and reading it starts nothing.

    uv run --no-sync python tests/costs.py [LOG]

LOG is the report log to read: a bare pytest writes the one pyproject's addopts names, which is where no LOG looks, and each of
the Makefile's targets writes its own, which CI's cost report is given.
"""

import json
import re
import sys
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from timeouts import UNFINISHED

# Default report path for a plain pytest run. Make targets pass their own log paths.
REPORT_LOG = Path(".pytest_cache/report-log.jsonl")
# [LAW:single-enforcer] a test's row of the report below, and the one reader of it: a line of a job's log, whatever CI put before it.
ROW = re.compile(r"(\d+\.\d{3}) +(\d+\.\d{3}) +(\d+\.\d{3}) +(\d+\.\d{3})  (\S+\.py::.*)$")
# [LAW:single-enforcer] the report's line of when the run's tests ran, from the first's start to the last's end in seconds
# since the epoch, and the one reader of it: what a job spent around its tests is read off it (tests/prices.py).
TESTS_RAN = re.compile(r"tests ran from (\d+\.\d{3}) to (\d+\.\d{3})$")


def module(test: str) -> str:
    return test.partition("::")[0]


@dataclass(frozen=True)
class Cost:
    """One finished test's seconds by the phase it spent them in. Setup stands apart because a fixture shared by a module
    is charged to the first test that asks for it."""

    test: str
    setup: float = 0.0
    call: float = 0.0
    teardown: float = 0.0

    @property
    def total(self) -> float:
        return self.setup + self.call + self.teardown

    @property
    def module(self) -> str:
        return module(self.test)


def seconds(costs: list[Cost]) -> float:
    return sum(cost.total for cost in costs)


def span(record: Mapping[str, object]) -> tuple[float, float] | None:
    """When the test phase a record reports started and stopped, in seconds since the epoch; none for any other record."""
    match record:
        case {"$report_type": "TestReport", "start": float(start), "stop": float(stop)}:
            return start, stop
        case _:
            return None


def report(log: str) -> str:
    """The report of a report log's text, which a cancelled run's pytest may still be writing: only a line its writer
    finished is a record, so a partial last line is one more way for the log to stop short. A test is finished once its
    teardown is reported, which pytest reports of every test it ends, whatever its outcome, unless the run's deadline
    stopped it (tests/timeouts.py). [LAW:one-source-of-truth] a test the run stopped inside, or the deadline stopped, is
    named apart, in a line no row reader takes: what it spent before the stop is less than what it costs, so it is never
    read as its price."""
    records: list[dict[str, Any]] = [json.loads(line) for line in log.split("\n")[:-1]]
    phases: dict[str, dict[str, float]] = defaultdict(dict)
    unfinished: set[str] = set()
    for record in records:
        match record:
            case {
                "$report_type": "TestReport",
                "nodeid": str(test),
                "when": str(when),
                "duration": float(duration),
                "user_properties": [*properties],
            }:
                phases[test][when] = duration
                if [UNFINISHED, True] in properties:
                    unfinished.add(test)
            case _:
                pass
    costs = sorted(
        (
            Cost(test, **finished)
            for test, finished in phases.items()
            if "teardown" in finished and test not in unfinished
        ),
        key=lambda cost: cost.total,
        reverse=True,
    )
    stopped = [
        f"stopped {'by the deadline ' if test in unfinished else ''}inside {test}, after"
        f" {', '.join(f'{when} {seconds:.3f} s' for when, seconds in spent.items())}"
        for test, spent in phases.items()
        if "teardown" not in spent or test in unfinished
    ]
    modules: dict[str, list[Cost]] = defaultdict(list)
    for cost in costs:
        modules[cost.module].append(cost)
    status = next((record["exitstatus"] for record in records if record["$report_type"] == "SessionFinish"), None)
    ended = "the log stops before the run ended" if status is None else f"the run ended with exit status {status}"
    spans = [each for record in cast(list[Mapping[str, object]], records) if (each := span(record)) is not None]
    ran = [f"tests ran from {min(spans)[0]:.3f} to {max(stop for _, stop in spans):.3f}"] if spans else []
    lines = [
        f"{len(costs)} tests, {seconds(costs):.3f} s: {ended}",
        *ran,
        *stopped,
        "",
        f"{'seconds':>9} {'share':>5} {'tests':>5}  module",
    ]
    for module, tests in sorted(modules.items(), key=lambda item: seconds(item[1]), reverse=True):
        lines.append(f"{seconds(tests):9.3f} {seconds(tests) / seconds(costs):5.0%} {len(tests):5}  {module}")
    lines += ["", f"{'total':>9} {'setup':>9} {'call':>9} {'teardown':>9}  test"]
    lines += [
        f"{cost.total:9.3f} {cost.setup:9.3f} {cost.call:9.3f} {cost.teardown:9.3f}  {cost.test}" for cost in costs
    ]
    return "\n".join(lines) + "\n"


def rows(text: str) -> list[Cost]:
    """The tests a text holds the report's rows of, which is what a job's log is: the other lines, and the rows a log
    that stopped short never printed, are not read."""
    return [
        Cost(found[5], float(found[2]), float(found[3]), float(found[4]))
        for line in text.splitlines()
        if (found := ROW.search(line))
    ]


def ran(text: str) -> list[tuple[float, float]]:
    """When the run of each report a text holds ran its tests, from the first's start to the last's end."""
    return [(float(found[1]), float(found[2])) for line in text.splitlines() if (found := TESTS_RAN.search(line))]


if __name__ == "__main__":
    log = Path(sys.argv[1]) if len(sys.argv) > 1 else REPORT_LOG
    # A run that ended before pytest started writes no log; the report names that rather than failing the step that reads it.
    if log.exists():
        print(report(log.read_text()), end="")
    else:
        print(f"no report log at {log}: the run wrote none")
