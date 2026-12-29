"""What each test cost, read from the report log a run of the suite writes: the run, each module,
then each test, slowest first. CI prints this into the job's log, so `gh run view <id> --log` reads any run's, cancelled or
red ones too, and reading it starts nothing.

    python3 tests/costs.py [--summary] [LOG]

LOG is the report log to read: a bare pytest writes the one pyproject's addopts names, which is where no LOG looks, and each of
the Makefile's targets writes its own, which CI's cost report is given.
"""

import argparse
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Default report path for a plain pytest run. Make targets pass their own log paths.
REPORT_LOG = Path(".pytest_cache/report-log.jsonl")
# [LAW:single-enforcer] a test's row of the report below, and the one reader of it: a line of a job's log, whatever CI put before it.
ROW = re.compile(r"(\d+\.\d{3}) +(\d+\.\d{3}) +(\d+\.\d{3}) +(\d+\.\d{3})  (\S+\.py::.*)$")


def module(test: str) -> str:
    return test.partition("::")[0]


@dataclass(frozen=True)
class Cost:
    """One test's seconds by the phase it spent them in. Setup stands apart because a fixture shared by a module is charged
    to the first test that asks for it, and a test the run stopped inside has only the phases it finished."""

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


def report(log: str, *, summary: bool = False) -> str:
    """The report of a report log's text, which a cancelled run's pytest may still be writing: only a line its writer
    finished is a record, so a partial last line is one more way for the log to stop short."""
    records: list[dict[str, Any]] = [json.loads(line) for line in log.split("\n")[:-1]]
    phases: dict[str, dict[str, float]] = defaultdict(dict)
    for record in records:
        if record["$report_type"] == "TestReport":
            phases[record["nodeid"]][record["when"]] = record["duration"]
    costs = sorted(
        (Cost(test, **finished) for test, finished in phases.items()), key=lambda cost: cost.total, reverse=True
    )
    modules: dict[str, list[Cost]] = defaultdict(list)
    for cost in costs:
        modules[cost.module].append(cost)
    status = next((record["exitstatus"] for record in records if record["$report_type"] == "SessionFinish"), None)
    ended = "the log stops before the run ended" if status is None else f"the run ended with exit status {status}"
    total = seconds(costs)
    lines = [
        f"{len(costs)} tests, {total:.3f} s: {ended}",
        "",
        f"{'seconds':>9} {'share':>5} {'tests':>5}  module",
    ]
    by_cost = sorted(modules.items(), key=lambda item: seconds(item[1]), reverse=True)
    if summary:
        by_cost = by_cost[:10]
    for module, tests in by_cost:
        duration = seconds(tests)
        share = duration / total if total else 0
        lines.append(f"{duration:9.3f} {share:5.0%} {len(tests):5}  {module}")
    if summary:
        return "\n".join(lines) + "\n"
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


class Options(argparse.Namespace):
    log: Path = REPORT_LOG
    summary: bool = False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Report pytest phase costs from an existing report log.")
    _ = parser.add_argument("log", nargs="?", type=Path, default=REPORT_LOG)
    _ = parser.add_argument("--summary", action="store_true", help="show totals and the ten most expensive test modules")
    args = Options()
    _ = parser.parse_args(namespace=args)
    log = args.log
    # A run that ended before pytest started writes no log; the report names that rather than failing the step that reads it.
    if log.exists():
        print(report(log.read_text(), summary=args.summary), end="")
    else:
        print(f"no report log at {log}: the run wrote none")
