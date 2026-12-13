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
    """One finished test's seconds by the phase it spent them in. Setup stands apart because a fixture shared by a module is
    charged to the first test that asks for it; a call its setup skipped or failed cost nothing."""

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


def report(log: str) -> str:
    """The report of a report log's text, which a cancelled run's pytest may still be writing: only a line its writer
    finished is a record, so a partial last line is one more way for the log to stop short."""
    records: list[dict[str, Any]] = [json.loads(line) for line in log.split("\n")[:-1]]
    phases: dict[str, dict[str, float]] = defaultdict(dict)
    failed: set[str] = set()
    for record in records:
        if record["$report_type"] == "TestReport":
            test: str = record["nodeid"]
            when: str = record["when"]
            duration: float = record["duration"]
            phases[test][when] = duration
            # A quarantined test's failure is pytest's expected failure: skipped, with why it was expected.
            if record["outcome"] == "failed" or (record["outcome"] == "skipped" and "wasxfail" in record):
                failed.add(test)
    # [LAW:nothing-unseen] a test is finished once its teardown is reported. What the one the run stopped inside cost, a step's
    # limit or a cancel ending it, is not known: it is named above the rows, and is none of them for a cost file to price it by.
    stopped = {test: finished for test, finished in phases.items() if "teardown" not in finished}
    # A test that failed, as expected or not, took what its failure took, a timeout's seconds or an early end: named above the
    # rows with them, and none of them, so a cost file read from a red run prices no test by its failure.
    lost = sorted(
        (Cost(test, **finished) for test, finished in phases.items() if test in failed and test not in stopped),
        key=lambda cost: cost.total,
        reverse=True,
    )
    costs = sorted(
        (Cost(test, **finished) for test, finished in phases.items() if test not in stopped and test not in failed),
        key=lambda cost: cost.total,
        reverse=True,
    )
    modules: dict[str, list[Cost]] = defaultdict(list)
    for cost in costs:
        modules[cost.module].append(cost)
    status = next((record["exitstatus"] for record in records if record["$report_type"] == "SessionFinish"), None)
    ended = "the log stops before the run ended" if status is None else f"the run ended with exit status {status}"
    lines = [f"{len(costs)} tests, {seconds(costs):.3f} s: {ended}"]
    lines += [
        f"stopped inside {test}, in its {'teardown' if 'call' in finished else 'call'} ({', '.join(f'{when} {spent:.3f} s' for when, spent in finished.items())})"
        for test, finished in stopped.items()
    ]
    lines += [f"failed after {cost.total:.3f} s, and no price: {cost.test}" for cost in lost]
    lines += ["", f"{'seconds':>9} {'share':>5} {'tests':>5}  module"]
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


if __name__ == "__main__":
    log = Path(sys.argv[1]) if len(sys.argv) > 1 else REPORT_LOG
    # A run that ended before pytest started writes no log; the report names that rather than failing the step that reads it.
    if log.exists():
        print(report(log.read_text()), end="")
    else:
        print(f"no report log at {log}: the run wrote none")
