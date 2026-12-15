"""What each test cost, read from the report log a run of the suite writes: the run, each module,
then each test, slowest first. CI prints this into the job's log, so `gh run view <id> --log` reads any run's, cancelled or
red ones too, and reading it starts nothing.

    uv run --no-sync python tests/costs.py [LOG]

LOG is the report log to read: a bare pytest writes the one pyproject's addopts names, which is where no LOG looks, and each of
the Makefile's targets writes its own, which CI's cost report is given.
"""

import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import reportlogs

# Default report path for a plain pytest run. Make targets pass their own log paths.
REPORT_LOG = Path(".pytest_cache/report-log.jsonl")
# [LAW:single-enforcer] a test's row of the report below, and the one reader of it: a line of a job's log, whatever CI put
# before it. A total marked `+` is a lower bound: the run's deadline stopped the test.
ROW = re.compile(r"(\d+\.\d{3})(\+?) +(\d+\.\d{3}) +(\d+\.\d{3}) +(\d+\.\d{3})  (\S+\.py::.*)$")
# [LAW:single-enforcer] the report's line of when the run's tests ran, from the first's start to the last's end in seconds
# since the epoch, and the one reader of it: what a job spent around its tests is read off it (tests/prices.py).
TESTS_RAN = re.compile(r"tests ran from (\d+\.\d{3}) to (\d+\.\d{3})$")


def module(test: str) -> str:
    return test.partition("::")[0]


@dataclass(frozen=True)
class Cost:
    """One test's seconds by the phase it spent them in, and whether the run's deadline stopped it (`stopped`), so that it
    costs at least these: a right-censored measurement. Setup stands apart because a fixture shared by a module is charged
    to the first test that asks for it."""

    test: str
    setup: float = 0.0
    call: float = 0.0
    teardown: float = 0.0
    stopped: bool = False

    @property
    def total(self) -> float:
        return self.setup + self.call + self.teardown

    @property
    def module(self) -> str:
        return module(self.test)


def seconds(costs: list[Cost]) -> float:
    return sum(cost.total for cost in costs)


def report(log: str) -> str:
    """The report of a report log's text (reportlogs.read). [LAW:no-silent-failure] a test the run's deadline stopped has
    a row like any, its total marked `+`: what it spent is less than what it costs, and the price list reads it as at least
    that (tests/prices.py), so a test the deadline stops in every run is still priced by what it spent. A test its log ends
    inside has no row, since the phase it was in reported nothing, and is named apart with what it finished."""
    read = reportlogs.read(log)
    costs = sorted(
        (
            Cost(
                tested.test,
                **{when: phase.duration for when, phase in tested.phases.items()},
                stopped=tested.unfinished,
            )
            for tested in read.tests.values()
            if tested.finished or tested.unfinished
        ),
        key=lambda cost: cost.total,
        reverse=True,
    )
    stopped = [
        *(
            f"stopped by the deadline inside {cost.test}: it costs at least the {cost.total:.3f} s its row, marked +, spent"
            for cost in costs
            if cost.stopped
        ),
        *(
            f"cut off inside {tested.test}, after"
            f" {', '.join(f'{when} {phase.duration:.3f} s' for when, phase in tested.phases.items())}"
            for tested in read.tests.values()
            if not (tested.finished or tested.unfinished)
        ),
    ]
    modules: dict[str, list[Cost]] = defaultdict(list)
    for cost in costs:
        modules[cost.module].append(cost)
    status = read.exitstatus
    ended = "the log stops before the run ended" if status is None else f"the run ended with exit status {status}"
    phases = [phase for tested in read.tests.values() for phase in tested.phases.values()]
    ran = (
        [f"tests ran from {min(each.start for each in phases):.3f} to {max(each.stop for each in phases):.3f}"]
        if phases
        else []
    )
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
        f"{cost.total:9.3f}{'+' if cost.stopped else ' '}{cost.setup:9.3f} {cost.call:9.3f} {cost.teardown:9.3f}  {cost.test}"
        for cost in costs
    ]
    return "\n".join(lines) + "\n"


def rows(text: str) -> list[Cost]:
    """The tests a text holds the report's rows of, which is what a job's log is: the other lines, and the rows a log
    that stopped short never printed, are not read."""
    return [
        Cost(found[6], float(found[3]), float(found[4]), float(found[5]), stopped=found[2] == "+")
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
