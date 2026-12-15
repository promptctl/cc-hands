"""The records of a report log, as pytest-reportlog writes them: each phase of a test, from its start to its stop in seconds
since the epoch, the outcome it came to and the user properties its report carried, and the session's start and end.
[LAW:one-source-of-truth] the one reader of a report log (`read`), which says what each test came to: what a job's tests
cost (tests/costs.py) and the outside run's verdict (tests/agreement.py) read a log through it, and the tests write the
records they read it from with `phase`.

It reads only the standard library, since the verdict job runs on a runner with no environment built."""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

# The name the run's deadline records its stop under on the reports of the test it stopped (tests/timeouts.py).
UNFINISHED = "timeouts.unfinished"

type When = Literal["setup", "call", "teardown"]
# What a test came to, by its phases: `unfinished` if the run's deadline stopped it, whatever else it came to, since it did
# not run to its end; `cut off` if its log ends inside it, as a job's does when it is cancelled or killed during the test;
# else `failed` if any phase failed, `skipped` if any was skipped (a quarantined test's expected failure among them), and
# `passed`.
type Came = Literal["passed", "skipped", "failed", "unfinished", "cut off"]


@dataclass(frozen=True)
class Phase:
    """One phase of a test as its report recorded it."""

    outcome: Literal["passed", "failed", "skipped"]
    duration: float
    start: float
    stop: float


@dataclass(frozen=True)
class Tested:
    """A test as a report log records it: each phase it reported, and whether the run's deadline stopped it."""

    test: str
    phases: Mapping[When, Phase]
    unfinished: bool

    @property
    def finished(self) -> bool:
        """Whether the test ran to its end: pytest reports a teardown of every test it ends, whatever its outcome, and the
        deadline's stop is no end of the test's own."""
        return "teardown" in self.phases and not self.unfinished

    @property
    def came(self) -> Came:
        outcomes = {phase.outcome for phase in self.phases.values()}
        if self.unfinished:
            return "unfinished"
        if "teardown" not in self.phases:
            return "cut off"
        if "failed" in outcomes:
            return "failed"
        return "skipped" if "skipped" in outcomes else "passed"


@dataclass(frozen=True)
class Log:
    """A report log, read: each test it records, in the order it recorded them, and the run's exit status, None where the
    log stops before the run ended."""

    tests: Mapping[str, Tested]
    exitstatus: int | None


def read(text: str) -> Log:
    """The report log `text`, which a cancelled run's pytest may still be writing: only a line its writer finished is a
    record, so a partial last line is one more way for the log to stop short. [LAW:parse-dont-validate] a test's report of
    any other shape than pytest-reportlog writes is refused, naming it; a record of anything but a test's phase or the
    session's end says nothing of either."""
    phases: dict[str, dict[When, Phase]] = {}
    unfinished: set[str] = set()
    exitstatus: int | None = None
    for line in text.split("\n")[:-1]:
        record: dict[str, object] = json.loads(line)
        match record:
            case {
                "$report_type": "TestReport",
                "nodeid": str(test),
                "when": "setup" | "call" | "teardown" as when,
                "outcome": "passed" | "failed" | "skipped" as outcome,
                "duration": float(duration),
                "start": float(start),
                "stop": float(stop),
                "user_properties": [*properties],
            }:
                phases.setdefault(test, {})[when] = Phase(outcome, duration, start, stop)
                if [UNFINISHED, True] in properties:
                    unfinished.add(test)
            case {"$report_type": "TestReport"}:
                raise ValueError(f"a test's report pytest-reportlog does not write: {line}")
            case {"$report_type": "SessionFinish", "exitstatus": int(status)}:
                exitstatus = status
            case _:
                pass
    return Log({test: Tested(test, each, test in unfinished) for test, each in phases.items()}, exitstatus)


def phase(
    test: str,
    when: When,
    duration: float,
    start: float = 0.0,
    outcome: str = "passed",
    properties: tuple[tuple[str, object], ...] = (),
) -> str:
    """One phase's record, as pytest-reportlog writes it, with the user properties its report carried, which it writes as
    a list of pairs: for the tests of what reads a log."""
    record = {
        "$report_type": "TestReport",
        "nodeid": test,
        "when": when,
        "outcome": outcome,
        "duration": float(duration),
        "user_properties": [list(each) for each in properties],
    }
    # pytest writes them as floats, whatever a test gives here.
    return json.dumps(record | {"start": float(start), "stop": float(start + duration)}) + "\n"


def spent(test: str, setup: float, call: float, teardown: float, start: float = 0.0) -> str:
    """A test's three phases, one after the other from `start`."""
    return (
        phase(test, "setup", setup, start)
        + phase(test, "call", call, start + setup)
        + phase(test, "teardown", teardown, start + setup + call)
    )


STARTED = json.dumps({"$report_type": "SessionStart", "pytest_version": "9.1.1"}) + "\n"
FINISHED = json.dumps({"$report_type": "SessionFinish", "exitstatus": 0}) + "\n"
