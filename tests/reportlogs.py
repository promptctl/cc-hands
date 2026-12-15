"""The records of a report log, as the tests of what a run cost write them: a test's phases, each from its start to its stop
in seconds since the epoch as pytest writes them, and the session's start and end."""

import json


def phase(
    test: str,
    when: str,
    duration: float,
    start: float = 0.0,
    outcome: str = "passed",
    properties: tuple[tuple[str, object], ...] = (),
) -> str:
    """One phase's record, with the user properties its report carried, which pytest writes as a list of pairs."""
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
