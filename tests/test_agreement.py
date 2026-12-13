"""tests/agreement.py holds the shards of a run to one collection: every shard of the run, each once, and one digest among
them; and the outside jobs of a run to their plan: every test of it passed in exactly one of them."""

import json

import pytest
from agreement import digest, held_to_one, outcomes, ran_as_planned
from reportlogs import FINISHED, STARTED, phase, spent


def recorded(shard: int, total: int, collected: str) -> dict[str, object]:
    return {"shard": shard, "total": total, "digest": collected}


def test_the_shards_of_a_run_that_collected_the_same_tests_agree() -> None:
    held_to_one({f"collected-{k}": recorded(k, 3, "abc") for k in (1, 2, 3)})


def test_a_digest_is_of_the_ids_collected_and_not_of_the_order_or_the_repeats() -> None:
    assert digest(["b", "a", "b"]) == digest(["a", "b"])
    assert digest(["a", "b"]) != digest(["a", "c"])


@pytest.mark.parametrize(
    ("records", "said"),
    [
        ({}, "no shard recorded"),
        ({"collected-1": recorded(1, 3, "abc"), "collected-3": recorded(3, 3, "abc")}, r"\[1, 3\] of \[3\]"),
        ({"collected-1": recorded(1, 2, "abc"), "collected-2": recorded(1, 2, "abc")}, r"\[1, 1\] of \[2\]"),
        ({"collected-1": recorded(1, 2, "abc"), "collected-2": recorded(2, 3, "abc")}, r"of \[2, 3\]"),
        (
            {"collected-1": recorded(1, 2, "abc"), "collected-2": recorded(2, 2, "abd")},
            "collected-2: shard 2 collected abd",
        ),
        ({"collected-1": recorded(1, 2, ""), "collected-2": recorded(2, 2, "")}, "collected nothing"),
    ],
)
def test_anything_but_every_shard_once_with_one_digest_is_refused_naming_what_each_recorded(
    records: dict[str, dict[str, object]], said: str
) -> None:
    with pytest.raises(ValueError, match=said):
        held_to_one(records)


def failed_in(test: str, when: str) -> str:
    return phase(test, when, 0.1, outcome="failed")


def passed(*tests: str) -> str:
    return STARTED + "".join(spent(test, 0, 0, 0) for test in tests) + FINISHED


def test_a_test_s_outcome_is_failed_when_any_of_its_phases_failed() -> None:
    log = passed("tests/a.py::t") + failed_in("tests/b.py::t", "teardown")

    assert outcomes(log) == {"tests/a.py::t": "passed", "tests/b.py::t": "failed"}


def test_jobs_that_passed_every_test_of_the_plan_once_between_them_ran_it_as_planned() -> None:
    logs = {"report-1": passed("tests/a.py::t", "tests/b.py::t"), "report-2": passed("tests/c.py::t")}

    assert ran_as_planned(["tests/a.py::t", "tests/b.py::t", "tests/c.py::t"], logs) == []


def test_every_test_no_job_reports_two_report_or_that_failed_is_named() -> None:
    logs = {
        "report-1": passed("tests/a.py::t", "tests/b.py::t") + failed_in("tests/d.py::t", "call"),
        "report-2": passed("tests/b.py::t", "tests/e.py::t"),
    }

    assert ran_as_planned(["tests/a.py::t", "tests/b.py::t", "tests/c.py::t", "tests/d.py::t"], logs) == [
        "tests/c.py::t: no job reports it",
        "tests/b.py::t: reported by report-1, report-2",
        "tests/d.py::t: failed in report-1",
        "tests/e.py::t: in no job's plan, reported by report-2",
    ]


def test_a_log_a_cancelled_job_left_short_is_read_to_its_last_whole_line() -> None:
    whole = passed("tests/a.py::t")

    assert outcomes(whole + json.dumps({"$report_type": "TestReport"})[:12]) == {"tests/a.py::t": "passed"}
