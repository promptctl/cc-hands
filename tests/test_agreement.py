"""tests/agreement.py holds the shards of a run to one collection: every shard of the run, each once, and one digest among
them; and the outside jobs of a run to their plan: every test they collected passed in exactly one of them."""

from pathlib import Path

import pytest
from agreement import digest, held_to_one, logged, ran_as_planned
from planfile import Plan, Planned
from reportlogs import FINISHED, STARTED, UNFINISHED, When, phase, spent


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


def failed_in(test: str, when: When) -> str:
    return phase(test, when, 0.1, outcome="failed")


def passed(*tests: str) -> str:
    return STARTED + "".join(spent(test, 0, 0, 0) for test in tests) + FINISHED


def job(name: str, *tests: str, packed: float = 1.0, capacity: float = 80.0) -> Planned:
    return Planned(name, (), tests, packed, capacity)


def plan(*jobs: Planned) -> Plan:
    return Plan(5, 245.0, jobs, ())


def test_jobs_that_passed_every_test_of_the_plan_once_between_them_ran_it_as_planned() -> None:
    logs = {"one": passed("tests/a.py::t", "tests/b.py::t"), "two": passed("tests/c.py::t")}

    assert ran_as_planned(plan(job("one", "tests/a.py::t", "tests/b.py::t"), job("two", "tests/c.py::t")), logs) == []


def test_each_report_log_is_named_by_the_job_of_the_plan_its_artifact_s_number_is() -> None:
    planned = plan(job("one", "tests/a.py::t"), job("two", "tests/b.py::t"))
    paths = [Path("artifacts/report-2/outside-job-log.jsonl"), Path("artifacts/report-1/outside-job-log.jsonl")]

    assert logged(planned, paths) == {"two": paths[0], "one": paths[1]}


@pytest.mark.parametrize("directory", ["report-3", "report-0", "outside-plan", "report-1x"])
def test_a_report_log_of_no_job_of_the_plan_is_refused_naming_it(directory: str) -> None:
    path = Path("artifacts", directory, "outside-job-log.jsonl")

    with pytest.raises(ValueError, match=f"{path} is the report log of no job of the plan's 2"):
        _ = logged(plan(job("one", "tests/a.py::t"), job("two", "tests/b.py::t")), [path])


def test_a_test_quarantined_as_an_expected_failure_or_skipped_fails_nothing() -> None:
    log = STARTED + phase("tests/a.py::t", "setup", 0) + phase("tests/a.py::t", "call", 0, outcome="skipped")
    log += phase("tests/a.py::t", "teardown", 0) + passed("tests/b.py::t")

    assert ran_as_planned(plan(job("one", "tests/a.py::t", "tests/b.py::t")), {"one": log}) == []


def test_every_test_no_job_reports_two_report_or_that_failed_is_named_by_its_job() -> None:
    logs = {
        "one": passed("tests/a.py::t", "tests/b.py::t") + failed_in("tests/d.py::t", "teardown"),
        "two": passed("tests/b.py::t", "tests/e.py::t"),
    }
    planned = plan(job("one", "tests/a.py::t", "tests/b.py::t", "tests/d.py::t"), job("two", "tests/c.py::t"))

    assert ran_as_planned(planned, logs) == [
        "tests/c.py::t: no outcome: two reports none",
        "tests/b.py::t: reported by one, two",
        "tests/d.py::t: failed in one",
        "tests/e.py::t: in no job's plan, reported by two",
    ]


def test_a_test_in_no_job_s_plan_is_named_once_with_every_job_that_reported_it_in_the_plan_s_order() -> None:
    # Its module is cut between the two jobs, so each collected it; on CI its skip is a failure, which says nothing more.
    unplanned = STARTED + failed_in("tests/a.py::t2", "setup") + phase("tests/a.py::t2", "teardown", 0)
    logs = {
        "whisper 10 of 10": unplanned + passed("tests/a.py::t1"),
        "whisper 2 of 10": unplanned + passed("tests/a.py::t0"),
    }
    planned = plan(job("whisper 2 of 10", "tests/a.py::t0"), job("whisper 10 of 10", "tests/a.py::t1"))

    assert ran_as_planned(planned, logs) == [
        "tests/a.py::t2: in no job's plan, reported by whisper 2 of 10, whisper 10 of 10"
    ]


def test_a_test_its_log_ends_inside_is_cut_off_and_a_partial_last_line_is_no_record() -> None:
    log = passed("tests/a.py::t") + phase("tests/b.py::t", "setup", 0.1) + '{"$report_type": "TestRep'

    assert ran_as_planned(plan(job("one", "tests/a.py::t", "tests/b.py::t")), {"one": log}) == [
        "tests/b.py::t: cut off in one: its report log ends inside it"
    ]


def test_a_test_the_plan_gave_a_job_of_its_own_for_being_over_half_a_window_is_named_though_it_ran() -> None:
    logs = {"one": passed("tests/a.py::t"), "alone": passed("tests/s.py::t")}
    planned = plan(job("one", "tests/a.py::t", packed=40.0), job("alone", "tests/s.py::t", packed=90.0))

    assert ran_as_planned(planned, logs) == [
        "tests/s.py::t: 90.0 s with its module's setup, more than the half window of 80.0 s a job is packed to: it ran in"
        " a job of its own, and is to be made cheaper"
    ]


def test_a_test_its_job_s_deadline_stopped_is_named_unfinished_and_the_ones_after_it_not_started() -> None:
    stopped = (UNFINISHED, True)
    log = (
        STARTED
        + phase("tests/a.py::t", "setup", 0.1)
        + phase("tests/a.py::t", "call", 0.1, outcome="failed", properties=(stopped,))
        + phase("tests/a.py::t", "teardown", 0.1, properties=(stopped,))
        + passed("tests/b.py::t")
    )
    planned = plan(job("one", "tests/a.py::t", "tests/b.py::t", "tests/c.py::t"))

    assert ran_as_planned(planned, {"one": log}) == [
        "tests/c.py::t: not started: one stopped at its deadline before it",
        "tests/a.py::t: not finished by the deadline of one",
    ]


def test_a_test_that_failed_before_the_deadline_stopped_its_teardown_is_named_failed() -> None:
    # Its call failed, by an assertion or its own bound alike, and the deadline then stopped its teardown.
    stopped = (UNFINISHED, True)
    log = (
        STARTED
        + phase("tests/a.py::t", "setup", 0.1)
        + failed_in("tests/a.py::t", "call")
        + phase("tests/a.py::t", "teardown", 20, outcome="failed", properties=(stopped,))
    )

    assert ran_as_planned(plan(job("one", "tests/a.py::t", "tests/b.py::t")), {"one": log}) == [
        "tests/b.py::t: not started: one stopped at its deadline before it",
        "tests/a.py::t: failed in one",
    ]


def test_a_test_s_report_of_a_shape_pytest_reportlog_does_not_write_is_refused() -> None:
    with pytest.raises(ValueError, match="a test's report pytest-reportlog does not write"):
        _ = ran_as_planned(plan(job("one", "tests/a.py::t")), {"one": '{"$report_type": "TestReport"}\n'})
