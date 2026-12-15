"""tests/agreement.py holds the shards of a run to one collection: every shard of the run, each once, and one digest among
them; and the outside jobs of a run to their plan: every test of it passed in exactly one of them."""

import pytest
from agreement import digest, held_to_one, ran_as_planned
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
    return Planned(name, (), tests, packed, capacity, over_half=packed > capacity)


def plan(*jobs: Planned) -> Plan:
    return Plan(5, 245.0, tuple(sorted(test for job in jobs for test in job.tests)), jobs, ())


def test_jobs_that_passed_every_test_of_the_plan_once_between_them_ran_it_as_planned() -> None:
    logs = {"report-1": passed("tests/a.py::t", "tests/b.py::t"), "report-2": passed("tests/c.py::t")}

    assert ran_as_planned(plan(job("one", "tests/a.py::t", "tests/b.py::t"), job("two", "tests/c.py::t")), logs) == []


def test_a_test_quarantined_as_an_expected_failure_or_skipped_fails_nothing() -> None:
    log = STARTED + phase("tests/a.py::t", "setup", 0) + phase("tests/a.py::t", "call", 0, outcome="skipped")
    log += phase("tests/a.py::t", "teardown", 0) + passed("tests/b.py::t")

    assert ran_as_planned(plan(job("one", "tests/a.py::t", "tests/b.py::t")), {"report-1": log}) == []


def test_every_test_no_job_reports_two_report_or_that_failed_is_named_by_its_job() -> None:
    logs = {
        "report-1": passed("tests/a.py::t", "tests/b.py::t") + failed_in("tests/d.py::t", "teardown"),
        "report-2": passed("tests/b.py::t", "tests/e.py::t"),
    }
    planned = plan(job("one", "tests/a.py::t", "tests/b.py::t", "tests/d.py::t"), job("two", "tests/c.py::t"))

    assert ran_as_planned(planned, logs) == [
        "tests/c.py::t: no outcome: two reports none",
        "tests/b.py::t: reported by report-1, report-2",
        "tests/d.py::t: failed in one",
        "tests/e.py::t: in no job's plan, reported by report-2",
    ]


def test_a_test_its_log_ends_inside_is_cut_off_and_a_partial_last_line_is_no_record() -> None:
    log = passed("tests/a.py::t") + phase("tests/b.py::t", "setup", 0.1) + '{"$report_type": "TestRep'

    assert ran_as_planned(plan(job("one", "tests/a.py::t", "tests/b.py::t")), {"report-1": log}) == [
        "tests/b.py::t: cut off in one: its report log ends inside it"
    ]


def test_a_test_the_plan_gave_a_job_of_its_own_for_being_over_half_a_window_is_named_though_it_ran() -> None:
    logs = {"report-1": passed("tests/a.py::t"), "report-2": passed("tests/s.py::t")}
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

    assert ran_as_planned(planned, {"report-1": log}) == [
        "tests/c.py::t: not started: one stopped at its deadline before it",
        "tests/a.py::t: not finished on its runner by the deadline of one",
    ]


def test_a_test_s_report_of_a_shape_pytest_reportlog_does_not_write_is_refused() -> None:
    with pytest.raises(ValueError, match="a test's report pytest-reportlog does not write"):
        _ = ran_as_planned(plan(job("one", "tests/a.py::t")), {"report-1": '{"$report_type": "TestReport"}\n'})
