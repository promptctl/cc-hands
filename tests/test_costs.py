"""tests/costs.py reads what each test cost out of a run's report log: from records written here, in process, and once from
the log the real plugin writes, so a release of it that changes a record's shape fails here."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
import timeouts
from costs import REPORT_LOG, Cost, report, rows
from reportlogs import FINISHED, STARTED, phase, spent

ROOT = Path(__file__).parents[1]

SUITE = """
def test_passes():
    pass

def test_fails():
    assert False
"""


def test_a_report_gives_the_run_then_each_module_then_each_test_slowest_first() -> None:
    log = (
        STARTED
        + spent("tests/test_a.py::test_quick", 0.5, 0.25, 0.25, start=100)
        + spent("tests/test_b.py::test_slow", 2, 4, 1, start=101)
        + spent("tests/test_a.py::test_slower", 0.5, 1, 0.5, start=108)
        + FINISHED
    )
    assert report(log) == (
        "3 tests, 10.000 s: the run ended with exit status 0\n"
        "tests ran from 100.000 to 110.000\n"
        "\n"
        "  seconds share tests  module\n"
        "    7.000   70%     1  tests/test_b.py\n"
        "    3.000   30%     2  tests/test_a.py\n"
        "\n"
        "    total     setup      call  teardown  test\n"
        "    7.000     2.000     4.000     1.000  tests/test_b.py::test_slow\n"
        "    2.000     0.500     1.000     0.500  tests/test_a.py::test_slower\n"
        "    1.000     0.500     0.250     0.250  tests/test_a.py::test_quick\n"
    )


def test_the_rows_of_a_report_read_back_as_the_costs_it_was_made_from() -> None:
    log = (
        STARTED
        + spent("tests/test_a.py::test_quick", 0.5, 0.25, 0.25)
        + spent("tests/test_b.py::test_slow[a b-2]", 2, 4, 1)
        + FINISHED
    )
    assert rows(report(log)) == [
        Cost("tests/test_b.py::test_slow[a b-2]", 2, 4, 1),
        Cost("tests/test_a.py::test_quick", 0.5, 0.25, 0.25),
    ]


def test_a_job_logs_rows_are_read_through_what_ci_puts_before_each_line() -> None:
    log = "unit\tUNKNOWN STEP\t\ufeff2026-11-25T03:25:02.5772830Z   seconds share tests  module\nunit\tUNKNOWN STEP\t2026-11-25T03:25:02.7093050Z     0.022     0.012     0.009     0.001  tests/test_a.py::test_x\n"
    assert rows(log) == [Cost("tests/test_a.py::test_x", 0.012, 0.009, 0.001)]


def test_a_failed_run_says_how_it_ended() -> None:
    finished = json.dumps({"$report_type": "SessionFinish", "exitstatus": 1}) + "\n"
    assert report(STARTED + spent("tests/test_a.py::test_fails", 0.5, 0.5, 0.5) + finished).startswith(
        "1 tests, 1.500 s: the run ended with exit status 1\n"
    )


def test_a_log_with_no_end_gives_the_tests_it_finished_and_names_the_one_it_ends_inside_with_no_row() -> None:
    told = report(
        STARTED
        + spent("tests/test_a.py::test_finished", 1, 1, 1)
        + phase("tests/test_a.py::test_cancelled_in_its_body", "setup", 1)
    )

    assert told.startswith(
        "1 tests, 3.000 s: the log stops before the run ended\n"
        "tests ran from 0.000 to 3.000\n"
        "cut off inside tests/test_a.py::test_cancelled_in_its_body, after setup 1.000 s\n"
    )
    # The phase it was in when the log ends reported nothing: what it spent there is unknown, so it has no row.
    assert rows(told) == [Cost("tests/test_a.py::test_finished", 1, 1, 1)]


def test_a_line_still_being_written_is_no_record() -> None:
    assert report(
        STARTED
        + spent("tests/test_a.py::test_finished", 1, 1, 1)
        + phase("tests/test_a.py::test_next", "setup", 1)[:40]
    ).startswith("1 tests, 3.000 s: the log stops before the run ended\n")


def test_a_run_stopped_before_any_test_reports_none() -> None:
    assert report(STARTED).startswith("0 tests, 0.000 s: the log stops before the run ended\n")


def test_a_finished_line_that_is_no_record_is_loud() -> None:
    with pytest.raises(json.JSONDecodeError):
        report(STARTED + "not a record\n" + FINISHED)


@pytest.mark.outside
def test_a_run_that_wrote_no_log_says_so(tmp_path: Path) -> None:
    told = subprocess.run(
        [sys.executable, str(ROOT / "tests" / "costs.py")], cwd=tmp_path, capture_output=True, text=True, check=True
    )
    assert told.stdout == f"no report log at {REPORT_LOG}: the run wrote none\n"


@pytest.mark.outside
def test_a_log_given_by_path_is_the_one_read(tmp_path: Path) -> None:
    log = tmp_path / "check-log.jsonl"
    log.write_text(STARTED + spent("tests/test_a.py::test_quick", 1, 1, 1) + FINISHED)
    told = subprocess.run(
        [sys.executable, str(ROOT / "tests" / "costs.py"), str(log)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert told.stdout == report(log.read_text())


def test_the_plugins_own_log_reads_as_a_report(pytester: pytest.Pytester, tmp_path: Path) -> None:
    pytester.makepyfile(test_suite=SUITE)
    log = tmp_path / "report-log.jsonl"
    pytester.runpytest_inprocess(
        "-p", "no:asyncio", f"--report-log={log}", "--report-log-exclude-logs-on-passed-tests"
    ).assert_outcomes(passed=1, failed=1)
    told = report(log.read_text())
    assert told.startswith("2 tests, ")
    assert told.split("\n")[0].endswith(": the run ended with exit status 1")
    assert "test_suite.py::test_passes\n" in told
    assert "test_suite.py::test_fails\n" in told


def test_a_test_its_job_s_deadline_stopped_is_a_row_read_back_as_at_least_what_it_spent() -> None:
    stopped = (timeouts.UNFINISHED, True)
    told = report(
        STARTED
        + spent("tests/test_a.py::test_finished", 1, 1, 1)
        + phase("tests/test_a.py::test_slow", "setup", 1, start=3)
        + phase("tests/test_a.py::test_slow", "call", 2, start=4, outcome="failed", properties=(stopped,))
        + phase("tests/test_a.py::test_slow", "teardown", 1, start=6, properties=(stopped,))
    )

    assert (
        "stopped by the deadline inside tests/test_a.py::test_slow: it costs at least the 4.000 s its row, marked +, spent\n"
        in told
    )
    assert "    4.000+    1.000     2.000     1.000  tests/test_a.py::test_slow\n" in told
    assert rows(told) == [
        Cost("tests/test_a.py::test_slow", 1, 2, 1, stopped=True),
        Cost("tests/test_a.py::test_finished", 1, 1, 1),
    ]
