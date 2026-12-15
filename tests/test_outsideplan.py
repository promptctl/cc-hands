"""tests/outsideplan.py cuts the outside layer into CI's jobs: grouped by the speech models their tests load, packed to half a
typical test window, every test in exactly one job, and a test too big for half a window alone in a job of its own."""

import json
import os
import subprocess
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import pytest
import reportlogs
import timeouts
from agreement import ran_as_planned
from caches import PAIR, WHISPER, Model
from outsideplan import LIMIT_MINUTES, REASON, RELEASE, Job, chosen, plan
from planfile import UNPLANNED, Plan, Planned, Restore, outputs, read
from prices import Phases, PriceList, Prices

# A job of 300 s; GitHub's set-up before its first step and what it spends after its tests, 5 s each, reserved twice; and
# 20 s of release: its tests end 260 s after its first step. Before them, 60 s and each model's restore; so a job that
# restores nothing has 200 s of tests, and packs to 100 s.
PHASES = Phases(set_up=5.0, before=60.0, after=5.0, restores={PAIR.name: 40.0, WHISPER.name: 20.0})


# The unit layer's prices, which no plan of the outside layer reads.
UNIT = Prices({}, {}, 0.0)


def priced(tests: dict[str, float], setups: dict[str, float] | None = None) -> PriceList:
    return PriceList(UNIT, Prices(tests, setups or {}, 0.0), PHASES)


def collected(*modules: tuple[str, int, frozenset[Model]]) -> dict[str, frozenset[Model]]:
    return {f"tests/{name}.py::test_{n}": loaded for name, count, loaded in modules for n in range(count)}


def test_a_job_s_tests_end_at_the_limit_less_twice_its_set_up_and_what_it_spends_after_them_and_the_release() -> None:
    planned = plan(collected(("a", 1, frozenset())), priced({}), "/hub")

    # On the job's own clock, from its first step: GitHub's set-up before it counts toward the limit as well.
    assert planned.deadline == LIMIT_MINUTES * 60 - 2 * (PHASES.set_up + PHASES.after) - RELEASE == 260.0


def test_every_test_is_in_exactly_one_job_and_the_plan_holds_the_whole_collection() -> None:
    tests = collected(("a", 30, frozenset()), ("b", 12, frozenset({PAIR})), ("c", 7, frozenset({WHISPER})))
    prices = priced(dict.fromkeys(tests, 9.0))

    planned = plan(tests, prices, "/hub")

    assert Counter(test for job in planned.jobs for test in job.tests) == Counter(list(tests))


def test_each_job_is_packed_to_at_most_half_the_test_window_its_models_leave() -> None:
    tests = collected(("a", 30, frozenset()), ("b", 12, frozenset({PAIR})))

    planned = plan(tests, priced(dict.fromkeys(tests, 9.0)), "/hub")

    # No model: (260 - 60) / 2 = 100 s a job. The pair: (260 - 60 - 40) / 2 = 80 s.
    assert {(tuple(each.model for each in job.restores), job.capacity) for job in planned.jobs} == {
        ((), 100.0),
        ((PAIR.name,), 80.0),
    }
    assert all(job.packed <= job.capacity for job in planned.jobs)
    assert len([job for job in planned.jobs if job.capacity == 100.0]) == 3  # 270 s of tests, 11 of 9 s a job


def test_a_job_restores_the_models_its_tests_load_and_no_other() -> None:
    tests = collected(("a", 20, frozenset()), ("b", 9, frozenset({PAIR})), ("c", 6, frozenset({PAIR, WHISPER})))

    planned = plan(tests, priced(dict.fromkeys(tests, 9.0)), "/hub")

    for job in planned.jobs:
        loaded = {model.name for test in job.tests for model in tests[test]}
        assert {each.model for each in job.restores} == loaded, job.name
    [pair] = next(job for job in planned.jobs if job.restores and len(job.restores) == 1).restores
    assert pair == Restore(PAIR.name, PAIR.cache("/hub").key, PAIR.cache("/hub").path)


def test_a_job_whose_tests_load_no_model_restores_none() -> None:
    tests = collected(("a", 11, frozenset()), ("b", 1, frozenset({PAIR})))

    planned = plan(tests, priced(dict.fromkeys(tests, 9.0)), "/hub")

    # a's 99 s is more than the 80 s a job that restores the pair packs to, so it is a job of its own, which restores nothing.
    assert [(job.tests[0], job.restores) for job in planned.jobs if job.tests[0].startswith("tests/a.py")] == [
        ("tests/a.py::test_0", ())
    ]


def test_a_small_test_that_loads_a_model_rides_in_a_job_with_room_which_restores_its_model_too() -> None:
    tests = collected(("a", 4, frozenset()), ("v", 1, frozenset({WHISPER})))

    [job] = plan(tests, priced(dict.fromkeys(tests, 9.0)), "/hub").jobs

    assert ([each.model for each in job.restores], job.capacity) == ([WHISPER.name], 90.0)


def test_a_module_whose_tests_load_different_models_restores_what_any_of_them_loads() -> None:
    tests = {"tests/m.py::test_a": frozenset({PAIR}), "tests/m.py::test_b": frozenset[Model]()}

    [job] = plan(tests, priced({}), "/hub").jobs

    assert [each.model for each in job.restores] == [PAIR.name]


def test_a_module_s_setup_is_packed_once_to_each_job_that_holds_any_of_its_tests() -> None:
    tests = collected(("m", 3, frozenset()))
    prices = priced(dict.fromkeys(tests, 40.0), {"tests/m.py": 15.0})

    planned = plan(tests, prices, "/hub")

    # 15 + 3 * 40 = 135 s is more than a job's 100: cut by test, two to a job at 95 s, the third alone at 55 s.
    assert sorted(job.packed for job in planned.jobs) == [55.0, 95.0]


def test_a_test_more_than_half_a_window_with_its_module_s_setup_is_planned_alone_past_its_capacity() -> None:
    tests = collected(("a", 1, frozenset()), ("slow", 3, frozenset({PAIR})))
    prices = priced({"tests/slow.py::test_1": 70.0}, {"tests/slow.py": 20.0})

    planned = plan(tests, prices, "/hub")

    # It still runs, so a run measures it once it is made cheaper; it alone is packed past what a job is packed to.
    assert [(job.tests, job.packed, job.capacity) for job in planned.jobs if job.over_half] == [
        (("tests/slow.py::test_1",), 90.0, 80.0)
    ]
    assert Counter(test for job in planned.jobs for test in job.tests) == Counter(list(tests))


def test_a_test_over_half_a_window_by_a_hair_is_planned_alone_and_said_to_be_by_the_numbers_it_is_written_with() -> (
    None
):
    planned = plan(collected(("a", 1, frozenset())), priced({"tests/a.py::test_0": 100.04}), "/hub")

    assert [(job.packed, job.capacity, job.over_half) for job in read(planned.written()).jobs] == [
        (100.04, 100.0, True)
    ]


def test_a_job_that_typically_reaches_its_deadline_before_its_first_test_stops_the_plan_naming_it() -> None:
    late = PriceList(UNIT, Prices({}, {}, 0.0), Phases(set_up=5.0, before=270.0, after=5.0, restores={}))

    with pytest.raises(pytest.UsageError, match=r"no model typically spends 270.0 s before its first test"):
        _ = plan(collected(("a", 1, frozenset())), late, "/hub")


def test_a_merge_whose_restores_would_leave_no_window_is_one_that_does_not_fit_and_stops_nothing() -> None:
    # Each model's own jobs have (260 - 60 - 100) / 2 = 50 s; a job restoring both would reach its deadline at its first test.
    dear = PriceList(UNIT, Prices({}, {}, 1.0), Phases(5.0, 60.0, 5.0, {PAIR.name: 100.0, WHISPER.name: 100.0}))

    planned = plan(collected(("b", 1, frozenset({PAIR})), ("w", 1, frozenset({WHISPER}))), dear, "/hub")

    assert sorted((tuple(each.model for each in job.restores), job.capacity) for job in planned.jobs) == [
        ((PAIR.name,), 50.0),
        ((WHISPER.name,), 50.0),
    ]


def test_a_model_no_run_has_priced_restoring_is_counted_as_nothing_and_named() -> None:
    unpriced = PriceList(UNIT, Prices({}, {}, 0.0), Phases(5.0, 60.0, 5.0, {}))

    planned = plan(collected(("b", 1, frozenset({PAIR}))), unpriced, "/hub")

    assert planned.unpriced == (PAIR.name,)
    assert planned.jobs[0].capacity == 100.0


def test_a_plan_is_read_back_as_it_was_written() -> None:
    tests = collected(("a", 3, frozenset()), ("b", 2, frozenset({PAIR})))
    planned = plan(tests, priced({}), "/hub")

    assert read(planned.written()) == planned


def test_the_workflow_reads_each_job_by_its_number_the_limit_and_each_model_no_run_has_kept_once() -> None:
    tests = collected(("b", 12, frozenset({PAIR})), ("c", 3, frozenset({PAIR, WHISPER})))
    planned = plan(tests, priced(dict.fromkeys(tests, 9.0)), "/hub")

    written = dict(line.split("=", 1) for line in outputs(planned, frozenset({PAIR.cache("/hub").key})).splitlines())

    assert json.loads(written["matrix"]) == {
        "include": [
            {"job": index, "name": job.name, "restores": [asdict(each) for each in job.restores]}
            for index, job in enumerate(planned.jobs, start=1)
        ]
    }
    assert written["limit"] == str(LIMIT_MINUTES)
    whisper = WHISPER.cache("/hub")
    assert json.loads(written["missing"]) == [{"model": WHISPER.name, "key": whisper.key, "path": whisper.path}]


@pytest.mark.outside
def test_the_plan_job_writes_what_the_workflow_reads_of_the_plan_from_the_keys_runs_have_kept(tmp_path: Path) -> None:
    planned = plan(collected(("b", 2, frozenset({PAIR})), ("w", 1, frozenset({WHISPER}))), priced({}), "/hub")
    path = tmp_path / "plan.json"
    _ = path.write_text(planned.written())
    here, master = tmp_path / "kept-here.txt", tmp_path / "kept-on-master.txt"
    _ = here.write_text(f"{PAIR.cache('/hub').key}\nanother-key\n")
    _ = master.write_text("")
    step = tmp_path / "step"

    _ = subprocess.run(
        [sys.executable, Path(__file__).parent / "planfile.py", str(path), str(here), str(master)],
        env={**os.environ, "GITHUB_OUTPUT": str(step)},
        check=True,
    )

    assert step.read_text() == outputs(planned, frozenset({PAIR.cache("/hub").key, "another-key"}))


@pytest.mark.parametrize(
    ("jobs", "said"),
    [
        ((), r"not 0 jobs"),
        ((Planned("one", (), (), 1.0, 80.0),), r"of no test \['one'\]"),
        (
            (Planned("one", (), ("tests/a.py::t",), 1.0, 80.0), Planned("two", (), ("tests/a.py::t",), 1.0, 80.0)),
            r"in two shares \['tests/a.py::t'\]",
        ),
    ],
)
def test_a_plan_of_no_job_a_job_of_no_test_or_a_test_in_two_shares_is_refused_however_it_is_made(
    jobs: tuple[Planned, ...], said: str
) -> None:
    with pytest.raises(ValueError, match=said):
        _ = Plan(5, 260.0, jobs, ())
    with pytest.raises(ValueError, match=said):
        _ = read(
            json.dumps({"limit_minutes": 5, "deadline": 260.0, "jobs": [asdict(job) for job in jobs], "unpriced": []})
        )


def written(tmp_path: Path, *jobs: Planned) -> Path:
    path = tmp_path / "plan.json"
    _ = path.write_text(Plan(5, 260.0, jobs, ()).written())
    return path


@pytest.mark.parametrize("text", ["plan.json", "plan.json:0", "plan.json:x", ":1x"])
def test_a_job_is_a_plan_and_a_number_from_one(text: str) -> None:
    with pytest.raises(pytest.UsageError, match="--job is PLAN:K"):
        _ = chosen(text, 0.0)


def test_a_job_a_plan_does_not_have_is_refused_naming_how_many_it_has(tmp_path: Path) -> None:
    path = written(tmp_path, Planned("no model 1 of 1", (), ("tests/a.py::test_0",), 1.0, 100.0))

    with pytest.raises(pytest.UsageError, match=r"plans 1 jobs, so it has no job 2"):
        _ = chosen(f"{path}:2", 0.0)


SUITE = """
def test_0():
    pass

def test_1():
    pass
"""


def test_a_job_collects_only_its_modules_and_runs_only_its_tests(pytester: pytest.Pytester) -> None:
    _ = pytester.makepyfile(test_mine=SUITE, test_theirs="raise SystemExit('a module of another job is collected')")
    mine = Planned("no model 1 of 2", (), ("test_mine.py::test_1",), 1.0, 100.0)
    theirs = Planned("no model 2 of 2", (), ("test_mine.py::test_0", "test_theirs.py::test_0"), 1.0, 100.0)

    result = pytester.runpytest_inprocess(
        "-p", "no:randomly", plugins=[Job(Plan(5, 260.0, (mine, theirs), ()), 1, 0.0)]
    )

    result.assert_outcomes(passed=1, deselected=1)
    result.stdout.fnmatch_lines(
        [
            "job 1, no model 1 of 2: 1 tests planned, packed at 1.0 s, ending 260.0 s after the job started; 0 collected in"
            " no job's plan, reported first as skipped"
        ]
    )


def test_a_job_reports_first_each_test_it_collected_in_no_job_s_plan_so_the_run_s_verdict_names_it(
    pytester: pytest.Pytester,
) -> None:
    # Its own skip, which the job's report of it as in no job's plan is not to be masked by.
    unplanned = "\n@pytest.mark.skipif(True, reason='no jq on this machine')\ndef test_2():\n    pass\n"
    _ = pytester.makepyfile(test_mine="import pytest\n" + SUITE + unplanned)
    mine = Planned("no model 1 of 2", (), ("test_mine.py::test_1",), 1.0, 100.0)
    planned = Plan(5, 260.0, (mine, Planned("no model 2 of 2", (), ("test_mine.py::test_0",), 1.0, 100.0)), ())

    result = pytester.runpytest_inprocess(
        "-p", "no:randomly", "-rs", "--report-log=log.jsonl", plugins=[Job(planned, 1, 0.0)]
    )

    result.assert_outcomes(passed=1, skipped=1, deselected=1)
    result.stdout.fnmatch_lines(
        [f"*1 collected {UNPLANNED}*", f"SKIPPED [[]1[]] test_mine.py:*: {UNPLANNED}: {REASON}"]
    )
    log = (pytester.path / "log.jsonl").read_text()
    assert list(reportlogs.read(log).tests) == ["test_mine.py::test_2", "test_mine.py::test_1"]
    theirs = reportlogs.STARTED + reportlogs.spent("test_mine.py::test_0", 0, 0, 0) + reportlogs.FINISHED
    assert ran_as_planned(planned, {mine.name: log, "no model 2 of 2": theirs}) == [
        "test_mine.py::test_2: in no job's plan, reported by no model 1 of 2"
    ]


def test_a_job_s_tests_end_at_the_plan_s_deadline_after_the_job_started(
    tmp_path: Path, pytester: pytest.Pytester
) -> None:
    path = written(tmp_path, Planned("no model 1 of 1", (), ("tests/a.py::test_0",), 1.0, 100.0))
    pytester.plugins.append(chosen(f"{path}:1", 1_000_000.0))

    config = pytester.parseconfigure("-p", "timeouts")

    assert config.stash[timeouts.DEADLINE] == timeouts.Deadline(1_000_000.0 + 260.0, RELEASE)
