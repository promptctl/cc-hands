"""tests/prices.py: the one price list CI's cuts of the suite pack from, each price the median of what recent runs measured,
read off their jobs' logs and steps, never a maximum, and each layer's from its own jobs."""

from pathlib import Path

import pytest
import timeouts
from costs import report
from prices import Job, Phases, PriceList, Prices, given, layer_priced, phases_of, priced
from reportlogs import FINISHED, STARTED, phase, spent


def job(
    log: str,
    *,
    started: float = 0.0,
    ended: float | None = 0.0,
    restores: dict[str, float] | None = None,
) -> Job:
    return Job("a job", report(log), started, ended, restores or {}, outside=True)


def shard(log: str) -> Job:
    return Job("unit 1/4", report(log), 0, 500, {}, outside=False)


def test_each_test_is_priced_at_the_median_of_its_call_and_teardown_and_each_module_s_setup_per_job() -> None:
    jobs = [
        job(STARTED + spent("tests/a.py::test_slow", setup, call, 1, start=100) + FINISHED, started=10, ended=200)
        for setup, call in ((1, 5), (3, 9), (2, 6))
    ]

    prices = layer_priced("outside", jobs)

    assert prices.tests == {"tests/a.py::test_slow": 7.0}
    assert prices.setups == {"tests/a.py": 2.0}


def test_a_module_s_setup_in_a_job_is_every_setup_its_tests_paid_there() -> None:
    # A fixture shared by a module is charged to the first test that asks for it, wherever the packing put that test.
    log = STARTED + spent("tests/m.py::test_a", 4, 1, 0, start=100) + spent("tests/m.py::test_b", 0.5, 1, 0, start=106)

    assert layer_priced("outside", [job(log + FINISHED, ended=200)]).setups == {"tests/m.py": 4.5}


def test_a_test_too_quick_to_name_costs_what_the_quick_ones_typically_do() -> None:
    log = STARTED + "".join(
        spent(f"tests/q.py::test_{n}", 0, seconds, 0, start=100 + n) for n, seconds in enumerate((0.01, 0.02, 0.04))
    )

    prices = layer_priced("unit", [shard(log + FINISHED)])

    assert (prices.tests, prices.fallback) == ({}, 0.02)
    assert prices.of("tests/q.py::test_9") == 0.02


def test_a_test_the_deadline_stops_in_most_runs_is_priced_at_least_what_it_spent_before_the_stops() -> None:
    stop = (timeouts.UNFINISHED, True)

    def stopped(call: float) -> str:
        return (
            phase("tests/big.py::test_long", "setup", 1, start=100)
            + phase("tests/big.py::test_long", "call", call, start=101, outcome="failed", properties=(stop,))
            + phase("tests/big.py::test_long", "teardown", 2, start=101 + call, properties=(stop,))
        )

    # Too dear for any job's window, it never finishes: what it spent before each stop is all any run measured of it.
    jobs = [job(STARTED + stopped(call), ended=None) for call in (90, 140, 120)]

    assert layer_priced("outside", jobs).tests == {"tests/big.py::test_long": 122.0}


def test_a_load_is_each_test_s_price_and_each_of_their_modules_setups_once() -> None:
    prices = Prices({"tests/m.py::test_a": 4.0, "tests/n.py::test_c": 1.0}, {"tests/m.py": 10.0}, 0.5)

    tests = ["tests/m.py::test_a", "tests/m.py::test_b", "tests/n.py::test_c"]
    assert prices.load(tests) == prices.load(reversed(tests)) == 4.0 + 0.5 + 1.0 + 10.0


def test_an_outside_job_s_phases_are_what_it_spent_before_its_first_test_restoring_each_model_and_after_its_last() -> (
    None
):
    restored = {"streaming-pair": 30.0}
    jobs = [
        job(
            STARTED + spent("tests/s.py::t", 1, 10, 1, start=start) + FINISHED,
            started=0,
            ended=end,
            restores=restored,
        )
        for start, end in ((120, 145), (130, 160), (110, 130))
    ]

    # Tests from 120, 130, 110 s; less 30 s of restore each: 90, 100, 80. Their ends 12 s after: 13, 18, 8 s before the jobs'.
    assert phases_of(jobs) == Phases(90.0, 13.0, {"streaming-pair": 30.0})


def test_what_an_outside_job_spends_before_its_tests_is_from_its_start_as_github_records_it_and_counts_its_limit_from() -> (
    None
):
    # Each job's first test at 100 s; GitHub started them at 4, 1 and 2 s, its set-up before their first steps among it.
    jobs = [
        job(STARTED + spent("tests/s.py::t", 1, 10, 1, start=100) + FINISHED, started=started, ended=150)
        for started in (4, 1, 2)
    ]

    assert phases_of(jobs).before == 98.0


def test_a_job_read_says_what_it_gave_the_list() -> None:
    log = STARTED + spent("tests/s.py::t", 1, 10, 1, start=100) + spent("tests/s.py::u", 0, 1, 0, start=112)

    assert given(job(log + FINISHED)) == "2 tests' rows, its tests ran 1 times, ended of itself"
    assert given(job(log, ended=None)) == "2 tests' rows, its tests ran 1 times, cancelled"
    assert given(job("")) == "0 tests' rows, its tests ran 0 times, ended of itself"


def test_each_layer_is_priced_from_its_own_jobs_a_module_of_both_set_up_for_each_as_its_jobs_set_it_up() -> None:
    # The module's outside tests load the pair in its setup; its unit tests set up nothing of it.
    unit = shard(STARTED + spent("tests/m.py::test_unit", 0, 1, 0, start=100) + FINISHED)
    outside = job(STARTED + spent("tests/m.py::test_outside", 20, 2, 0, start=50) + FINISHED, started=0, ended=80)

    prices = priced([unit, outside])

    assert (prices.unit.tests, prices.unit.setups) == ({"tests/m.py::test_unit": 1.0}, {})
    assert (prices.outside.tests, prices.outside.setups) == ({"tests/m.py::test_outside": 2.0}, {"tests/m.py": 20.0})
    assert (prices.phases.before, prices.phases.after) == (50.0, 8.0)


def test_a_job_cancelled_at_its_limit_prices_the_tests_it_finished_and_its_steps_before_them_and_not_its_end() -> None:
    cut = (
        STARTED
        + spent("tests/s.py::test_finished", 1, 10, 1, start=100)
        + phase("tests/s.py::test_cut", "setup", 2, start=112)
    )
    whole = STARTED + spent("tests/s.py::test_finished", 1, 20, 2, start=80) + FINISHED

    jobs = [job(cut, started=0, ended=None), job(whole, started=0, ended=110)]

    # The cut test spent 2 s of what it costs: no price is read from it.
    assert layer_priced("outside", jobs).tests == {"tests/s.py::test_finished": 16.5}
    # Before: 100 and 80 s. After: only the job that ended of itself, 110 - 103.
    phases = phases_of(jobs)
    assert (phases.before, phases.after) == (90.0, 7.0)


def test_outside_jobs_all_cancelled_are_refused_and_not_made_a_price_list() -> None:
    with pytest.raises(ValueError, match="every outside job that ran its tests was cancelled"):
        _ = phases_of([job(STARTED + spent("tests/s.py::t", 0, 1, 0, start=100), ended=None)])


def test_a_layer_with_no_job_with_a_test_is_refused_and_not_made_a_price_list() -> None:
    unit = shard(STARTED + spent("tests/u.py::t", 0, 1, 0) + FINISHED)

    with pytest.raises(ValueError, match="no outside job's log holds a row"):
        _ = priced([unit, job("")])


def test_no_outside_job_that_says_when_its_tests_ran_is_refused_and_not_made_a_price_list() -> None:
    with pytest.raises(ValueError, match="no outside job's log says when its tests ran"):
        _ = phases_of([job("")])


def test_an_outside_job_whose_log_says_its_tests_ran_twice_is_refused_naming_it() -> None:
    twice = report(STARTED + spent("tests/s.py::t", 0, 1, 0) + FINISHED) * 2

    with pytest.raises(ValueError, match="a job's log says its tests ran 2 times"):
        _ = phases_of([Job("a job", twice, 0, 10, {}, outside=True)])


LAYER = '{"fallback": 0, "setups": {}, "tests": {}}'
LISTED = (
    f'{{"unit": {LAYER}, "outside": {LAYER}, "phases": {{"before": 90, "after": 15, "restores": {{"whisper": 20}}}}}}'
)


def test_a_price_list_is_read_back_as_it_was_written(tmp_path: Path) -> None:
    path = tmp_path / "prices.json"
    _ = path.write_text(LISTED)

    none = Prices({}, {}, 0)
    assert PriceList.load(path) == PriceList(none, none, Phases(90, 15, {"whisper": 20}))


@pytest.mark.parametrize(
    "text",
    [
        LISTED.replace('"fallback": 0', '"fallback": null'),
        LISTED.replace('"tests": {}', '"tests": {"tests/a.py::t": "1.5"}'),
        LISTED.replace('"setups": {}', '"setups": {"tests/a.py": true}'),
        LISTED.replace('"tests": {}', '"tests": {"tests/a.py::t": -1}'),
        LISTED.replace('"fallback": 0', '"fallback": NaN'),
        LISTED.replace('"tests": {}', '"tests": {"tests/a.py::t": Infinity}'),
        LISTED.replace('"whisper": 20', '"whisper": -20'),
        LISTED.replace(', "tests": {}', ""),
        LISTED.replace('"tests": {}', '"tests": {}, "extra": 1'),
        LISTED.replace('"after": 15, ', ""),
        LISTED.replace('"before": 90', '"before": 90, "set_up": 2'),
        f'{{"unit": {LAYER}, "outside": {LAYER}}}',
        "<<<<<<< HEAD",
    ],
)
def test_a_price_list_that_is_not_prices_in_seconds_is_refused_naming_the_file(text: str, tmp_path: Path) -> None:
    path = tmp_path / "prices.json"
    _ = path.write_text(text)
    with pytest.raises(ValueError, match=r"prices.json"):
        _ = PriceList.load(path)
