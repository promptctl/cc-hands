"""tests/prices.py: the one price list CI's cuts of the suite pack from, each price the median of what recent runs measured,
read off their jobs' logs and steps, never a maximum."""

from pathlib import Path

import pytest
from costs import report
from prices import Job, Phases, Prices, priced
from reportlogs import FINISHED, STARTED, spent


def job(log: str, *, started: float = 0.0, completed: float = 0.0, restores: dict[str, float] | None = None) -> Job:
    return Job("a job", report(log), started, completed, restores or {}, outside=True)


def test_each_test_is_priced_at_the_median_of_its_call_and_teardown_and_each_module_s_setup_per_job() -> None:
    jobs = [
        job(STARTED + spent("tests/a.py::test_slow", setup, call, 1, start=100) + FINISHED, started=10, completed=200)
        for setup, call in ((1, 5), (3, 9), (2, 6))
    ]

    prices = priced(jobs)

    assert prices.tests == {"tests/a.py::test_slow": 7.0}
    assert prices.setups == {"tests/a.py": 2.0}


def test_a_module_s_setup_in_a_job_is_every_setup_its_tests_paid_there() -> None:
    # A fixture shared by a module is charged to the first test that asks for it, wherever the packing put that test.
    log = STARTED + spent("tests/m.py::test_a", 4, 1, 0, start=100) + spent("tests/m.py::test_b", 0.5, 1, 0, start=106)

    assert priced([job(log + FINISHED, completed=200)]).setups == {"tests/m.py": 4.5}


def test_a_test_too_quick_to_name_costs_what_the_quick_ones_typically_do() -> None:
    log = STARTED + "".join(
        spent(f"tests/q.py::test_{n}", 0, seconds, 0, start=100 + n) for n, seconds in enumerate((0.01, 0.02, 0.04))
    )

    prices = priced([job(log + FINISHED, completed=200)])

    assert (prices.tests, prices.fallback) == ({}, 0.02)
    assert prices.of("tests/q.py::test_9") == 0.02


def test_an_outside_job_s_phases_are_what_it_spent_before_its_first_test_restoring_each_model_and_after_its_last() -> (
    None
):
    restored = {"streaming-pair": 30.0}
    jobs = [
        job(
            STARTED + spent("tests/s.py::t", 1, 10, 1, start=start) + FINISHED,
            started=0,
            completed=end,
            restores=restored,
        )
        for start, end in ((120, 145), (130, 160), (110, 130))
    ]

    # Tests from 120, 130, 110 s; less 30 s of restore each: 90, 100, 80. Their ends 12 s after: 13, 18, 8 s before the jobs'.
    assert priced(jobs).phases == Phases(90.0, 13.0, {"streaming-pair": 30.0})


def test_a_unit_shard_prices_tests_and_no_phase() -> None:
    shard = Job("unit 1/4", report(STARTED + spent("tests/u.py::t", 0, 1, 0, start=100) + FINISHED), 0, 500, {}, False)
    outside = job(STARTED + spent("tests/o.py::t", 0, 2, 0, start=50) + FINISHED, started=0, completed=60)

    prices = priced([shard, outside])

    assert prices.tests == {"tests/u.py::t": 1.0, "tests/o.py::t": 2.0}
    assert (prices.phases.before, prices.phases.after) == (50.0, 8.0)


def test_no_job_with_a_test_is_refused_and_not_made_a_price_list() -> None:
    with pytest.raises(ValueError, match="no job's log holds a row"):
        _ = priced([job("")])


def test_no_outside_job_that_says_when_its_tests_ran_is_refused_and_not_made_a_price_list() -> None:
    shard = Job("unit 1/4", report(STARTED + spent("tests/u.py::t", 0, 1, 0) + FINISHED), 0, 500, {}, False)

    with pytest.raises(ValueError, match="no outside job's log says when its tests ran"):
        _ = priced([shard])


LISTED = (
    '{"fallback": 0, "setups": {}, "tests": {}, "phases": {"before": 90, "after": 15, "restores": {"whisper": 20}}}'
)


def test_a_price_list_is_read_back_as_it_was_written(tmp_path: Path) -> None:
    path = tmp_path / "prices.json"
    _ = path.write_text(LISTED)

    assert Prices.load(path) == Prices({}, {}, 0, Phases(90, 15, {"whisper": 20}))


@pytest.mark.parametrize(
    "text",
    [
        LISTED.replace('"fallback": 0', '"fallback": null'),
        LISTED.replace('"tests": {}', '"tests": {"tests/a.py::t": "1.5"}'),
        LISTED.replace('"setups": {}', '"setups": {"tests/a.py": true}'),
        LISTED.replace('"tests": {}', '"tests": {"tests/a.py::t": -1}'),
        LISTED.replace('"fallback": 0', '"fallback": NaN'),
        LISTED.replace('"whisper": 20', '"whisper": -20'),
        LISTED.replace(', "tests": {}', ""),
        LISTED.replace('"tests": {}', '"tests": {}, "extra": 1'),
        LISTED.replace('"after": 15, ', ""),
        '{"fallback": 0, "setups": {}, "tests": {}}',
        "<<<<<<< HEAD",
    ],
)
def test_a_price_list_that_is_not_prices_in_seconds_is_refused_naming_the_file(text: str, tmp_path: Path) -> None:
    path = tmp_path / "prices.json"
    _ = path.write_text(text)
    with pytest.raises(ValueError, match=r"prices.json"):
        _ = Prices.load(path)
