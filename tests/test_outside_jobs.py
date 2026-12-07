"""What outside.yml says of its jobs, held by the tests it runs and what they cost (tests/outside_jobs.py says what a job spends):
no job outlasts LIMIT, and the tests job's matrix is the one `sized` gives the outside tests collected. Held here, on every PR,
since a job that outgrows its limit shows on CI as a cancellation and not as the test that grew.

The tests are the outside ones the unit run collects before its layer drops them (conftest's OUTSIDE_TESTS), and what each costs
is tests/shard-costs-outside.json, which names every test a run measured and prices a new one at their mean."""

import json
from collections import defaultdict

import pytest
from conftest import OUTSIDE_TESTS
from outside_jobs import LIMIT, RESTORING, Entry, budget_of, sized
from shards import OUTSIDE_COSTS, Costs, Shard
from test_workflows import jobs_of

from hands.voice import hub
from hands.voice.hub import Group

JOBS = jobs_of("outside.yml")


def test_the_restoring_costs_are_of_the_groups_the_pins_name() -> None:
    assert set(RESTORING) == set(hub.GROUPS)


def test_every_pinned_group_is_a_weights_job_and_a_restore_of_the_tests_job_for_the_groups_its_entry_names() -> None:
    assert JOBS["weights"]["strategy"]["matrix"]["group"] == list(hub.GROUPS)
    restores = [
        (step["name"], step["with"])
        for step in JOBS["tests"]["steps"]
        if step.get("uses") == "./.github/actions/weights"
    ]
    assert restores == [
        (f"The {group} weights", {"group": group, "weights": "${{ matrix.weights }}"}) for group in hub.GROUPS
    ]


def test_no_job_outlasts_the_limit_and_the_tests_job_is_given_all_of_it() -> None:
    # The tests job's step budgets are what LIMIT leaves of a job (budget_of), so its jobs are held to LIMIT itself.
    assert {
        name: job["timeout-minutes"] for name, job in JOBS.items() if name != "tests" and job["timeout-minutes"] > LIMIT
    } == {}
    assert JOBS["tests"]["timeout-minutes"] == LIMIT


def test_the_matrix_is_the_one_the_outside_tests_collected_and_their_costs_ask_for(pytestconfig: pytest.Config) -> None:
    if pytestconfig.args_source == pytest.Config.ArgsSource.ARGS:
        pytest.skip(
            "a run given its paths collects part of the suite, and the matrix is held to every outside test collected"
        )
    by_set: dict[frozenset[Group], list[str]] = defaultdict(list)
    for test, held in pytestconfig.stash[OUTSIDE_TESTS].items():
        by_set[held].append(test)
    wanted = sized(by_set, Costs.load(OUTSIDE_COSTS))
    assert JOBS["tests"]["strategy"]["matrix"]["include"] == [entry.row() for entry in wanted], (
        "the include: of outside.yml's tests job is to be\n" + "\n".join(entry.line() for entry in wanted)
    )


def test_a_set_gets_the_fewest_shards_whose_every_one_fits_its_step() -> None:
    tests = [f"tests/m{n}.py::test_it" for n in range(3)]
    # 200 s a test at 1.3x and the step's collection need 333 s of the 420 a no-weights job's step has: two to a shard do not fit.
    assert budget_of(frozenset()) == 7
    assert sized({frozenset(): tests}, Costs(dict.fromkeys(tests, 200.0), {}, 0.0, 0.0)) == [
        Entry(frozenset(), Shard(index, 3)) for index in (1, 2, 3)
    ]


def test_a_test_that_does_not_fit_a_step_alone_is_refused_by_name() -> None:
    with pytest.raises(ValueError, match=r"\['tests/m.py::test_long'\] each need more than the 7 minutes"):
        sized(
            {frozenset(): ["tests/m.py::test_long", "tests/m.py::test_short"]},
            Costs({"tests/m.py::test_long": 300.0}, {}, 1.0, 0.0),
        )


def test_the_cost_file_is_one_of_numbers_in_seconds_that_the_plugin_reads_and_prices_a_new_test_as_more_than_nothing() -> (
    None
):
    assert json.loads(OUTSIDE_COSTS.read_text())["tests"]
    assert Costs.load(OUTSIDE_COSTS).fallback > 0
