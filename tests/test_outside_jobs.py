"""How tests/outside_jobs.py sizes outside.yml's jobs from the outside tests and what they cost: no job outlasts LIMIT, and every
outside test is in exactly one job.

The tests are the outside ones the unit run collects before its layer drops them (conftest's OUTSIDE_TESTS), and what each costs
is tests/shard-costs-outside.json, which names every test a run measured and prices a new one at their mean."""

from collections import Counter, defaultdict

import pytest
from conftest import OUTSIDE_TESTS
from costs import module
from outside_jobs import LIMIT, RESTORING, Entry, room, session, sized
from shards import OUTSIDE_COSTS, Costs, Shard

from hands.voice import hub
from hands.voice.hub import Group


def outside_tests(pytestconfig: pytest.Config) -> dict[frozenset[Group], list[str]]:
    """Each set of groups of weights, and the outside tests collected that load exactly those."""
    if pytestconfig.args_source == pytest.Config.ArgsSource.ARGS:
        pytest.skip(
            "a run given its paths collects part of the suite, and the jobs are held to every outside test collected"
        )
    by_set: dict[frozenset[Group], list[str]] = defaultdict(list)
    for test, held in pytestconfig.stash[OUTSIDE_TESTS].items():
        by_set[held].append(test)
    return by_set


def test_the_restoring_costs_are_of_the_groups_the_pins_name() -> None:
    assert set(RESTORING) == set(hub.GROUPS)


def test_every_outside_test_is_in_exactly_one_job(pytestconfig: pytest.Config) -> None:
    by_set = outside_tests(pytestconfig)
    entries = sized(by_set, Costs.load(OUTSIDE_COSTS))
    # A collection is the tests of its paths that load its groups, which its shards cut between them, each once.
    shards: dict[tuple[tuple[Group, ...], tuple[str, ...]], list[int]] = defaultdict(list)
    for entry in entries:
        shards[(entry.weights, entry.paths)].append(entry.shard.index)
    assert [collection for collection, held in shards.items() if sorted(held) != list(range(1, len(held) + 1))] == []
    held = Counter((weights, path) for weights, paths in shards for path in paths)
    wanted = Counter((tuple(sorted(groups)), module(test)) for groups, tests in by_set.items() for test in tests)
    assert {each: count for each, count in held.items() if count != 1} == {}
    assert set(held) == set(wanted)


def test_whole_modules_are_packed_largest_first_into_the_fewest_jobs_that_hold_them() -> None:
    fits = room(frozenset())
    costs = Costs({"tests/a.py::t": fits * 0.6, "tests/b.py::t": fits * 0.5, "tests/c.py::t": fits * 0.3}, {}, 0.0, 0.0)
    assert sized({frozenset(): ["tests/a.py::t", "tests/b.py::t", "tests/c.py::t"]}, costs) == [
        Entry((), ("tests/a.py", "tests/c.py"), Shard(1, 1)),
        Entry((), ("tests/b.py",), Shard(1, 1)),
    ]


def test_a_module_bigger_than_a_job_is_cut_by_test_across_the_fewest_jobs_that_hold_it_and_its_setup() -> None:
    fits = room(frozenset({"whisper"}))
    tests = [f"tests/m.py::t{n}" for n in range(5)]
    costs = Costs(dict.fromkeys(tests, fits * 0.32), {"tests/m.py": fits * 0.1}, 0.0, 0.0)
    assert sized({frozenset({"whisper"}): tests}, costs) == [
        Entry(("whisper",), ("tests/m.py",), Shard(index, 3)) for index in (1, 2, 3)
    ]


def test_a_test_that_does_not_fit_a_job_with_its_modules_setup_is_refused_by_name() -> None:
    fits = room(frozenset())
    costs = Costs({"tests/m.py::test_long": fits * 0.95}, {"tests/m.py": fits * 0.1}, 1.0, 0.0)
    with pytest.raises(ValueError, match=r"\['tests/m.py::test_long'\] each need more than"):
        _ = sized({frozenset(): ["tests/m.py::test_long", "tests/m.py::test_short"]}, costs)


def test_a_jobs_session_is_what_the_limit_leaves_after_what_it_pays_outside_it() -> None:
    assert session(frozenset()) > session(frozenset({"whisper"})) > session(frozenset({"streaming", "whisper"})) > 0
    assert session(frozenset()) < LIMIT * 60
