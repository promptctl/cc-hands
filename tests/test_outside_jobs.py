"""How tests/outside_jobs.py plans outside.yml's jobs from the outside tests and what they cost: every outside test in exactly one
job, no job's tests past what its session holds, and each job given the cache of the weights its tests load; and where a job's
session ends, on the job's own clock."""

import json
from collections import Counter, defaultdict
from types import SimpleNamespace

import conftest
import pytest
from caches import weights
from costs import module
from outside_jobs import (
    LIMIT,
    RESTORING,
    SLOWER,
    Entry,
    ends,
    filled,
    github_output,
    given,
    planned,
    room,
    session,
    sized,
)
from shards import Costs, Shard, partition
from timeouts import RELEASE

from hands.voice import hub
from hands.voice.hub import Group


def test_the_restoring_costs_are_of_the_groups_the_pins_name() -> None:
    assert set(RESTORING) == set(hub.GROUPS)


# Outside tests of three sets of weights, one module of them too big for a job, and what each costs.
OUTSIDE: dict[str, frozenset[Group]] = {
    **{f"tests/a.py::t{n}": frozenset() for n in range(3)},
    **{f"tests/b.py::t{n}": frozenset() for n in range(2)},
    **{f"tests/w.py::t{n}": frozenset({"whisper"}) for n in range(6)},
    **{f"tests/s.py::t{n}": frozenset({"streaming", "whisper"}) for n in range(2)},
}
PRICED = Costs(
    {
        **{f"tests/a.py::t{n}": room(frozenset()) * 0.3 for n in range(3)},
        **{f"tests/b.py::t{n}": room(frozenset()) * 0.1 for n in range(2)},
        **{f"tests/w.py::t{n}": room(frozenset({"whisper"})) * 0.3 for n in range(6)},
    },
    {"tests/w.py": room(frozenset({"whisper"})) * 0.1},
    room(frozenset({"streaming", "whisper"})) * 0.2,
    0.0,
)


def test_every_outside_test_is_in_exactly_one_job() -> None:
    entries = planned(OUTSIDE, PRICED)
    # A collection is the tests of its paths that load its groups, which its shards cut between them, each once.
    shards: dict[tuple[tuple[Group, ...], tuple[str, ...]], list[int]] = defaultdict(list)
    for entry in entries:
        shards[(entry.weights, entry.paths)].append(entry.shard.index)
    assert [collection for collection, held in shards.items() if sorted(held) != list(range(1, len(held) + 1))] == []
    ran = Counter(
        test
        for (names, paths), held in shards.items()
        for index in held
        for test in partition(
            [test for test, its in OUTSIDE.items() if module(test) in paths and its == frozenset(names)],
            PRICED,
            len(held),
        )[index - 1].tests
    )
    assert ran == Counter(list(OUTSIDE))


def test_no_jobs_tests_and_setups_are_priced_past_what_its_session_holds_at_the_slowest_a_runner_has_run_them() -> None:
    for entry in planned(OUTSIDE, PRICED):
        held = frozenset(entry.weights)
        tests = [test for test, its in OUTSIDE.items() if module(test) in entry.paths and its == held]
        packed = partition(tests, PRICED, entry.shard.total)[entry.shard.index - 1]
        assert packed.seconds * SLOWER <= session(held), (entry, packed)


def test_a_job_is_given_the_cache_of_the_weights_its_tests_load_and_one_whose_tests_load_none_none() -> None:
    rows = {(row["weights"], row["cache_key"]) for row in (entry.row() for entry in planned(OUTSIDE, PRICED))}
    assert rows == {
        ("none", None),
        ("whisper", weights(frozenset({"whisper"})).key),
        ("streaming,whisper", weights(frozenset({"streaming", "whisper"})).key),
    }


def test_the_weights_jobs_fill_each_cache_the_test_jobs_restore_once() -> None:
    entries = planned(OUTSIDE, PRICED)
    assert [(each["groups"], each["key"]) for each in filled(entries)] == [
        ("streaming,whisper", weights(frozenset({"streaming", "whisper"})).key),
        ("whisper", weights(frozenset({"whisper"})).key),
    ]


def test_the_plan_reaches_the_workflow_as_a_line_of_json_for_each_matrix() -> None:
    entries = planned(OUTSIDE, PRICED)
    lines = github_output(entries).splitlines()
    assert [line.split("=", 1)[0] for line in lines] == ["tests", "weights"]
    assert json.loads(lines[0].split("=", 1)[1]) == [entry.row() for entry in entries]
    assert json.loads(lines[1].split("=", 1)[1]) == filled(entries)


def test_a_cache_of_weights_is_kept_where_the_hubs_client_keeps_each_of_its_repositories_and_keyed_on_their_pins() -> (
    None
):
    pair = weights(frozenset({"streaming"}))
    assert [path.rsplit("/", 1)[1] for path in pair.paths] == [
        "models--nvidia--nemotron-speech-streaming-en-0.6b",
        "models--mlx-community--Nemotron-3-Diarization",
    ]
    assert pair.key != weights(frozenset({"streaming", "whisper"})).key != weights(frozenset({"whisper"})).key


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


def test_a_test_is_given_its_price_and_its_modules_setup_at_the_slowest_a_runner_has_run_them() -> None:
    costs = Costs({"tests/m.py::t": 10.0}, {"tests/m.py": 5.0}, 1.0, 2.0)
    assert [given(costs, "tests/m.py::t"), given(costs, "tests/n.py::u")] == [15.0 * SLOWER, 3.0 * SLOWER]


def test_a_jobs_session_ends_inside_its_limit_with_a_release_after_it_and_is_packed_as_if_its_steps_before_it_ran_slow() -> (
    None
):
    assert ends(0.0) + RELEASE < LIMIT * 60
    assert (
        ends(0.0)
        > session(frozenset())
        > session(frozenset({"whisper"}))
        > session(frozenset({"streaming", "whisper"}))
        > 0
    )


# conftest's end of the session alone, under its own name as conftest holds it, as a plugin of the run beside the options it
# reads; the suite is synchronous, so no asyncio.
ENDING_THE_SESSION = SimpleNamespace(
    pytest_addoption=conftest.pytest_addoption,
    pytest_configure_ending_the_session=conftest.pytest_configure_ending_the_session,
)


# A job whose first step runs long after any run of this test, so its session is still to end whenever the test runs.
STARTED = 4e9


def test_a_jobs_session_ends_where_its_limit_leaves_it_however_long_its_steps_before_it_took(
    pytester: pytest.Pytester,
) -> None:
    _ = pytester.makepyfile(
        f"""
from pytest_timeout import SESSION_EXPIRE_KEY

def test_the_session_ends_where_the_job_leaves_it(request):
    assert abs(request.config.stash[SESSION_EXPIRE_KEY] - {ends(STARTED)!r}) < 1
"""
    )
    ran = pytester.runpytest_inprocess("-p", "no:asyncio", f"--job-started={STARTED}", plugins=[ENDING_THE_SESSION])
    ran.assert_outcomes(passed=1)


def test_a_job_whose_steps_took_all_its_limit_leaves_its_session_runs_no_test_and_says_so(
    pytester: pytest.Pytester,
) -> None:
    _ = pytester.makepyfile("def test_nothing(): pass")
    ran = pytester.runpytest_inprocess("-p", "no:asyncio", "--job-started=0", plugins=[ENDING_THE_SESSION])
    assert ran.ret == pytest.ExitCode.USAGE_ERROR
    ran.stderr.fnmatch_lines(["*the job's session was to end * s before it began*"])


def test_a_run_bounded_by_its_jobs_start_and_a_session_timeout_runs_no_test(pytester: pytest.Pytester) -> None:
    _ = pytester.makepyfile("def test_nothing(): pass")
    ran = pytester.runpytest_inprocess(
        "-p", "no:asyncio", f"--job-started={STARTED}", "--session-timeout=10", plugins=[ENDING_THE_SESSION]
    )
    assert ran.ret == pytest.ExitCode.USAGE_ERROR
    ran.stderr.fnmatch_lines(["*give it no --session-timeout*"])
