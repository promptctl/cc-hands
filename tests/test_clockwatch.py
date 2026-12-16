"""The record of what test modules reach of the machine's time (tests/clockwatch.py), and its verdict against the modules
held to move and held for good.

A run's waits are made in `library.py`, a module beside its tests/ that the code scan never reads, so what a test is
charged for them is what the watch saw its work do, and what a module under tests/ is charged for its own code is the
scan's."""

import ast
import inspect
import itertools
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from pathlib import Path
from types import MappingProxyType

import pytest
from clockscan import WAITS, Deadline, resolved
from clockwatch import UNPHASED, Checked, Permanent, Unchecked, Watch, Whole, coverage, methods, verdict
from conftest import beside_the_suite

from hands.clock import Clock

# Each wait the watch knows, made for what it is handed, and each other reach of hands' clock, by its name there.
LIBRARY = """
import asyncio, concurrent.futures, contextlib, queue, threading, time
from hands.clock import SYSTEM


def wait(seconds):
    time.sleep(seconds)


async def nap(seconds):
    await asyncio.sleep(seconds)


def looped(main):
    return lambda seconds: asyncio.run(main(seconds))


async def limited(seconds):
    async with asyncio.timeout(seconds):
        pass


async def deadline(seconds):
    async with asyncio.timeout_at(None if seconds is None else asyncio.get_running_loop().time() + seconds):
        pass


async def done(seconds):
    future = asyncio.get_running_loop().create_future()
    future.set_result(None)
    await asyncio.wait_for(future, seconds)


async def finished(seconds):
    await asyncio.wait([asyncio.ensure_future(asyncio.sleep(0))], timeout=seconds)


def condition(seconds):
    with (held := threading.Condition()):
        held.wait(seconds)


def condition_holds(seconds):
    with (held := threading.Condition()):
        held.wait_for(lambda: False, seconds)


def joined(seconds):
    released = threading.Event()
    thread = threading.Thread(target=released.wait)
    thread.start()
    thread.join(seconds)
    released.set()
    thread.join()


def got(seconds):
    with contextlib.suppress(queue.Empty):
        queue.Queue().get(True, seconds)


def resulted(seconds):
    with contextlib.suppress(TimeoutError):
        concurrent.futures.Future().result(seconds)


def waited(seconds):
    concurrent.futures.wait((concurrent.futures.Future(),), seconds)


def held(seconds):
    with (condition := threading.Condition()):
        SYSTEM.wait_on(condition, lambda: False, seconds)


async def slept(seconds):
    await SYSTEM.sleep(seconds)


# hands' timeout refuses a block entered as its deadline comes, as one of no seconds is.
async def bounded(seconds):
    with contextlib.suppress(TimeoutError):
        async with SYSTEM.timeout(seconds):
            pass


async def scheduled(_seconds):
    SYSTEM.call_at(0, lambda: None).cancel()


CALLS = {
    "time.sleep": wait,
    "asyncio.sleep": looped(nap),
    "asyncio.timeout": looped(limited),
    "asyncio.timeout_at": looped(deadline),
    "asyncio.wait_for": looped(done),
    "asyncio.wait": looped(finished),
    "threading.Timer": lambda seconds: threading.Timer(seconds, lambda: None).cancel(),
    "threading.Event.wait": lambda seconds: threading.Event().wait(seconds),
    "threading.Condition.wait": condition,
    "threading.Condition.wait_for": condition_holds,
    "threading.Semaphore.acquire": lambda seconds: threading.Semaphore(0).acquire(True, seconds),
    "threading.Thread.join": joined,
    "queue.Queue.get": got,
    "concurrent.futures.Future.result": resulted,
    "concurrent.futures.wait": waited,
    "hands.clock.SystemClock.sleep": looped(slept),
    "hands.clock.SystemClock.sleep_blocking": lambda seconds: SYSTEM.sleep_blocking(seconds),
    "hands.clock.SystemClock.wait_on": held,
    "hands.clock.SystemClock.timeout": looped(bounded),
    "hands.clock.SystemClock.now": lambda _seconds: SYSTEM.now(),
    "hands.clock.SystemClock.wall": lambda _seconds: SYSTEM.wall(),
    "hands.clock.SystemClock.token": lambda _seconds: SYSTEM.token(4),
    "hands.clock.SystemClock.uuid": lambda _seconds: SYSTEM.uuid(),
    "hands.clock.SystemClock.call_at": looped(scheduled),
}
"""

# What needs the outside in a run's own suite: the watch is handed its predicate, as conftest hands it tests/marks.py's
# `needs_the_outside`.
OUTSIDE = "lambda item: item.get_closest_marker('outside') is not None"

# A module of tests that reach nothing.
QUIET = "def test_waits_on_nothing():\n    pass\n"

# A module held for what its run reaches alone.
UNREACHED = MappingProxyType({"test_quiet.py": frozenset[str]()})

# Held for good for the party a module reaches, and for the `time` its source imports.
TIME = Permanent("a party", frozenset({"time"}))


def run(
    pytester: pytest.Pytester,
    monkeypatch: pytest.MonkeyPatch,
    modules: Mapping[str, str],
    *args: str,
    to_move: Mapping[str, AbstractSet[str]] = MappingProxyType({}),
    permanent: Mapping[str, Permanent] = MappingProxyType({}),
    hooks: str = "",
    at: str = "tests",
) -> pytest.RunResult:
    """A run of `modules` under tests/, each by its name with the source it holds."""
    _ = beside_the_suite(pytester, monkeypatch).makepyfile(library=LIBRARY)
    _ = pytester.makepyfile(**{f"tests/{name}": source for name, source in modules.items()})
    _ = pytester.makepyfile(
        **{
            "tests/conftest": f"import clockwatch\nfrom clockwatch import Permanent\n\ndef pytest_configure(config):\n    clockwatch.register(config, {dict(to_move)!r}, {dict(permanent)!r}, {OUTSIDE})\n{hooks}"
        }
    )
    return pytester.runpytest_subprocess(at, "-p", "no:randomly", *args)


def summary(lines: Sequence[str], title: str) -> dict[str, set[str]]:
    """Each line of the run's summary section `title`, by what it names, with what it lists."""
    start = next((at for at, line in enumerate(lines) if title in line), len(lines))
    listed = itertools.takewhile(lambda line: line and not line.startswith("="), lines[start + 1 :])
    return {name: names(facilities) for name, _, facilities in (line.rpartition(": ") for line in listed)}


def names(listed: str) -> set[str]:
    """[LAW:parse-dont-validate] The names a summary line lists, as the watch prints them: a list of each by its name."""
    value: object = ast.literal_eval(listed)
    match value:
        case [*named] if all(isinstance(name, str) for name in named):
            return {str(name) for name in named}
        case _:
            raise AssertionError(f"a summary line lists {listed}")


def charged(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch, modules: Mapping[str, str], hooks: str = ""
) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """Each module the run charged, with what it was charged, and where the run was as it saw what it reached as no
    test's own work, with that."""
    result = run(pytester, monkeypatch, modules, hooks=hooks)
    result.assert_outcomes(passed=sum(source.count("def test_") for source in modules.values()))
    assert result.ret == pytest.ExitCode.TESTS_FAILED
    return summary(result.outlines, "beyond what TO_MOVE or PERMANENT hold"), summary(
        result.outlines, "reached as no test's own work"
    )


def call(facility: str, handed: float | None) -> str:
    return f"from library import CALLS\n\ndef test_reaches():\n    CALLS[{facility!r}]({handed!r})\n"


@pytest.mark.outside
def test_each_wait_is_charged_by_its_name_alone_handed_seconds_and_not_handed_none_and_each_other_reach_of_hands_clock_always(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every row of the watch's table read at its place, and every method of hands' clock: a wrong place charges a wait of
    none, or none of the wait it reads past, and a wait the watch stands in for that the call makes in turn names one the
    test never made."""
    # Every method of the Clock hands reads, on the machine's.
    clock = {f"hands.clock.SystemClock.{name}" for name in methods(Clock)}
    slug = {facility: facility.replace(".", "_").lower() for facility in WAITS.keys() | clock}
    waiting = {f"test_{slug[facility]}_waits": facility for facility in WAITS.keys() | clock}
    none = {
        f"test_{slug[facility]}_none": (facility, None if isinstance(place, Deadline) else 0)
        for facility, place in WAITS.items()
    }
    found, _ = charged(
        pytester,
        monkeypatch,
        {module: call(facility, 0.001) for module, facility in waiting.items()}
        | {module: call(*handed) for module, handed in none.items()},
    )
    assert {module: found.get(f"{module}.py", set()) for module in waiting} == {
        module: {facility} for module, facility in waiting.items()
    }
    assert not {module for module in found if module.endswith("_none.py")}


@pytest.mark.outside
def test_a_tests_own_work_is_charged_to_its_module_and_what_is_no_tests_is_named_by_where_the_run_was(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A test's call and the setup and teardown of each fixture that serves its module alone, a function's, a class's or
    the module's, are its work, and so is what they start in their context: a task, a callback, a thread
    `asyncio.to_thread` starts, and an async fixture's teardown, which pytest-asyncio runs in its setup's. A hook, a
    package's or the session's fixture, a finalizer a test adds to itself and a thread are no test's, and each reaches by a
    facility of its own, so the run names each by where it was."""
    hooks = "\nimport threading\n\ndef pytest_runtest_setup(item):\n    threading.Event().wait(0.001)\n"
    owned = {
        "test_async": "import pytest\nfrom library import nap\n\n@pytest.mark.asyncio\nasync def test_naps():\n    await nap(0.001)\n",
        "test_task": "import asyncio\nfrom library import nap\n\ndef test_spawns():\n    async def main():\n        await asyncio.create_task(nap(0.001))\n    asyncio.run(main())\n",
        "test_callback": "import asyncio\nfrom library import wait\n\ndef test_schedules():\n    async def main():\n        asyncio.get_running_loop().call_soon(wait, 0.001)\n        await asyncio.sleep(0)\n    asyncio.run(main())\n",
        "test_to_thread": "import asyncio\nfrom library import wait\n\ndef test_hands_off():\n    asyncio.run(asyncio.to_thread(wait, 0.001))\n",
        "test_own_fixture": "import pytest\nfrom library import wait\n\n@pytest.fixture\ndef waited():\n    wait(0.001)\n\ndef test_uses(waited):\n    pass\n",
        "test_own_fixture_none": "import pytest\nfrom library import wait\n\n@pytest.fixture\ndef yielded():\n    wait(0)\n\ndef test_uses(yielded):\n    pass\n",
        "test_async_teardown": "import pytest, pytest_asyncio\nfrom library import nap\n\n@pytest_asyncio.fixture\nasync def napping():\n    yield\n    await nap(0.001)\n\n@pytest.mark.asyncio\nasync def test_naps(napping):\n    pass\n",
        "test_torn": "import pytest\nfrom library import CALLS\n\n@pytest.fixture\ndef torn():\n    yield\n    CALLS['hands.clock.SystemClock.wall'](0)\n\ndef test_uses(torn):\n    pass\n",
        "test_module_fixture": "import pytest\nfrom library import CALLS\n\n@pytest.fixture(scope='module')\ndef shared():\n    CALLS['threading.Timer'](0.001)\n    yield\n    CALLS['hands.clock.SystemClock.sleep_blocking'](0.001)\n\ndef test_uses(shared):\n    pass\n",
        "test_class_fixture": "import pytest\nfrom library import wait\n\nclass TestShared:\n    @pytest.fixture(scope='class')\n    def shared(self):\n        wait(0.001)\n\n    def test_uses(self, shared):\n        pass\n",
        # A helper under tests/ is charged for its own code, and the test that calls it for what its work waits on.
        "helper": "import time\n\ndef wait():\n    time.sleep(0.001)\n",
        "test_user": "from helper import wait\n\ndef test_waits():\n    wait()\n",
        "test_spelled": "import time\nfrom library import wait\n\ndef test_waits():\n    wait(0.001)\n",
    }
    unowned = {
        "pkg/__init__": "",
        "pkg/conftest": "import pytest\nfrom library import CALLS\n\n@pytest.fixture(scope='package')\ndef packaged():\n    CALLS['hands.clock.SystemClock.now'](0)\n",
        "pkg/test_package_fixture": "def test_uses(packaged):\n    pass\n",
        "test_session_fixture": "import pytest\nfrom library import CALLS\n\n@pytest.fixture(scope='session')\ndef everyone():\n    CALLS['threading.Timer'](0.001)\n    yield\n    CALLS['hands.clock.SystemClock.sleep_blocking'](0.001)\n\ndef test_uses(everyone):\n    pass\n",
        "test_finalized": "from library import CALLS\n\ndef test_adds(request):\n    request.addfinalizer(lambda: CALLS['hands.clock.SystemClock.uuid'](0))\n",
        "test_threaded": "import threading\nfrom library import CALLS\n\ndef test_starts():\n    thread = threading.Thread(target=CALLS['hands.clock.SystemClock.token'], args=(0,))\n    thread.start()\n    thread.join()\n",
    }
    found, harness = charged(pytester, monkeypatch, owned | unowned, hooks=hooks)
    assert found == {
        "test_async.py": {"asyncio.sleep"}, "test_task.py": {"asyncio.sleep"}, "test_callback.py": {"time.sleep"},
        "test_to_thread.py": {"time.sleep"}, "test_own_fixture.py": {"time.sleep"}, "test_async_teardown.py": {"asyncio.sleep"},
        "test_torn.py": {"hands.clock.SystemClock.wall"}, "test_module_fixture.py": {"threading.Timer", "hands.clock.SystemClock.sleep_blocking"},
        "test_class_fixture.py": {"time.sleep"}, "helper.py": {"time", "time.sleep"}, "test_user.py": {"time.sleep"},
        "test_spelled.py": {"time", "time.sleep"}, "conftest.py": {".wait"},
    }  # fmt: skip
    where = {
        "setting up tests/test_task.py": {"threading.Event.wait"},
        "the package-scoped fixture packaged": {"hands.clock.SystemClock.now"},
        "the session-scoped fixture everyone": {"threading.Timer", "hands.clock.SystemClock.sleep_blocking"},
        "tearing down tests/test_finalized.py": {"hands.clock.SystemClock.uuid"},
        UNPHASED.where: {"hands.clock.SystemClock.token"},
    }
    assert {name: harness.get(name) for name in where} == where


def test_a_coroutine_function_the_watch_stands_in_for_is_still_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    Watch(tmp_path, monkeypatch, {}, {}, lambda _item: False).install()
    assert all(inspect.iscoroutinefunction(resolved(f"asyncio.{name}")) for name in ("sleep", "wait_for", "wait"))


# Every module under tests/ the verdicts below read.
PRESENT = frozenset({"test_free.py", "test_held.py", "test_run.py", "test_quiet.py", "test_waits.py", "test_source.py"})


def test_a_module_held_by_no_entry_is_charged_all_its_source_and_its_run_reach_and_a_held_one_only_its_source_beyond_its_entry() -> (
    None
):
    scanned = {"test_free.py": {"uuid"}, "test_held.py": {"time", "uuid"}}
    seen = {"test_free.py": {"time.sleep"}, "test_held.py": {"asyncio.sleep"}, "test_run.py": {"threading.Event.wait"}}
    held = {"test_held.py": {"time"}, "test_run.py": set[str]()}
    found = verdict(present=PRESENT, scanned=scanned, seen=seen, held=held, unmarked={}, ran=Whole())
    assert found.unheld == {"test_free.py": {"uuid", "time.sleep"}, "test_held.py": {"uuid"}}


@pytest.mark.parametrize("ran", [Whole(), Unchecked(("tests were deselected",))])
def test_an_entry_holding_a_reach_its_source_no_longer_makes_or_whose_module_is_gone_fails_any_run(
    ran: Whole | Unchecked,
) -> None:
    held = {
        "test_held.py": {"time", "uuid"},
        "test_source.py": {"time"},
        "test_gone.py": {"time"},
        "test_was.py": set[str](),
    }
    found = verdict(present=PRESENT, scanned={"test_held.py": {"time"}}, seen={}, held=held, unmarked={}, ran=ran)
    assert (found.stale_reaches, found.absent) == (
        {"test_held.py": {"uuid"}, "test_source.py": {"time"}},
        {"test_gone.py", "test_was.py"},
    )
    assert found.fails()


def test_a_module_held_for_its_run_alone_that_reached_nothing_fails_only_a_run_that_can_tell_and_any_other_says_why_not() -> (
    None
):
    held = {"test_quiet.py": set[str](), "test_waits.py": set[str](), "test_source.py": {"time"}}
    read = {"present": PRESENT, "scanned": {"test_source.py": {"time"}}, "seen": {"test_waits.py": {"time.sleep"}}}
    whole = verdict(**read, held=held, unmarked={}, ran=Whole())
    assert whole.stale == Checked({"test_quiet.py"})
    assert whole.fails()
    part = verdict(**read, held=held, unmarked={}, ran=Unchecked(("tests were deselected",)))
    assert part.stale == Unchecked(("tests were deselected",))
    assert not part.fails()
    assert not verdict(
        **read, held={"test_waits.py": set[str](), "test_source.py": {"time"}}, unmarked={}, ran=Whole()
    ).fails()


def test_a_test_of_a_module_held_for_good_that_the_unit_layer_would_run_fails_the_verdict() -> None:
    unmarked = {"test_source.py": ["test_source.py::test_unit"]}
    found = verdict(
        present=PRESENT, scanned={}, seen={}, held={}, unmarked=unmarked, ran=Unchecked(("it did not pass",))
    )
    assert found.fails()


def test_a_module_held_both_to_move_and_for_good_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(pytest.UsageError, match=r"held both to move and for good .*\['test_quiet.py'\]"):
        _ = Watch(
            tmp_path, monkeypatch, UNREACHED, {"test_quiet.py": Permanent("a party", frozenset())}, lambda _: False
        )


@pytest.mark.parametrize(
    ("passed", "skipped", "deselected", "unran", "why"),
    [
        (False, False, False, 0, "it did not pass"),
        (True, True, False, 0, "a test was skipped"),
        (True, False, True, 0, "tests were deselected"),
        (True, False, False, 3, "3 test modules did not run"),
    ],
)
def test_a_run_cannot_tell_for_each_fact_that_keeps_it_from_seeing_every_runs_reaches(
    passed: bool, skipped: bool, deselected: bool, unran: int, why: str
) -> None:
    assert coverage(passed=passed, skipped=skipped, deselected=deselected, unran=unran) == Unchecked((why,))


def test_a_run_that_passed_with_every_module_run_and_nothing_skipped_or_deselected_is_the_whole_suite() -> None:
    assert coverage(passed=True, skipped=False, deselected=False, unran=0) == Whole()
    assert coverage(passed=False, skipped=True, deselected=True, unran=2) == Unchecked(
        ("it did not pass", "a test was skipped", "tests were deselected", "2 test modules did not run")
    )


@pytest.mark.outside
def test_a_module_held_both_to_move_and_for_good_stops_the_run_before_any_test(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = run(
        pytester,
        monkeypatch,
        {"test_quiet": QUIET},
        to_move=UNREACHED,
        permanent={"test_quiet.py": Permanent("a party", frozenset())},
    )
    assert result.ret == pytest.ExitCode.USAGE_ERROR
    assert "held both to move and for good (tests/clockwatch.py): ['test_quiet.py']" in result.stderr.str()


@pytest.mark.outside
def test_a_test_of_a_module_held_for_good_that_the_unit_layer_would_run_fails_the_run(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Each reaches the machine's time in its source, as its entry holds, so none of them is stale.
    reaching = "import time\n\nimport pytest\n\n"
    marked = f"{reaching}@pytest.mark.outside\ndef test_outside():\n    time.monotonic()\n"
    held = {
        "test_module_marked": f"{reaching}pytestmark = pytest.mark.outside\n\ndef test_outside():\n    time.monotonic()\n",
        "test_each_marked": marked,
    }
    clean = run(pytester, monkeypatch, held, permanent={f"{name}.py": TIME for name in held})
    assert clean.ret == pytest.ExitCode.OK
    # A run that could tell, and found no entry stale, says so: nothing printed would read as a run the watch never judged.
    checked = next(at for at, line in enumerate(clean.outlines) if "checked by the whole suite's run" in line)
    assert clean.outlines[checked + 1] == "none"
    modules = {**held, "test_mixed": f"{marked}\n\ndef test_unit():\n    time.monotonic()\n"}
    result = run(pytester, monkeypatch, modules, permanent={f"{name}.py": TIME for name in modules})
    assert result.ret == pytest.ExitCode.TESTS_FAILED
    assert (
        result.outlines[result.outlines.index("test_mixed.py, held for good: a party") + 1]
        == "tests/test_mixed.py::test_unit"
    )
    assert not {f"tests/{name}.py::test_outside" for name in modules} & set(result.outlines)


@pytest.mark.outside
@pytest.mark.parametrize(
    "through", [True, False], ids=["its-tests-named-through-the-link", "its-tests-named-by-their-own-path"]
)
def test_a_run_whose_root_is_a_symlink_to_the_checkout_is_watched(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch, through: bool
) -> None:
    # A checkout of its own for each: the code pytest rewrites and caches keeps the path it was first loaded by.
    link = pytester.path.parent / f"{pytester.path.name}-link"
    link.symlink_to(pytester.path)
    result = run(
        pytester,
        monkeypatch,
        {"test_waits": "from library import wait\n\ndef test_waits():\n    wait(0.001)\n"},
        "--rootdir",
        str(link),
        at=str(link / "tests") if through else "tests",
    )
    assert result.ret == pytest.ExitCode.TESTS_FAILED
    assert "test_waits.py: ['time.sleep']" in result.outlines


@pytest.mark.outside
def test_a_held_module_whose_source_reaches_beyond_its_entry_fails_a_run_of_any_part_naming_the_reach_and_its_entry_no_longer_made(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its run's reaches stay held whole, so the wait its test makes is not named."""
    modules = {
        "test_held": "import uuid\nfrom library import wait\n\ndef test_waits():\n    wait(0.001)\n",
        "test_quiet": QUIET,
    }
    result = run(pytester, monkeypatch, modules, "-k", "test_waits", to_move={"test_held.py": {"secrets"}})
    assert result.ret == pytest.ExitCode.TESTS_FAILED
    assert summary(result.outlines, "beyond what TO_MOVE or PERMANENT hold") == {"test_held.py": {"uuid"}}
    assert summary(result.outlines, "for a reach its source no longer makes") == {"test_held.py": {"secrets"}}
    held = run(pytester, monkeypatch, modules, "-k", "test_waits", to_move={"test_held.py": {"uuid"}})
    assert held.ret == pytest.ExitCode.OK


@pytest.mark.outside
def test_an_entry_never_reached_fails_a_run_of_the_whole_suite_and_no_part_of_it(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    quiet = f"{QUIET}\ndef test_neither():\n    pass\n"
    whole = run(pytester, monkeypatch, {"test_quiet": quiet}, to_move=UNREACHED)
    assert whole.ret == pytest.ExitCode.TESTS_FAILED
    assert "test_quiet.py" in whole.outlines
    some = run(pytester, monkeypatch, {"test_quiet": quiet}, "-k", "nothing", to_move=UNREACHED)
    assert some.ret == pytest.ExitCode.OK
    assert "this run could not tell: tests were deselected" in some.outlines


@pytest.mark.outside
def test_a_run_that_runs_no_test_or_ignores_a_module_is_not_the_whole_suite(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    modules = {"test_quiet": QUIET, "test_other": QUIET}
    assert run(pytester, monkeypatch, modules, "--co", to_move=UNREACHED).ret == pytest.ExitCode.OK
    assert (
        run(pytester, monkeypatch, modules, "--ignore", "tests/test_other.py", to_move=UNREACHED).ret
        == pytest.ExitCode.OK
    )


@pytest.mark.outside
def test_an_xfail_does_not_keep_the_whole_suite_from_proving_an_entry_stale(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    quiet = "import pytest\n\n@pytest.mark.xfail(strict=True)\ndef test_fails():\n    assert False\n"
    result = run(pytester, monkeypatch, {"test_quiet": quiet}, to_move=UNREACHED)
    assert result.ret == pytest.ExitCode.TESTS_FAILED
    assert "test_quiet.py" in result.outlines


@pytest.mark.outside
def test_a_run_that_says_it_deselected_nothing_is_still_the_whole_suite(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    hooks = "\ndef pytest_collection_modifyitems(config, items):\n    config.hook.pytest_deselected(items=[])\n"
    result = run(pytester, monkeypatch, {"test_quiet": QUIET}, hooks=hooks, to_move=UNREACHED)
    assert result.ret == pytest.ExitCode.TESTS_FAILED
    assert "test_quiet.py" in result.outlines


@pytest.mark.outside
def test_code_a_test_writes_for_another_interpreter_is_charged_to_it(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    found, _ = charged(
        pytester,
        monkeypatch,
        {
            "test_child": 'import subprocess, sys\n\ndef test_spawns():\n    subprocess.run([sys.executable, "-c", "import time"], check=True)\n'
        },
    )
    assert "time" in found["test_child.py"]
