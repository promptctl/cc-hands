"""A test's act done as its teardown's drain waits on its work: a test marked `as_the_drain_waits(act)` has `act` done,
from a thread of its own, once the main thread waits in a serial thread's drain, through breakoff's watch. A plugin of
its own, loaded by name with `-p drainwait` beside `-p drain` in the spawned suites (tests/test_timeouts_contract_spawned.py),
where a test is marked `pytest.mark.as_the_drain_waits.with_args(act)`: an act is a callable, which a mark given one
alone would take for what it marks."""

import signal
import sys
import threading
import traceback
from collections.abc import Callable, Generator
from types import CodeType

import pytest
from breakoff import acting_inside, in_a_condition_wait_for, to_the_main_thread

from hands import threads

MARK = "as_the_drain_waits"

# The bound's signal, sent to the main thread as the drain waits: under the signal method, its handler is the bound's.
fire = to_the_main_thread(signal.SIGALRM)


def in_a_drain(code: CodeType) -> bool:
    """Whether `code` is a serial thread's drain, by its name where it is defined."""
    return (code.co_filename, code.co_qualname) == (threads.__file__, "SerialThread.drain")


def act_of(item: pytest.Item, marker: pytest.Mark) -> Callable[[], object]:
    """[LAW:parse-dont-validate] the one act a mark names."""
    args: tuple[object, ...] = marker.args
    match args:
        case (act,) if callable(act) and not marker.kwargs:
            return act
        case _:
            raise TypeError(f"{item.nodeid} is marked {MARK}{marker.args!r}, not with one act: {MARK}.with_args(act)")


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", f"{MARK}(act): act done once the teardown's drain waits on a serial thread")


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_teardown(item: pytest.Item) -> Generator[None, object, object]:
    """Outside every other teardown, so its watch spans the drain: the drain waits on a condition until its line is idle
    (`Condition.wait_for`), and each act is done at the first such wait the main thread enters, which must be the drain's."""
    acts = [act_of(item, marker) for marker in item.iter_markers(MARK)]
    watched, landed = threading.get_ident(), list[bool]()

    def where_it_lands(act: Callable[[], object]) -> Callable[[], None]:
        def acting() -> None:
            # sys documents it, the one view of another thread's frame.
            frame = sys._current_frames()[watched]
            inside = any(in_a_drain(each.f_code) for each, _ in traceback.walk_stack(frame))
            _ = act()
            # Counted once done: an act that raised was not done.
            landed.append(inside)

        return acting

    try:
        with acting_inside(in_a_condition_wait_for) as act_inside:
            for act in acts:
                threading.Thread(target=act_inside, args=(where_it_lands(act),), daemon=True).start()
            return (yield)
    finally:
        # [LAW:no-silent-failure] an act never done, or done in a wait other than the drain's, leaves the verdict to a real
        # bound's firing, or to nothing the test meant: the run's verdicts are void, so it ends in an internal error rather
        # than in a teardown failure that may stand for the one the test expects. The act is done before the main thread
        # can leave the wait it was done in.
        if landed != [True] * len(acts):
            pytest.exit(
                f"{item.nodeid}'s acts as its drain waits landed {landed}: one each, in the drain",
                returncode=pytest.ExitCode.INTERNAL_ERROR,
            )
