"""hands' watchdog counts down on faulthandler's timer, the process's one, which an arm or a cancel from anywhere moves:
only `hands.daemon.watchdog`'s adapter reaches it, and only the composition root names that adapter, handing it on as
the run's `WatchdogTimer` (tests/fakewatchdogtimer.py stands in for it)."""

from pathlib import Path

import pytest
from test_children_boundary import ROOT, names

import hands

# What moves the process's countdown.
COUNTDOWN = ("faulthandler.dump_traceback_later", "faulthandler.cancel_dump_traceback_later")


@pytest.mark.parametrize("moves", COUNTDOWN)
def test_only_the_watchdog_adapter_moves_the_process_countdown(moves: str) -> None:
    assert names(Path(hands.__file__).parent, moves).keys() <= {"daemon/watchdog.py"}


def test_only_the_root_names_the_watchdog_adapter() -> None:
    assert names(Path(hands.__file__).parent, "hands.daemon.watchdog.Faulthandler").keys() <= {ROOT}
