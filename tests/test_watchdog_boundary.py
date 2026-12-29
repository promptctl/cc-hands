"""hands' watchdog counts down on faulthandler's timer, the process's one, which an arm or a cancel from anywhere moves:
only `hands.daemon.watchdog`'s adapter reaches it, and only the composition root names that adapter, handing it on as
the run's `WatchdogTimer` (tests/fakewatchdogtimer.py stands in for it)."""

import pytest
from effectscan import COUNTDOWN, WATCHDOG, hands_effects


@pytest.mark.parametrize("moves", COUNTDOWN)
def test_only_the_watchdog_adapter_moves_the_process_countdown(moves: str) -> None:
    assert hands_effects().uses[moves].keys() <= {"daemon/watchdog.py"}


def test_only_the_root_names_the_watchdog_adapter() -> None:
    assert hands_effects().uses[WATCHDOG].keys() <= {"daemon/cli.py"}
