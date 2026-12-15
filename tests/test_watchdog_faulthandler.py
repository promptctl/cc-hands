"""The run's watchdog on the timer hands binds, faulthandler's: a process whose worker holds the GIL is ended, saying
where that worker was. What the run does with its timer is tests/test_watchdog.py's."""

import subprocess
import sys
from datetime import timedelta
from pathlib import Path

import pytest

HUNG_WORKER = Path(__file__).resolve().parent / "fixtures" / "hung_worker.py"
# Far short of HUNG, which the worker is armed for first.
DEADLINE = timedelta(seconds=0.5)


@pytest.mark.outside
def test_a_process_whose_worker_holds_the_gil_is_ended_by_its_watchdog_saying_where_the_worker_was(
    tmp_path: Path,
) -> None:
    dump = tmp_path / "hang.txt"
    # [LAW:no-ambient-temporal-coupling] waited on to its exit, which load delays, and could flip only by stalling the
    # worker for HUNG between two arms in a row. A timer that never fires leaves the test to pytest-timeout, the one owner
    # of a test that never finishes, which kills the worker as it ends the wait.
    ended = subprocess.run(
        [sys.executable, str(HUNG_WORKER), str(dump), str(DEADLINE.total_seconds())], capture_output=True, text=True
    )

    # A child that crashed exits 1 as well: its stderr says so beside each verdict.
    assert ended.returncode == 1, ended.stderr
    said = dump.read_text()
    # Ended by the deadline's countdown, not HUNG's: a countdown already running did not keep the later arm from taking
    # effect, as each kick needs.
    assert said.startswith(f"Timeout ({DEADLINE})!"), ended.stderr
    assert "in stuck_in_a_regex" in said, ended.stderr
