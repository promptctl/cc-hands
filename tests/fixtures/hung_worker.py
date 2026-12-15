"""A process hung as hands' daemon once hung, on the watchdog timer hands.daemon.cli binds: a worker thread backtracks in
a regex, which holds the GIL, so no Python thread runs and only the timer's own thread can end it.

    python hung_worker.py <dump> <deadline seconds>

From the frame the hang holds, it arms the timer for HUNG, as a run's start does, then at once for the deadline, and is
ended by it, with every thread's traceback in <dump>.
"""

import re
import sys
import threading
from datetime import timedelta
from pathlib import Path

from fakemachine import UNMANAGED

from hands.daemon import cli
from hands.daemon.watchdog import HUNG


def main() -> None:
    dump_at, deadline = Path(sys.argv[1]), timedelta(seconds=float(sys.argv[2]))
    timer = cli.parties_on(UNMANAGED).watchdog_timer
    with dump_at.open("w", encoding="utf-8") as dump:

        def stuck_in_a_regex() -> None:
            # Armed from inside the frame the hang holds, so the dump names it however late the worker is scheduled, and
            # twice in a row, so only a stall of HUNG between the two arms could let the first one fire.
            timer.arm(HUNG, dump)
            timer.arm(deadline, dump)
            _ = re.search(r"(a+)+$", "a" * 40 + "b")

        worker = threading.Thread(target=stuck_in_a_regex, name="worker")
        worker.start()
        worker.join()


if __name__ == "__main__":
    main()
