"""The run's watchdog timer: a run whose heartbeat stops for HUNG ends itself, saying where every thread was, rather than
stay up unable to hear, so whatever supervises hands, where something does, can start it again.

[LAW:one-source-of-truth] the heartbeat is the run's proof that its loop still turns, the one `heartbeat.judge` reads as
not responding; each beat kicks the watchdog, so the two cannot disagree about whether the run is making progress.
"""

import faulthandler
from collections.abc import Callable, Generator
from contextlib import contextmanager
from datetime import timedelta
from functools import partial
from pathlib import Path
from typing import Protocol, TextIO

from loguru import logger

# How long a run may go without a heartbeat before it ends itself. Well past the stalls a working run recovers from,
# which the indicator shows as not responding after three missed beats, and past the steps of a run that no beater
# covers, the brain's launch and stop and the exporter's last flush among them, each bounded in seconds; a voice app
# frozen this long is gone to its user, and a start again costs seconds.
HUNG = timedelta(seconds=60)


class WatchdogTimer(Protocol):
    """[LAW:effects-at-boundaries] the countdown a run's watchdog runs on, which ends the process when it runs out:
    FAULTHANDLER, bound by hands.daemon.cli's `parties_on`, and a fake of it in tests (tests/fakewatchdogtimer.py)."""

    def arm(self, after: timedelta, dump: TextIO) -> None:
        """Count `after` down afresh, in place of any countdown already running: once it runs out, every thread's
        traceback is written to `dump` and the process ends with exit 1. The countdown writes through `dump`'s
        descriptor, so `dump` stays open until it is disarmed; a closed one is refused with ValueError."""
        ...

    def disarm(self) -> None:
        """Stop the countdown, so nothing ends the process."""
        ...


class Faulthandler:
    """The WatchdogTimer hands runs on. faulthandler's timer is a C thread that takes no GIL: a hang that holds it, as a
    regex backtracking in a worker thread once did, runs no Python thread and no Python signal handler, SIGTERM's
    included, but this still fires. Its countdown is the process's one: a dump_traceback_later from anywhere replaces
    it, as `arm` says, and a cancel from anywhere stops it."""

    def arm(self, after: timedelta, dump: TextIO) -> None:
        faulthandler.dump_traceback_later(after.total_seconds(), exit=True, file=dump)

    def disarm(self) -> None:
        faulthandler.cancel_dump_traceback_later()


# [LAW:single-enforcer] the one adapter that reaches the process's countdown, named only by the composition root, which
# hands it on (tests/test_watchdog_boundary.py).
FAULTHANDLER = Faulthandler()


@contextmanager
def watching(path: Path, after: timedelta, timer: WatchdogTimer) -> Generator[Callable[[], None]]:
    """The watchdog for one run on `timer`, dumping into `path`, emptied for it: armed as the run begins, disarmed as it
    ends, and kicked by what it yields, which counts `after` down afresh.

    [LAW:nothing-unseen] a run its watchdog ended wrote nothing else as it went: what it dumped is logged as an error, on
    the terminal and in the audit log, before the file is emptied for this run, so a run that hangs before it is ready
    still leaves the hang before it on the log. [LAW:no-ambient-temporal-coupling] the timer is the process's, so its
    life is bound to the run that owns it: armed as the run begins, so a run stuck before its first beat ends too, and
    disarmed as it ends, inside the dump's `with`, since the countdown writes through the dump until it is disarmed. A
    restart execs inside it, which ends the timer's thread and closes the dump with the process image it belonged to.
    """
    try:
        # The run before's tracebacks where its watchdog ended it, and nothing where it did not.
        tracebacks = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        tracebacks = ""
    if tracebacks:
        logger.error(
            f"the run before stopped beating, and its watchdog ended it; where every thread was:\n{tracebacks}"
        )
    with path.open("w", encoding="utf-8") as dump:
        kick = partial(timer.arm, after, dump)
        try:
            kick()
            yield kick
        finally:
            timer.disarm()
