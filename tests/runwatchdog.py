"""The run's watchdog: a process of its own, beside a pytest run, that ends the run when a test's bound has come due and
the bound's handler has not begun within GRACE, and says which test it was. A bound whose handler runs ends its test with
its report (tests/timeouts.py). One whose handler cannot begin, because the main thread runs no Python, ends the run here.

Why a process, when faulthandler's countdown can end a process from a C thread of its own: that countdown is the
process's one, the one hands' own watchdog runs on (src/hands/daemon/watchdog.py), and it writes stacks alone. Stacks
name an async test only if its frame is on the main thread's, and a test waiting in its loop's select is not. This
process says the node id the run told it, and leaves the stacks to faulthandler, answering `ENDING`.

    python runwatchdog.py <the run's pid> <grace in seconds>

The run tells it, a line at a time on its stdin, of each bound it arms and each it stops (`encoded`). The watchdog ends
when that pipe ends, as the run does however it ends. When a bound and the grace after it pass with no line heard since,
it says so on its stderr, the run's terminal, and sends the run `ENDING`."""

import json
import os
import select
import signal
import subprocess
import sys
import time
from dataclasses import dataclass

# The signal the watchdog ends the run with. The run registers faulthandler for it (tests/timeouts.py's `watching`), on
# the terminal as the watchdog starts and chained to its default action: faulthandler writes every thread's stack there
# from C, with no Python and no GIL, and the default action ends the run. A user signal, so faulthandler.enable and
# .disable, which pytest's own faulthandler plugin calls in every run, a run nested in-process among them, never move
# where its stacks go. SIGUSR1 is hands' restart signal.
ENDING = signal.SIGUSR2

# How long after a bound comes due its handler has to begin before the watchdog ends the run. The handler begins as soon
# as the main thread runs Python again, so this covers only how late a loaded machine delivers the signal and schedules
# the thread. A unit-layer test's bound and this together fit inside a CI unit job (conftest's LAYER_BOUNDS).
GRACE = 10.0


@dataclass(frozen=True)
class Watching:
    """A test's bound, as the run tells the watchdog of it: the test's node id, and the seconds the run armed it for (the
    bound, or what was left of it as a phase resumed it)."""

    test: str
    seconds: float


def encoded(watching: Watching | None) -> bytes:
    """[LAW:one-source-of-truth] the line the run writes to tell the watchdog of a bound armed, or of one stopped (None),
    and the one `decoded` reads: JSON, which escapes a newline in a node id, so a line is always one."""
    return json.dumps(None if watching is None else [watching.test, float(watching.seconds)]).encode() + b"\n"


def decoded(line: bytes) -> Watching | None:
    """[LAW:parse-dont-validate] the bound `line` tells of, None for one stopped. [LAW:no-silent-failure] a line `encoded`
    could not have written is this module's own error: it ends the watchdog with its traceback on the terminal, and the
    run's next line fails on the closed pipe."""
    match json.loads(line):
        case None:
            return None
        case [str(test), float(seconds)]:
            return Watching(test, seconds)
        case told:
            raise ValueError(f"the run told the watchdog {told!r}, which is neither a bound nor a stop")


@dataclass(frozen=True)
class Watched:
    """A bound the watchdog watches, and when, on its monotonic clock, it and the grace after it have passed."""

    watching: Watching
    due: float


@dataclass(frozen=True)
class Heard:
    """[LAW:effects-at-boundaries] what the watchdog has heard of the run, as its loop reads it: the bound it watches,
    None with none, and the start of a line the run has not ended yet."""

    watched: Watched | None
    unread: bytes

    def hearing(self, chunk: bytes, now: float, grace: float) -> "Heard":
        """What the watchdog has heard once it reads `chunk` at `now`: each line the run ends stands in for the one before
        it, and a line it has not ended waits for the rest."""
        *lines, unread = (self.unread + chunk).split(b"\n")
        watched = self.watched
        for line in lines:
            match decoded(line):
                case Watching() as watching:
                    watched = Watched(watching, now + watching.seconds + grace)
                case None:
                    watched = None
        return Heard(watched, unread)


def said(watched: Watched, grace: float) -> str:
    """What the watchdog says as it ends the run: what it saw, and nothing it could only guess. The stacks that follow
    show why the handler never began."""
    return (
        f"\n{watched.watching.test}: its bound came due {watched.watching.seconds:.1f} s after the run last armed it, and"
        f" its handler had not begun {grace:.1f} s later, so the run's main thread has run no Python since. The run's"
        " watchdog ends the run (tests/runwatchdog.py); every thread's stack follows.\n"
    )


def written(fd: int, data: bytes) -> None:
    """`data` written whole to `fd`: a pipe takes a write longer than PIPE_BUF in parts, as a long node id's line can be."""
    while data:
        data = data[os.write(fd, data) :]


def watch(run: int, grace: float) -> None:
    """[LAW:effects-at-boundaries] the watchdog's loop: it waits on the run's next line until the bound it watches is due,
    then ends the run. It ends itself when the run's pipe does."""
    heard = Heard(None, b"")
    while True:
        wait = None if heard.watched is None else max(0.0, heard.watched.due - time.monotonic())
        readable, _, _ = select.select([sys.stdin.fileno()], list[int](), list[int](), wait)
        match readable, heard.watched:
            case [], Watched() as due:
                try:
                    written(sys.stderr.fileno(), said(due, grace).encode())
                # [LAW:no-silent-failure] the run ends though its terminal took no word of why: the stacks still follow.
                finally:
                    os.kill(run, ENDING)
                return
            case _:
                chunk = os.read(sys.stdin.fileno(), 65536)
                if not chunk:
                    return
                heard = heard.hearing(chunk, time.monotonic(), grace)


class Process:
    """The watchdog as the run reaches it: its process, told of each bound through the write end of its stdin."""

    def __init__(self, process: subprocess.Popen[bytes], told: int) -> None:
        self._process = process
        self._told = told

    @staticmethod
    def started(grace: float) -> "Process":
        """The watchdog of this process's run, started now, in a session of its own: a terminal's Ctrl-C, sent to the
        run's foreground process group, reaches the run and not its watchdog. The pipe's write end is not inherited by
        anything the run starts (PEP 446), so it ends exactly when the run does."""
        heard_end, told = os.pipe()
        process = subprocess.Popen(
            [sys.executable, "-I", __file__, str(os.getpid()), str(grace)], stdin=heard_end, start_new_session=True
        )
        os.close(heard_end)
        return Process(process, told)

    def watch(self, watching: Watching | None) -> None:
        written(self._told, encoded(watching))

    def close(self) -> None:
        """The pipe ended, which ends the watchdog, and the watchdog waited on. [LAW:no-silent-failure] one that ended
        before the run did, killed or on its own error, says so: the run went unwatched from then."""
        os.close(self._told)
        if (code := self._process.wait()) != 0:
            raise RuntimeError(
                f"the run's watchdog (tests/runwatchdog.py) ended before the run did, with {code}: a test whose bound's"
                " handler could not begin went unwatched from then"
            )


if __name__ == "__main__":
    watch(int(sys.argv[1]), float(sys.argv[2]))
