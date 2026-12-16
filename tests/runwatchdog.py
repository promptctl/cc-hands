"""The run's watchdog: a process of its own, beside a pytest run, that ends the run when a test's bound has fired and the
firing's handler has not begun within GRACE, and says which test it was. A firing whose handler runs ends its test with
its report (tests/timeouts.py). One whose handler cannot run, because the main thread runs no Python, can be ended only
from outside the process, and named only by what the run said before it stopped.

    python runwatchdog.py <the run's pid> <grace in seconds>

The run tells it, a line at a time on its stdin, each bound it arms ("<seconds> <the test's node id>") and each time it
stands the watchdog down (an empty line). The watchdog ends when that pipe ends, as the run does however it ends. When
a bound and the grace after it pass with no line heard since, it says so on its stderr, the run's terminal, and sends
the run SIGABRT. pytest's faulthandler then writes every thread's stack to the terminal, and the process ends."""

import os
import select
import signal
import subprocess
import sys
import time
from dataclasses import dataclass

# How long after a bound fires its handler has to begin before the watchdog ends the run. The handler begins as soon as
# the main thread runs Python again, so this covers only how late a loaded machine delivers the signal and schedules
# the thread. A unit-layer test's bound and this together fit inside a CI unit job (conftest's LAYER_BOUNDS).
GRACE = 10.0


@dataclass(frozen=True)
class Watched:
    """A test's bound, armed: the test it bounds, the seconds the run armed it for (the bound, or what was left of it as a
    phase resumed it), and when, on the watchdog's monotonic clock, those seconds and the grace after them have passed."""

    test: str
    seconds: float
    due: float


def heard(line: str, now: float, grace: float) -> Watched | None:
    """[LAW:parse-dont-validate] what the run said in `line`, heard at `now`: a bound armed, or None, the watchdog stood
    down. [LAW:no-silent-failure] anything else ends the watchdog, and the run's next line then fails on the broken
    pipe."""
    match line.split(" ", 1):
        case [""]:
            return None
        case [armed, test] if test:
            seconds = float(armed)
            return Watched(test, seconds, now + seconds + grace)
        case _:
            raise ValueError(f"the run said {line!r}, which is neither a bound nor a stand-down")


def said(watched: Watched, grace: float) -> str:
    """What the watchdog says as it ends the run: what it saw, and nothing it could only guess. The stacks that follow
    show why the handler never began."""
    return (
        f"\n{watched.test}: its bound fired {watched.seconds:.1f} s after the run last armed it, and its handler had not"
        f" begun {grace:.1f} s later, so the run's main thread has run no Python since. The run's watchdog ends the run"
        " (tests/runwatchdog.py); every thread's stack follows.\n"
    )


def watch(run: int, grace: float) -> None:
    """[LAW:effects-at-boundaries] the watchdog's loop: it waits on the run's next line until the bound it holds is due,
    then ends the run. It ends itself when the run's pipe does."""
    watched: Watched | None = None
    unread = b""
    while True:
        wait = None if watched is None else max(0.0, watched.due - time.monotonic())
        readable, _, _ = select.select([sys.stdin.fileno()], list[int](), list[int](), wait)
        match readable, watched:
            case [], Watched() as due:
                _ = os.write(sys.stderr.fileno(), said(due, grace).encode())
                os.kill(run, signal.SIGABRT)
                return
            case _:
                chunk = os.read(sys.stdin.fileno(), 65536)
                if not chunk:
                    return
                *lines, unread = (unread + chunk).split(b"\n")
                for line in lines:
                    watched = heard(line.decode(), time.monotonic(), grace)


class Process:
    """The watchdog as the run reaches it: its process, told each bound and stand-down through the write end of its
    stdin. [LAW:one-source-of-truth] this module writes the lines that `heard` reads."""

    def __init__(self, process: subprocess.Popen[bytes], told: int) -> None:
        self._process = process
        self._told = told

    @staticmethod
    def started(grace: float) -> "Process":
        """The watchdog of this process's run, started now. The pipe is not inherited by anything else the run starts
        (PEP 446), so it ends exactly when the run does."""
        heard_end, told = os.pipe()
        process = subprocess.Popen([sys.executable, "-I", __file__, str(os.getpid()), str(grace)], stdin=heard_end)
        os.close(heard_end)
        return Process(process, told)

    def arm(self, test: str, seconds: float) -> None:
        self._tell(f"{seconds} {test}\n".encode())

    def disarm(self) -> None:
        self._tell(b"\n")

    def _tell(self, line: bytes) -> None:
        """`line` written whole: a pipe takes a line longer than PIPE_BUF in parts, as a long node id can be."""
        while line:
            line = line[os.write(self._told, line) :]

    def close(self) -> None:
        """The pipe ended, which ends the watchdog, and the watchdog waited on."""
        os.close(self._told)
        _ = self._process.wait()


if __name__ == "__main__":
    watch(int(sys.argv[1]), float(sys.argv[2]))
