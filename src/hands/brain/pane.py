"""The process the brain's tmux pane runs, fritter's one supervisor: it starts fritter on the pane's terminal, passes it the
pane's hangup, and writes how fritter ended.

hands' own Python runs it, isolated (`python -I pane.py <workspace>`), on the brain's workspace (`in_tmux`): what it
starts is read from a file there, `COMMAND`, since a pane's command goes through tmux, which caps one near 16 KB, and the
brain's instruction rides fritter's argv. The standard library alone: nothing of hands' is imported into every pane.

[LAW:one-source-of-truth] each file of the workspace that it, fritter and hands share is named here, and only here, as
are what is written in them, both ways.
"""

import json
import os
import re
import select
import signal
import sys
from contextlib import suppress
from dataclasses import asdict, dataclass
from pathlib import Path
from types import FrameType
from typing import Final, Literal, cast

# The end of fritter's stderr, and the pane's own, so a pane that fails says why there. The pane makes it as it starts.
ERR: Final = "err"
# What the pane takes before it starts anything, as hands takes it before it ends the brain: the one that makes it
# first decides whether fritter is ever started. A directory, as mkdir makes one or fails, whoever else is making it.
CLAIMED: Final = "claimed"
# What the pane starts: a PaneCommand.
COMMAND: Final = "command.json"
# fritter's pid, once started, written whole.
FRITTER: Final = "fritter"
# How fritter ended, written whole once it has: a Status.
STATUS: Final = "status"
# How fritter's Claude Code ended, as fritter writes it (fritter's `--ended`), which the pane leaves to fritter alone: an
# Ended.
ENDED: Final = "ended"
# Written by hands before it ends the brain's session, so the hangup that follows is said to be hands'.
STOPPING: Final = "stopping"

# What tmux gives each pane's environment, naming that pane and its terminal: fritter's are the brain's pane's, never
# what hands was started in.
TMUX_GIVEN: Final = ("TERM", "TMUX", "TMUX_PANE")

# Who hung the pane up while fritter ran: hands, as it said in STOPPING it would, or anything else.
type By = Literal["stopped", "hungup"]

# How a process ended: it exited, with its code, or a signal ended it, with the signal's number.
type How = Literal["exited", "signalled"]

# What a shell's exec ends with for a command that is not there, and for one that is there and cannot be run.
NOT_FOUND = 127
NOT_RUNNABLE = 126

_ENDED = r"(?P<how>exited|signalled) (?P<number>\d{1,3})"


@dataclass(frozen=True)
class Ended:
    """How a process ended, as fritter writes its Claude Code's in ENDED, and the pane writes fritter's in its Status."""

    how: How
    number: int

    @classmethod
    def of(cls, wait_status: int) -> "Ended":
        """How the process a wait status is of ended."""
        if os.WIFSIGNALED(wait_status):
            return cls("signalled", os.WTERMSIG(wait_status))
        return cls("exited", os.WEXITSTATUS(wait_status))

    @classmethod
    def parsed(cls, written: str) -> "Ended | None":
        """[LAW:parse-dont-validate] The ending `written` says, as fritter writes one, or None for one it never writes."""
        if (ended := re.fullmatch(_ENDED + "\n", written)) is None:
            return None
        return cls(cast(How, ended["how"]), int(ended["number"]))


@dataclass(frozen=True)
class Status:
    """How fritter ended, and who hung the pane up while it ran, where anything did."""

    ended: Ended
    by: By | None

    def line(self) -> str:
        said = f"{self.ended.how} {self.ended.number}"
        return f"{said}\n" if self.by is None else f"{said} {self.by}\n"

    @classmethod
    def parsed(cls, written: str) -> "Status | None":
        """[LAW:parse-dont-validate] The status `written` says, or None for one no pane writes."""
        if (status := re.fullmatch(_ENDED + r"(?: (?P<by>stopped|hungup))?\n", written)) is None:
            return None
        return cls(Ended(cast(How, status["how"]), int(status["number"])), cast(By | None, status["by"]))


@dataclass(frozen=True)
class PaneCommand:
    """What the brain's pane runs, as hands writes it into the workspace (`text`): fritter's argv and its whole
    environment."""

    argv: list[str]
    environment: dict[str, str]

    def text(self) -> str:
        """The command as hands writes it into COMMAND, and `read` reads it."""
        return json.dumps(asdict(self))

    @classmethod
    def read(cls, workspace: Path) -> "PaneCommand":
        """[LAW:parse-dont-validate] The command hands wrote into `workspace`: anything else fails here, without saying
        what was written, which holds the brain's credentials."""
        written: object = json.loads((workspace / COMMAND).read_text())
        match written:
            case {"argv": [*argv], "environment": {**environment}}:
                words = [word for word in argv if isinstance(word, str)]
                variables = {
                    name: value
                    for name, value in environment.items()
                    if isinstance(name, str) and isinstance(value, str)
                }
                # A program to start, and nothing but words and variables.
                if words and (len(words), len(variables)) == (len(argv), len(environment)):
                    return cls(words, variables)
            case _:
                pass
        raise ValueError(f"{workspace / COMMAND} holds no command hands writes")


def claim(workspace: Path) -> bool:
    """Take the claim on the brain's workspace: True for whichever of the pane and hands made it first."""
    try:
        os.mkdir(workspace / CLAIMED)
    except FileExistsError:
        return False
    return True


def hung_up_by(workspace: Path) -> By:
    """Who hung the pane up, read as the hangup comes: hands, which says so in STOPPING before it ends the session."""
    return "stopped" if (workspace / STOPPING).exists() else "hungup"


def _whole(path: Path, text: str) -> None:
    """`text` written to `path` whole, by a rename, so what reads it never reads it half written."""
    _ = path.with_name(f"{path.name}.new").write_text(text)
    os.replace(path.with_name(f"{path.name}.new"), path)


def _exited(pid: int) -> None:
    """Return once the child `pid` has exited, leaving it unreaped, so its pid is still its own: its NOTE_EXIT, or the
    ESRCH macOS answers for a child that has exited and is not yet reaped."""
    with suppress(ProcessLookupError):
        # Asked again after each handler runs (PEP 475).
        _ = select.kqueue().control(
            [select.kevent(pid, select.KQ_FILTER_PROC, select.KQ_EV_ADD | select.KQ_EV_ONESHOT, select.KQ_NOTE_EXIT)], 1
        )


def main(workspace: Path) -> None:
    by: By | None = None
    fritter: int | None = None

    def hang_up(_signal: int, _frame: FrameType | None) -> None:
        nonlocal by
        # The first hangup is the one that ended fritter: one sent after it, hands' own stop among them, changes nothing said.
        by = by or hung_up_by(workspace)
        if fritter is not None:
            # [LAW:effects-at-boundaries] exception: a program of its own, which tmux runs, with none of hands' Processes
            # to signal fritter through. fritter is never reaped while this can run, so its pid is its own.
            os.kill(fritter, signal.SIGHUP)

    # [LAW:no-ambient-temporal-coupling] the hangup that ends the pane's session reaches the pane's whole foreground
    # group, fritter too once it runs, and the pane records who sent it. Held from the pane's first step, so one that
    # comes before fritter exists neither ends the pane unsaid nor misses fritter: the pane passes it on once fritter's
    # pid is known. fritter starts with the mask the pane was given, its hangup's default, and the ignores below.
    given = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGHUP})
    _ = signal.signal(signal.SIGHUP, hang_up)
    # Before anything else that can fail: what the pane says, a traceback of its own among it, is said by hands
    # (InTmux.err), and fritter's stderr goes on the end of it.
    said = os.open(workspace / ERR, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    _ = os.dup2(said, 2)
    os.close(said)
    if not claim(workspace):
        # hands ended the brain first: a pane tmux made from a request sent before that never starts it.
        return
    command = PaneCommand.read(workspace)
    # A command a shell runs in the background is given these ignored, and fritter always was: a person's ^C on the
    # pane's terminal before Claude Code takes it raw is never a signal to fritter, nor to its supervisor.
    _ = signal.signal(signal.SIGINT, signal.SIG_IGN)
    _ = signal.signal(signal.SIGQUIT, signal.SIG_IGN)
    try:
        # [LAW:single-enforcer] exception: a program of its own, which tmux runs, with none of hands' Children to start
        # fritter on, as tmux, which runs it, has none.
        fritter = os.posix_spawn(
            command.argv[0],
            command.argv,
            {**command.environment, **{name: os.environ[name] for name in TMUX_GIVEN if name in os.environ}},
            # What Python sets apart at its start goes back to each signal's default, as for any program a shell runs.
            setsigdef=(signal.SIGHUP, signal.SIGPIPE, signal.SIGXFSZ),
            setsigmask=given,
        )
    except OSError as error:
        # Said as a shell's exec says a command it cannot run, and ended as one.
        print(f"{command.argv[0]}: {error.strerror}", file=sys.stderr, flush=True)
        ended = Ended("exited", NOT_FOUND if isinstance(error, FileNotFoundError) else NOT_RUNNABLE)
    else:
        try:
            _whole(workspace / FRITTER, f"{fritter}\n")
        except OSError as error:
            # [LAW:no-silent-failure] said in ERR, which hands reads; fritter runs on, and is waited for all the same.
            print(f"fritter's pid could not be written: {error}", file=sys.stderr, flush=True)
        _ = signal.pthread_sigmask(signal.SIG_SETMASK, given)
        _exited(fritter)
        # Not passed on from here: fritter is reaped next, and its pid then names no process of the pane's.
        _ = signal.signal(signal.SIGHUP, signal.SIG_IGN)
        _, wait_status = os.waitpid(fritter, 0)
        ended = Ended.of(wait_status)
    # The pane outlives a hangup from here, as hands' end of the session may come after fritter's, to say how fritter ended.
    _ = signal.signal(signal.SIGHUP, signal.SIG_IGN)
    _ = signal.pthread_sigmask(signal.SIG_SETMASK, given)
    _whole(workspace / STATUS, Status(ended, by).line())


if __name__ == "__main__":
    main(Path(sys.argv[1]))
