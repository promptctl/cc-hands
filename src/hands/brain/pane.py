"""The process the brain's tmux pane runs, fritter's one supervisor: it starts fritter on the pane's terminal, passes it the
pane's hangup, and writes how fritter ended.

hands' own Python runs it, isolated (`python -I pane.py <workspace>`), on the brain's workspace (`in_tmux`): what it
starts is read from a file there, `COMMAND`, since a pane's command goes through tmux, which caps one near 16 KB, and the
brain's instruction rides fritter's argv. The standard library alone: nothing of hands' is imported into every pane.

[LAW:one-source-of-truth] each file of the workspace that it, fritter and hands share is named here, and only here, as
is the status it writes, both ways.
"""

import json
import os
import re
import signal
import sys
from contextlib import suppress
from dataclasses import asdict, dataclass
from pathlib import Path
from types import FrameType
from typing import Literal, cast

# The end of fritter's stderr, and the pane's own, so a pane that fails says why there.
ERR = "err"
# What the pane takes before it starts anything, as hands takes it before it ends the brain: the one that makes it
# first decides whether fritter is ever started. A directory, as mkdir makes one or fails, whoever else is making it.
CLAIMED = "claimed"
# What the pane starts: a PaneCommand.
COMMAND = "command.json"
# fritter's pid, once started.
FRITTER = "fritter"
# How fritter ended, written whole once it has: a Status.
STATUS = "status"
# How fritter's Claude Code ended, as fritter writes it (fritter's `--ended`), which the pane leaves to fritter alone.
ENDED = "ended"
# Written by hands before it ends the brain's session, so the hangup that follows is said to be hands'.
STOPPING = "stopping"

# Who hung the pane up while fritter ran: hands, as it said in STOPPING it would, or anything else.
type By = Literal["stopped", "hungup"]

# What a shell's exec ends with for a command that is not there, and for one that is there and cannot be run.
NOT_FOUND = 127
NOT_RUNNABLE = 126

_STATUS = re.compile(r"(?P<code>\d{1,3})(?: (?P<by>stopped|hungup))?\n")


@dataclass(frozen=True)
class Status:
    """How fritter ended: its status, as a shell says one, and who hung the pane up while it ran, where anything did."""

    code: int
    by: By | None

    def line(self) -> str:
        return f"{self.code}\n" if self.by is None else f"{self.code} {self.by}\n"

    @classmethod
    def parsed(cls, written: str) -> "Status | None":
        """[LAW:parse-dont-validate] The status `written` says, or None for one no pane writes."""
        if (status := _STATUS.fullmatch(written)) is None:
            return None
        return cls(int(status["code"]), cast(By | None, status["by"]))


@dataclass(frozen=True)
class PaneCommand:
    """What the brain's pane runs, as hands writes it into the workspace: fritter's argv and its whole environment."""

    argv: list[str]
    environment: dict[str, str]

    def write(self, workspace: Path) -> None:
        # Readable by hands alone, never on a command line, which anyone on the machine can read with ps: the
        # environment holds the brain's credentials.
        (workspace / COMMAND).touch(mode=0o600)
        _ = (workspace / COMMAND).write_text(json.dumps(asdict(self)))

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
                if (len(words), len(variables)) == (len(argv), len(environment)):
                    return cls(words, variables)
            case _:
                pass
        raise ValueError(f"{workspace / COMMAND} holds no command hands writes")


def exit_code(wait_status: int) -> int:
    """fritter's status from its wait status, as a shell says one: its exit code, or 128 and the signal that ended it."""
    code = os.waitstatus_to_exitcode(wait_status)
    return 128 - code if code < 0 else code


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


def main(workspace: Path) -> None:
    # Before anything that can fail: what the pane says, a traceback of its own among it, is said by hands (InTmux.err),
    # and fritter's stderr goes on the end of it.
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
    by: By | None = None
    fritter: int | None = None

    def hang_up(_signal: int, _frame: FrameType | None) -> None:
        nonlocal by
        # The first hangup is the one that ended fritter: one sent after it, hands' own stop among them, changes nothing said.
        by = by or hung_up_by(workspace)
        if fritter is not None:
            # fritter that has ended is not signalled: its status is the wait's all the same.
            with suppress(ProcessLookupError):
                # [LAW:effects-at-boundaries] exception: a program of its own, which tmux runs, with none of hands'
                # Processes to signal fritter through.
                os.kill(fritter, signal.SIGHUP)

    # [LAW:no-ambient-temporal-coupling] a hangup reaches only the pane's process, its session's leader, on macOS, and is
    # passed on to fritter: blocked until fritter's pid is known, so none is lost between its start and the handler
    # knowing it. fritter starts with the mask the pane was given, its hangup's default, and the two ignores above.
    given = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGHUP})
    _ = signal.signal(signal.SIGHUP, hang_up)
    try:
        # [LAW:single-enforcer] exception: a program of its own, which tmux runs, with none of hands' Children to start
        # fritter on, as tmux, which runs it, has none.
        fritter = os.posix_spawn(
            command.argv[0],
            command.argv,
            # Its own TERM, TMUX and TMUX_PANE name the brain's pane, never the one hands was started in.
            {
                **command.environment,
                **{name: os.environ[name] for name in ("TERM", "TMUX", "TMUX_PANE") if name in os.environ},
            },
            # What Python sets apart at its start goes back to each signal's default, as for any program a shell runs.
            setsigdef=(signal.SIGHUP, signal.SIGPIPE, signal.SIGXFSZ),
            setsigmask=given,
        )
    except OSError as error:
        # Said as a shell's exec says a command it cannot run, and ended as one.
        print(f"{command.argv[0]}: {error.strerror}", file=sys.stderr, flush=True)
        code = NOT_FOUND if isinstance(error, FileNotFoundError) else NOT_RUNNABLE
    else:
        _ = (workspace / FRITTER).write_text(f"{fritter}\n")
        _ = signal.pthread_sigmask(signal.SIG_SETMASK, given)
        # Asked again after each handler runs (PEP 475): fritter's status, once.
        _, wait_status = os.waitpid(fritter, 0)
        code = exit_code(wait_status)
    # The pane outlives a hangup from here, as hands' end of the session may come after fritter's, to say how fritter ended.
    _ = signal.signal(signal.SIGHUP, signal.SIG_IGN)
    _ = signal.pthread_sigmask(signal.SIG_SETMASK, given)
    # Written whole, by a rename, so hands never reads a status half written.
    _ = (workspace / f"{STATUS}.new").write_text(Status(code, by).line())
    os.replace(workspace / f"{STATUS}.new", workspace / STATUS)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
