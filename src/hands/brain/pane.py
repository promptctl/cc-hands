"""The process the brain's tmux pane runs, fritter's one supervisor: it starts fritter on the pane's terminal, passes it the
pane's hangup, and writes how fritter ended.

hands' own Python runs it, isolated, on the brain's workspace, its stderr already on the workspace's ERR
(hands.brain.process.pane_launch): what it starts is read from a file there, `COMMAND`, since a pane's command goes
through tmux, which caps one near 16 KB, and the brain's instruction rides fritter's argv. Isolated from the
environment's Python settings, not from hands' own package: a file written whole, the kernel's word on fritter's exit,
and how fritter ended are each done or said hands' one way (hands.sessions.files, hands.kqueue,
hands.sessions.waitstatus).

[LAW:one-source-of-truth] each file of the workspace that it, fritter and hands share is named here, and only here, as
are what is written in them, both ways.
"""

import json
import os
import re
import select
import signal
import sys
from contextlib import closing
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from types import FrameType
from typing import Final, Self

from hands.kqueue import exited_unreaped, signal_watched
from hands.sessions.files import replace_whole
from hands.sessions.waitstatus import Exited, Signalled, ended

# The mode of each file of the workspace that hands and the pane write: its user's alone.
PRIVATE: Final = 0o600
# The pane's stderr, and so fritter's: hands makes it, and the pane's launch puts its stderr on it before its Python
# starts, so a pane that fails anywhere says why there.
ERR: Final = "err"
# What the pane starts: a PaneCommand.
COMMAND: Final = "command.json"
# fritter's pid, once started, written whole: a `pid_line`.
FRITTER: Final = "fritter"
# Written by hands before it ends the brain's session, so the hangup that follows is said to be hands'.
STOPPING: Final = "stopping"


class Told(StrEnum):
    """The files of the workspace that tell how the brain ended, as hands reads them once it has."""

    # What the pane takes before it starts anything, as hands takes it before it ends the brain, and its lifeline at
    # hands' end: the one that makes it first decides whether fritter is ever started. A symbolic link holding its
    # Taker, as symlink makes one with what it holds, or fails, whoever else is making it.
    CLAIMED = "claimed"
    # How fritter ended, or that it could not be started, written whole once it has: a `status_line`.
    STATUS = "status"
    # How fritter's Claude Code ended, as fritter writes it (fritter's `--ended`), which the pane leaves to fritter
    # alone: what `ended_read` reads.
    ENDED = "ended"


# What tmux gives each pane's environment, naming that pane and its terminal: fritter's are the brain's pane's, never
# what hands was started in.
TMUX_GIVEN: Final = ("TERM", "TMUX", "TMUX_PANE")


class Taker(StrEnum):
    """Who took the workspace's claim, as the claim holds it: the pane, which goes on to start fritter, hands as it ends the
    brain, or the lifeline at hands' end."""

    PANE = "pane"
    HANDS = "hands"
    LIFELINE = "lifeline"


class By(StrEnum):
    """Who hung the pane up while fritter ran: hands, as it said in STOPPING it would, or anything else."""

    STOPPED = "stopped"
    HUNGUP = "hungup"


# [LAW:one-source-of-truth] how a process ended, as fritter writes its Claude Code's into ENDED and the pane fritter's
# into its status, both ways (`_said`, `_read`): `exited` and its code, 0 to 255, or `signalled` and its signal's number.
_ENDED = r"(?:exited (?P<code>25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)|signalled (?P<signal>[1-9]\d?))"


def _said(ending: Exited | Signalled) -> str:
    match ending:
        case Exited(code=code):
            return f"exited {code}"
        case Signalled(signal=signalled):
            return f"signalled {signalled.value}"


def _read(said: re.Match[str]) -> Exited | Signalled | None:
    """[LAW:parse-dont-validate] How a process ended, as `_ENDED` matched it: None for a signal the platform has none of."""
    if said["code"] is not None:
        return Exited(int(said["code"]))
    try:
        return Signalled(signal.Signals(int(said["signal"])))
    except ValueError:
        return None


def ended_read(written: str) -> Exited | Signalled | None:
    """[LAW:parse-dont-validate] How fritter's Claude Code ended, as fritter writes it into ENDED, or None for anything
    fritter never writes."""
    said = re.fullmatch(_ENDED + "\n", written)
    return None if said is None else _read(said)


@dataclass(frozen=True)
class Unstarted:
    """fritter could not be started, as the pane says why in ERR."""


@dataclass(frozen=True)
class Ran:
    """How fritter ended, and who hung the pane up while it ran, where anything did."""

    ended: Exited | Signalled
    by: By | None


# [LAW:types-are-the-program] What the pane writes into its status: that fritter could not be started, or how it ran
# to its end.
type Status = Unstarted | Ran

_UNSTARTED: Final = "unstarted\n"


def status_line(status: Status) -> str:
    """The status as the pane writes it into STATUS, and `status_read` reads it."""
    match status:
        case Unstarted():
            return _UNSTARTED
        case Ran(ended=ending, by=None):
            return f"{_said(ending)}\n"
        case Ran(ended=ending, by=by):
            return f"{_said(ending)} {by}\n"


def status_read(written: str) -> Status | None:
    """[LAW:parse-dont-validate] The status `written` says, or None for one no pane writes."""
    if written == _UNSTARTED:
        return Unstarted()
    if (said := re.fullmatch(_ENDED + rf"(?: (?P<by>{'|'.join(By)}))?\n", written)) is None:
        return None
    if (ending := _read(said)) is None:
        return None
    return Ran(ending, None if said["by"] is None else By(said["by"]))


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
    def read(cls, workspace: Path) -> Self:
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


def pid_line(pid: int) -> str:
    """fritter's pid as the pane writes it into FRITTER, and `pid_read` reads it."""
    return f"{pid}\n"


def pid_read(written: str) -> int | None:
    """[LAW:parse-dont-validate] The pid `written` says, as the pane writes one into FRITTER, or None for anything else."""
    if (said := re.fullmatch(r"(\d{1,10})\n", written)) is None:
        return None
    return int(said[1])


def claim(workspace: Path, taker: Taker) -> bool:
    """Take the claim on the brain's workspace as `taker`: True for whichever made it first, whose it then says it is."""
    try:
        # [LAW:one-source-of-truth] made holding whose it is, in one step: no taker keeps a word of its own that it took it.
        os.symlink(taker, workspace / Told.CLAIMED)
    except FileExistsError:
        return False
    return True


def hung_up_by(workspace: Path) -> By:
    """Who hung the pane up, read as the hangup comes: hands, which says so in STOPPING before it ends the session."""
    return By.STOPPED if (workspace / STOPPING).exists() else By.HUNGUP


def main(workspace: Path) -> None:
    by: By | None = None
    # [LAW:no-ambient-temporal-coupling] the hangup that ends the pane's session reaches the pane's whole foreground
    # group, fritter too once it runs, and the pane records who sent it. Held from the pane's first step, so one that
    # comes before fritter exists neither ends the pane unsaid nor misses fritter: the pane passes it on once fritter's
    # pid is known. fritter starts with the mask the pane was given, its hangup's default, and the ignores below.
    given = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGHUP})
    if not claim(workspace, Taker.PANE):
        # hands, or its lifeline at hands' end, ended the brain first: a pane tmux made from a request sent before that
        # never starts it.
        return
    command = PaneCommand.read(workspace)
    # A command a shell runs in the background is given these ignored, and fritter always was: a person's ^C on the
    # pane's terminal before Claude Code takes it raw is never a signal to fritter, nor to its supervisor.
    _ = signal.signal(signal.SIGINT, signal.SIG_IGN)
    _ = signal.signal(signal.SIGQUIT, signal.SIG_IGN)
    try:
        # [LAW:single-enforcer] exception: not by hands' Children, which make each child the leader of a session of its
        # own, off the terminal it was started from: fritter runs on the pane's terminal, in the pane's foreground group,
        # which tmux hangs up as it closes the pane.
        fritter = os.posix_spawn(
            command.argv[0],
            command.argv,
            # tmux gives each of them to every pane.
            {**command.environment, **{name: os.environ[name] for name in TMUX_GIVEN}},
            # What Python sets apart at its start goes back to each signal's default, as for any program a shell runs.
            setsigdef=(signal.SIGHUP, signal.SIGPIPE, signal.SIGXFSZ),
            setsigmask=given,
        )
    except (OSError, ValueError) as error:
        # [LAW:single-enforcer] the spawn alone refuses what fritter cannot be started with: a program not there, or not
        # to be run, and an argument or variable no program can be handed. Said without what it was handed, which holds
        # the brain's credentials.
        print(f"fritter could not be started: {error}", file=sys.stderr, flush=True)
        status: Status = Unstarted()
    else:

        def hang_up(_signal: int, _frame: FrameType | None) -> None:
            nonlocal by
            # The first hangup is the one that ended fritter: one sent after it, hands' own stop among them, changes
            # nothing said.
            by = by or hung_up_by(workspace)
            # [LAW:effects-at-boundaries] exception: a program of its own, which tmux runs, with none of hands' Processes
            # to signal fritter through. fritter is never reaped while this can run, so its pid is its own.
            os.kill(fritter, signal.SIGHUP)

        # Handled once fritter is there to pass it on to, while the hangup is still held.
        _ = signal.signal(signal.SIGHUP, hang_up)
        try:
            replace_whole(workspace / FRITTER, pid_line(fritter), PRIVATE)
        except OSError as error:
            # [LAW:no-silent-failure] said in ERR, which hands reads; fritter runs on, and is waited for all the same.
            print(f"fritter's pid could not be written: {error}", file=sys.stderr, flush=True)
        if sys.platform == "linux":
            # Reap only after the HUP handler is disabled. Blocking both signals around the
            # exit check prevents a hangup just before a blocking wait from being missed.
            watched = {signal.SIGHUP, signal.SIGCHLD}
            _ = signal.pthread_sigmask(signal.SIG_BLOCK, watched)
            while os.waitid(os.P_PID, fritter, os.WEXITED | os.WNOWAIT | os.WNOHANG) is None:
                if signal.sigwait(watched) == signal.SIGHUP:
                    hang_up(signal.SIGHUP, None)
        else:
            with closing(select.kqueue()) as watch:
                # [LAW:no-ambient-temporal-coupling] the hangup wakes the wait on fritter, armed on it before it is let
                # through: one that comes once Python last ran its handlers, and before the wait blocks, is never left to
                # wait out fritter's end. kqueue(2): a signal's event is recorded alongside its handler.
                signal_watched(watch, signal.SIGHUP)
                _ = signal.pthread_sigmask(signal.SIG_SETMASK, given)
                exited_unreaped(watch, fritter)
        # Not passed on from here: fritter is reaped next, and its pid then names no process of the pane's.
        _ = signal.signal(signal.SIGHUP, signal.SIG_IGN)
        _, wait_status = os.waitpid(fritter, 0)
        status = Ran(ended(os.waitstatus_to_exitcode(wait_status)), by)
    # The pane outlives a hangup from here, as hands' end of the session may come after fritter's, to say how fritter ended.
    _ = signal.signal(signal.SIGHUP, signal.SIG_IGN)
    _ = signal.pthread_sigmask(signal.SIG_SETMASK, given)
    replace_whole(workspace / Told.STATUS, status_line(status), PRIVATE)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
