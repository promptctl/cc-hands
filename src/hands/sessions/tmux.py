"""The user's tmux servers as tmux answers for them: the one real adapter of `hands.sessions.terminals.Terminals`, which
runs tmux against a server's socket, or, to make, open into or end a session, as from a terminal, in the server tmux
picks.

What hands asks a terminal is decided in `hands.sessions.panes` and `hands.sessions.startsession`; the tmux commands that
ask it are here alone.
"""

import os
import re
import shutil
import signal
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import chain
from pathlib import Path

from hands.core.effects import Command, Input, Key, Text
from hands.core.session import Keystroke
from hands.core.tmux import Listed, Pane, Server, Unanswered
from hands.sessions import child, waitstatus
from hands.sessions.child import Children
from hands.sessions.payload import Rejected
from hands.sessions.processes import parse_pid
from hands.sessions.terminals import (
    Dead,
    Opened,
    PaneState,
    SessionEnd,
    Terminals,
    Unconfirmed,
    Unended,
    Unkept,
    UnknownSignal,
    Unopened,
    Untyped,
    device,
)
from hands.sessions.waitstatus import Exited, Signalled

# What tmux says, on stderr, for a socket no server listens on any more, as a server that exited leaves behind, and
# for one that is gone; never "error connecting to" for any other reason, as a path too long for a socket. And what its
# client says of a server that exits as it is asked, as one does once its last session has ended (tmux 3.8): "server
# exited" where the server says it is going, "server exited unexpectedly" where it goes without a word. A session does
# not outlive its server, so each says the server holds none.
_NO_SERVER = re.compile(rb"no server running on |error connecting to .* \(No such file or directory\)$|server exited")
# What tmux says for a pane it holds none of, as one closed with its window (tmux 3.8).
_NO_PANE = re.compile(rb"can't find pane: ")
# What tmux says for a session it holds none of by the name it was given (tmux 3.6).
_NO_SESSION = re.compile(rb"can't find session: ")
# How long a server has to answer: one that does not is wedged.
ANSWER_SECONDS = 2.0
# How long tmux has to open a window, which may start its server first: one that does not is wedged.
OPEN_SECONDS = 5.0
# What tmux says when the session a new one would be named for is there already (tmux 3.6): the contract's run against
# tmux (tests/test_terminals_contract_tmux.py) opens two windows in one session, so a tmux that rewords it fails there.
DUPLICATE = b"duplicate session"
# tmux's -P answer to making a pane, in the format PRINTED asks for: the socket of the server it made it in, which tmux
# names by its real path, and the pane's id and its process's pid.
PRINTED = "#{socket_path} #{pane_id} #{pane_pid}"
_PRINTED_PANE = re.compile(rb"(?P<socket>/.+) (?P<pane_id>%\d+) (?P<pane_pid>\d+)\n?")


@dataclass(frozen=True)
class TmuxExit:
    """How a tmux command exited, and what it wrote."""

    code: int
    out: bytes
    err: bytes


@dataclass(frozen=True)
class TmuxUnstarted:
    """tmux could not be run, so it did nothing, and why, as the OS said."""

    reason: str


# A tmux command list: each command's arguments, every one passed on whole.
type Commands = Sequence[Sequence[str]]


def _argv(commands: Commands) -> tuple[str, ...]:
    """[LAW:single-enforcer] `commands` as tmux's arguments: tmux's `;` between each two, and every argument passed on
    whole. tmux ends a command at any argument that ends in `;` unless a backslash is before that `;`, which it takes
    off (tmux 3.8a), so a session, folder or variable named by a caller is never cut there."""
    # Each command led by its `;`, then the first one's taken off.
    return tuple(chain.from_iterable((";", *map(_literal, command)) for command in commands))[1:]


def _literal(argument: str) -> str:
    return f"{argument[:-1]}\\;" if argument.endswith(";") else argument


def _making(command: str, *arguments: str) -> tuple[str, ...]:
    """[LAW:one-source-of-truth] `command` given `arguments`, which makes a pane, made detached, the pane it makes printed
    in PRINTED's format, which `_opened` reads."""
    return (command, "-d", "-P", "-F", PRINTED, *arguments)


def says_no_server(err: bytes) -> bool:
    """[LAW:one-source-of-truth] Whether tmux says, on its stderr, that no server listens where it was asked."""
    return _NO_SERVER.match(err) is not None


def says_no_session(err: bytes) -> bool:
    """[LAW:one-source-of-truth] Whether tmux says, on its stderr, that it holds no session by the name it was given: none by
    that name, or no server for one to be on."""
    return _NO_SESSION.match(err) is not None or says_no_server(err)


def _ending(session: str) -> tuple[str, ...]:
    """[LAW:one-source-of-truth] the tmux command that ends the session named `session`, and no other whose name it
    begins: what `end` runs, and what `ending` hands a process that runs it at hands' end."""
    return ("kill-session", "-t", f"={session}")


def found_in(children: Children, environment: Mapping[str, str]) -> Terminals:
    """The user's tmux servers, asked through the tmux a `tmux` run in `environment` runs, the first on its PATH, as it is
    found now: [LAW:parse-dont-validate] once per adapter, which holds the answer as what it is, and is built by what the
    composition root binds this to."""
    path = environment.get("PATH", "")
    match shutil.which("tmux", path=path):
        case str(tmux):
            return TmuxTerminals(children, Path(tmux))
        case None:
            return NoTmux(f"no tmux is on the PATH {path}")


class TmuxTerminals:
    """The user's tmux servers, asked through the tmux at `tmux`: each ask given `answer` seconds, an open `opening`."""

    def __init__(
        self, children: Children, tmux: Path, answer: float = ANSWER_SECONDS, opening: float = OPEN_SECONDS
    ) -> None:
        self._children = children
        self._tmux = tmux
        self._answer = answer
        self._opening_limit = opening

    def sockets(self, directory: Path) -> list[Path]:
        return _sockets(directory)

    async def panes(self, socket: Path) -> Server:
        # A dead pane, kept by remain-on-exit, runs nothing and keeps the name of a terminal that is gone or reused.
        # The session's name last: it is the one field that may hold a tab.
        match await self._lines(
            socket,
            (
                "list-panes",
                "-a",
                "-f",
                "#{?pane_dead,0,1}",
                "-F",
                "#{pane_tty}\t#{pane_id}\t#{window_index}\t#{session_name}",
            ),
        ):
            case Unanswered() as unanswered:
                return unanswered
            case lines:
                return listed(socket, lines)

    async def clients(self, socket: Path) -> Mapping[int, int] | Unanswered:
        match await self._lines(socket, ("list-clients", "-F", "#{client_tty}\t#{pane_tty}")):
            case Unanswered() as unanswered:
                return unanswered
            case lines:
                # A client with no terminal, as one in control mode over a pipe, is on no screen.
                pairs = [(client, pane) for client, pane in (line.split("\t") for line in lines) if client]
                match _devices(socket, [tty for pair in pairs for tty in pair]):
                    case Unanswered() as unanswered:
                        return unanswered
                    case devices:
                        # Nor is one gone since it was listed, or showing a pane whose terminal is.
                        return {
                            terminal: shown
                            for client, pane in pairs
                            if (terminal := devices[client]) is not None and (shown := devices[pane]) is not None
                        }

    async def shown(self, socket: Path, pane: str) -> str | Unanswered:
        return await _capture(self._children, self._tmux, socket, pane, ("-p",), self._answer)

    async def styled(self, socket: Path, pane: str) -> str | Unanswered:
        return await _capture(self._children, self._tmux, socket, pane, ("-p", "-e"), self._answer)

    async def state(self, socket: Path, pane: str) -> PaneState | Unanswered:
        # list-panes, since display-message answers for a pane that is gone as though it were there (tmux 3.6).
        match await ran_at(
            self._children,
            self._tmux,
            socket,
            [("list-panes", "-t", pane, "-f", f"#{{==:#{{pane_id}},{pane}}}", "-F", _STATE)],
            self._answer,
        ):
            case TmuxExit(code=0, out=out) if (state := _stated(out)) is not None:
                return state
            case TmuxExit(err=err) if _NO_PANE.match(err) or _NO_SERVER.match(err):
                # Its window closed with it, and with the last window, its server.
                return "closed"
            case TmuxExit(code=code, out=out) as answered:
                said = _said(answered)
                return Unanswered(
                    f"tmux at {socket} did not say whether pane {pane} runs: it exited {code}, printing {out!r}{f': {said}' if said else ''}"
                )
            case TmuxUnstarted(reason=reason):
                return Unanswered(reason)
            case Unanswered() as unanswered:
                return unanswered

    async def open(
        self,
        session: str,
        folder: Path,
        command: Sequence[str],
        window: Mapping[str, str],
        environment: Mapping[str, str],
    ) -> Opened | Unopened | Unanswered:
        # [LAW:single-enforcer] no -S: tmux picks the server, as it does for a `tmux` typed at a terminal, and makes its
        # directory, refusing one another user could reach. [LAW:no-ambient-temporal-coupling] made or not is what tmux
        # answers the making with, never a look beforehand that a second open could make stale.
        opening = _window(folder, command, window)
        match made := await self._opened_by(environment, _making("new-session", "-s", session, *opening)):
            case TmuxExit(code=0, out=out):
                return _opened(True, out)
            case TmuxExit(err=err) if err.startswith(DUPLICATE):
                match opened := await self._opened_by(
                    environment, _making("new-window", "-t", f"={session}:", *opening)
                ):
                    case TmuxExit(code=0, out=out):
                        return _opened(False, out)
                    case _:
                        return _unopened(f"tmux could not open a window in session {session}", opened)
            case _:
                return _unopened(f"tmux could not make session {session}", made)

    async def make(
        self,
        session: str,
        folder: Path,
        command: Sequence[str],
        environment: Mapping[str, str],
        columns: int,
        rows: int,
    ) -> Opened | Unkept | Unopened | Unanswered:
        # [LAW:no-ambient-temporal-coupling] how it lives is said in the command list that makes it, so it holds from the
        # moment it is made; a session there already by its name stops the list, so nothing opens in it. Named plainly
        # in the options: tmux finds no session by =name in the command list that makes it.
        match made := await self._opened_by(
            environment,
            _making("new-session", "-s", session, "-x", str(columns), "-y", str(rows), *_window(folder, command, {})),
            ("set-option", "-t", session, "destroy-unattached", "off"),
            ("set-option", "-w", "-t", f"{session}:", "remain-on-exit", "off"),
            # Read, not said, as it is the server's, for all of the user's sessions.
            ("show-options", "-sv", "exit-unattached"),
        ):
            # tmux stops a command list at its first failure, having run what came before it: anything printed is the
            # window it made.
            case TmuxExit(code=code, out=out) as answered if code == 0 or out:
                return _made(answered)
            case _:
                return _unopened(f"tmux could not make session {session}", made)

    async def end(self, session: str, environment: Mapping[str, str]) -> SessionEnd | Unended:
        # No -S, as `open` and `make`: the server tmux picks in `environment`.
        match await _ran(
            self._children,
            self._tmux,
            (),
            [_ending(session)],
            "tmux did not answer kill-session",
            self._answer,
            environment,
        ):
            case TmuxExit(code=0):
                return "ended"
            case TmuxExit(err=err) if says_no_session(err):
                return "none"
            case TmuxExit() as refused:
                return Unended(_said(refused))
            case TmuxUnstarted(reason=reason) | Unanswered(reason=reason):
                return Unended(reason)

    def ending(self, session: str) -> tuple[str, ...] | Unended:
        return (str(self._tmux), *_argv([_ending(session)]))

    async def type(self, pane: Pane, input: Input) -> None:
        """Type `input` into `pane` as someone at its keyboard would.

        [LAW:no-ambient-temporal-coupling] one tmux command list, so no other keys come between what is typed and the
        Return that sends it. tmux stops a list at its first failure and keeps what ran before it, so all that can fail
        with nothing typed runs ahead of the first key, and TYPING is printed between: a list that fails before it typed
        nothing, and one that fails after it may have left keys in the input for a retry to double. A pane whose program
        has exited, kept by remain-on-exit, takes no key at all, and says so by EXITED. And an Escape is answered only
        once it has been read alone, so whatever is typed next cannot be read with it as one chord.
        """
        # A buffer of its own per paste, so two sends cannot paste each other's text; loaded from tmux's stdin, since a
        # command tmux is handed is far shorter than a prompt can be.
        buffer = f"hands-{self._children.clock.uuid()}"
        match await ran_at(
            self._children, self._tmux, pane.socket, _typing(pane.id, input, buffer), self._answer, given=_pasted(input)
        ):
            case TmuxExit(out=out) if EXITED.encode() in out.splitlines():
                raise Untyped(f"tmux at {pane.socket} did not type into pane {pane.id}: its program has exited")
            case TmuxExit(code=0):
                await self._children.clock.sleep(_settle_seconds(input))
            case TmuxExit(out=out) as stopped if TYPING.encode() in out.splitlines():
                raise Unconfirmed(
                    f"tmux at {pane.socket} began typing into pane {pane.id} and stopped partway: {_said(stopped)}"
                )
            case TmuxExit() as refused:
                raise Untyped(f"tmux at {pane.socket} did not type into pane {pane.id}: {_said(refused)}")
            case TmuxUnstarted(reason=reason):
                raise Untyped(f"tmux at {pane.socket} did not type into pane {pane.id}: {reason}")
            case Unanswered(reason=reason):
                # [LAW:no-silent-failure] tmux may have typed it all before the wait for it ended: told as typed or not, a
                # retry would type it twice, or never.
                raise Unconfirmed(
                    f"tmux at {pane.socket} was asked to type into pane {pane.id} and never said whether it did: {reason}"
                )

    async def _lines(self, socket: Path, arguments: Sequence[str]) -> list[str] | Unanswered:
        """The lines the server at `socket` answered `arguments` with; none from a socket no server listens on."""
        match await ran_at(self._children, self._tmux, socket, [arguments], self._answer):
            case TmuxExit(code=0, out=out):
                # By newline alone: a session's name, which is a folder's, may hold any other line separator.
                return [line for line in out.decode(errors="replace").split("\n") if line]
            case TmuxExit(err=err) if _NO_SERVER.match(err):
                return []
            case TmuxExit() as refused:
                return Unanswered(f"tmux at {socket} did not answer {arguments[0]}: {_said(refused)}")
            case TmuxUnstarted(reason=reason):
                return Unanswered(reason)
            case Unanswered() as unanswered:
                return unanswered

    async def _opened_by(
        self, environment: Mapping[str, str], *commands: Sequence[str]
    ) -> TmuxExit | TmuxUnstarted | Unanswered:
        # A server this starts takes `environment` as every window's, so it holds what the caller gave it and nothing else.
        return await _ran(
            self._children,
            self._tmux,
            (),
            commands,
            f"tmux did not answer {commands[0][0]}",
            self._opening_limit,
            environment,
        )


class NoTmux:
    """The user's tmux servers where no tmux is found to ask them: each ask answers `reason`."""

    def __init__(self, reason: str) -> None:
        self._reason = reason

    def sockets(self, directory: Path) -> list[Path]:
        return _sockets(directory)

    async def panes(self, socket: Path) -> Server:
        return Unanswered(self._reason)

    async def clients(self, socket: Path) -> Mapping[int, int] | Unanswered:
        return Unanswered(self._reason)

    async def shown(self, socket: Path, pane: str) -> str | Unanswered:
        return Unanswered(self._reason)

    async def styled(self, socket: Path, pane: str) -> str | Unanswered:
        return Unanswered(self._reason)

    async def state(self, socket: Path, pane: str) -> PaneState | Unanswered:
        return Unanswered(self._reason)

    async def open(
        self,
        session: str,
        folder: Path,
        command: Sequence[str],
        window: Mapping[str, str],
        environment: Mapping[str, str],
    ) -> Opened | Unopened | Unanswered:
        return Unopened(self._reason)

    async def make(
        self,
        session: str,
        folder: Path,
        command: Sequence[str],
        environment: Mapping[str, str],
        columns: int,
        rows: int,
    ) -> Opened | Unkept | Unopened | Unanswered:
        return Unopened(self._reason)

    async def end(self, session: str, environment: Mapping[str, str]) -> SessionEnd | Unended:
        return Unended(self._reason)

    def ending(self, session: str) -> tuple[str, ...] | Unended:
        return Unended(self._reason)

    async def type(self, pane: Pane, input: Input) -> None:
        raise Untyped(self._reason)


def listed(socket: Path, lines: Sequence[str]) -> Server:
    """The panes a server's list-panes answer names, by the device number of each one's terminal."""
    panes = [
        (tty, Pane(socket, id, session, int(window)))
        for tty, id, window, session in (line.split("\t", 3) for line in lines)
    ]
    match _devices(socket, [tty for tty, _ in panes]):
        case Unanswered() as unanswered:
            return unanswered
        case devices:
            return Listed({terminal: pane for tty, pane in panes if (terminal := devices[tty]) is not None})


def _sockets(directory: Path) -> list[Path]:
    # By the directory's real path (/tmp is /private/tmp), as tmux names its servers.
    return [path for path in directory.resolve().glob("*") if path.is_socket()]


def _devices(socket: Path, ttys: Sequence[str]) -> dict[str, int | None] | Unanswered:
    """The device of each terminal the server at `socket` named in `ttys`, none for one closed since; or why one could not
    be read."""
    try:
        return {tty: device(tty) for tty in ttys}
    except OSError as error:
        return Unanswered(f"a terminal tmux at {socket} named could not be read: {error}")


def _opened(made: bool, out: bytes) -> Opened | Unanswered:
    """[LAW:parse-dont-validate] The window tmux opened, as it printed it in PRINTED's format, or that what it printed
    names none: a window may be running."""
    unnamed = Unanswered(f"tmux opened a window and named it {out!r}, which is no socket, pane and pid")
    if (said := _PRINTED_PANE.fullmatch(out)) is None:
        return unnamed
    try:
        # The socket's path as the file system has it, whatever its bytes.
        return Opened(
            made, Path(os.fsdecode(said["socket"])), said["pane_id"].decode(), parse_pid(int(said["pane_pid"]))
        )
    except Rejected:
        return unnamed


def _made(answered: TmuxExit) -> Opened | Unkept | Unanswered:
    """[LAW:parse-dont-validate] The session `make` made, as tmux answered its command list: the window it printed, then
    whether its server exits once no client is attached to it, or why tmux stopped the list before it said."""
    first, _, unattached = answered.out.partition(b"\n")
    match _opened(True, first), answered.code, unattached:
        case Unanswered() as unanswered, _, _:
            return unanswered
        case Opened() as made, 0, b"off\n":
            return made
        case Opened() as made, 0, b"on\n":
            return Unkept(made, "its server exits once no client is attached to it (exit-unattached on)")
        case Opened() as made, 0, _:
            return Unkept(
                made,
                f"tmux did not say whether its server exits once no client is attached to it: it printed {unattached!r}",
            )
        case Opened() as made, _, _:
            return Unkept(made, f"tmux made it and refused how it is kept: {_said(answered)}")


def _unopened(refusing: str, ran: TmuxExit | TmuxUnstarted | Unanswered) -> Unopened | Unanswered:
    """[LAW:single-enforcer] what tmux made of a window it opened nothing of: Unopened `refusing`, saying why, where tmux
    refused or never ran; Unanswered where it gave no answer, so it may have opened one."""
    match ran:
        case TmuxExit() as refused:
            return Unopened(f"{refusing}: {_said(refused)}")
        case TmuxUnstarted(reason=reason):
            return Unopened(reason)
        case Unanswered() as unanswered:
            return unanswered


def _window(folder: Path, command: Sequence[str], window: Mapping[str, str]) -> tuple[str, ...]:
    """The arguments that have a window opened in `folder` run `command`, given the variables `window`."""
    return (
        "-c",
        str(folder),
        *(part for name, value in window.items() for part in ("-e", f"{name}={value}")),
        "--",
        *command,
    )


# What list-panes prints of a pane's state: whether it is dead, and a dead one's exit status, or the signal that ended it.
_STATE = "#{pane_dead}\t#{pane_dead_status}\t#{pane_dead_signal}"


def _stated(out: bytes) -> PaneState | None:
    """[LAW:parse-dont-validate] The pane's state as list-panes prints it by _STATE, or None where what it printed is
    none."""
    match out.decode(errors="replace").removesuffix("\n").split("\t"):
        case ["0", _, _]:
            return "running"
        case ["1", status, ""] if status.isdigit():
            return Dead(Exited(int(status)))
        case ["1", "", ""]:
            return Dead(None)
        case ["1", "", said]:
            return Dead(UnknownSignal(said) if (died := _signal(said)) is None else Signalled(died))
        case _:
            return None


def _signal(said: str) -> signal.Signals | None:
    """The signal tmux names: by name, as tmux 3.8 spells it (`term`), or by number, as it prints one it has no name
    for; None for one Python has no name for."""
    try:
        return signal.Signals(int(said)) if said.isdigit() else signal.Signals["SIG" + said.upper()]
    except (KeyError, ValueError):
        return None


def _said(ran: TmuxExit) -> str:
    return ran.err.decode(errors="replace").strip()


async def _capture(
    children: Children, tmux: Path, socket: Path, pane: str, how: tuple[str, ...], limit: float
) -> str | Unanswered:
    # [LAW:no-silent-failure] a server gone since the pane was named is said, never read as a blank screen.
    match await ran_at(children, tmux, socket, [("capture-pane", *how, "-t", pane)], limit):
        case TmuxExit(code=0, out=out):
            return out.decode(errors="replace").rstrip()
        case TmuxExit() as refused:
            return Unanswered(f"tmux at {socket} did not show pane {pane}: {_said(refused)}")
        case TmuxUnstarted(reason=reason):
            return Unanswered(reason)
        case Unanswered() as unanswered:
            return unanswered


def _pasted(input: Input) -> bytes | None:
    """What of `input` is pasted rather than pressed, as tmux's stdin: a prompt, a command's arguments; none of a key or
    a command with none."""
    match input:
        case Text() as text:
            return text.typed.encode()
        case Command(args=str() as args):
            return args.encode()
        case Command() | Key():
            return None


def _settle_seconds(input: Input) -> float:
    """How long the keys of `input` keep the session's input to themselves: an Escape until it is read alone."""
    match input:
        case Key(key="escape"):
            return LONE_ESCAPE
        case Text() | Command() | Key():
            return 0.0


# What a typing list prints once all that can fail with nothing typed has run, and before its first key; and what it
# prints where its pane's program has exited, which tmux sends keys to without a word and refuses a paste.
TYPING, EXITED = "hands-typing", "hands-exited"


def _typing(pane: str, input: Input, buffer: str) -> Commands:
    """The tmux command list that types `input` into `pane`, tmux's stdin holding what of it is pasted.

    The pane is looked for first, by typing nothing into it, so a pane gone since it was read stops the list before the
    prompt sits in a buffer that only a paste would delete; then what is pasted is loaded where the pane's program runs,
    and EXITED printed where it has exited, in its place; then TYPING is printed, and only then is a key typed. The
    names in the commands `if-shell` parses are a uuid's and hands' own, which hold nothing tmux would read as syntax. A
    paste is bracketed (-p), so its newlines stay in the prompt rather than send it; pasted
    as they are rather than as carriage returns (-r); and its buffer is deleted once pasted (-d). A command's name and
    the space behind it are pressed as keys and its arguments pasted after them, as fritter types one, so a long paste
    Claude Code folds into a placeholder cannot fold the command in with it.
    """
    # if-shell does not look for its pane: send-keys, which does, comes first. Then if-shell prints EXITED where the pane's
    # program has exited, and otherwise runs what it is given.
    found = ("send-keys", "-t", pane, "-l", "")
    exited = ("if-shell", "-F", "-t", pane, "#{pane_dead}", f"display-message -p {EXITED}")
    loaded = [found, (*exited, f"load-buffer -b {buffer} -")]
    unloaded = [found, exited]
    typing = ("display-message", "-p", TYPING)
    paste = ("paste-buffer", "-p", "-r", "-d", "-b", buffer, "-t", pane)
    enter = ("send-keys", "-t", pane, "Enter")
    match input:
        case Text():
            return [*loaded, typing, paste, enter]
        case Command(args=None) as command:
            return [*unloaded, typing, ("send-keys", "-t", pane, "-l", command.word), enter]
        case Command() as command:
            return [*loaded, typing, ("send-keys", "-t", pane, "-l", f"{command.word} "), paste, enter]
        case Key(key=key):
            return [*unloaded, typing, ("send-keys", "-t", pane, tmux_key(key))]


# How long an Escape keeps the session's input to itself: fritter's loneEscape (fritter/control.go).
LONE_ESCAPE = 0.1


def tmux_key(key: Keystroke) -> str:
    """[LAW:types-are-the-program] each chord hands speaks, as tmux names its key: pyrefly holds every Keystroke to one."""
    match key:
        case "escape":
            return "Escape"
        case "enter":
            return "Enter"
        case "ctrl_c":
            return "C-c"
        case "ctrl_e":
            return "C-e"
        case "ctrl_h":
            return "C-h"
        case "ctrl_k":
            return "C-k"
        case "ctrl_u":
            return "C-u"
        case "ctrl_q":
            return "C-q"
        case "up":
            return "Up"
        case "down":
            return "Down"
        case "tab":
            return "Tab"
        case "shift_tab":
            return "BTab"


async def ran_at(
    children: Children,
    tmux: Path,
    socket: Path,
    commands: Commands,
    limit: float = ANSWER_SECONDS,
    given: bytes | None = None,
) -> TmuxExit | TmuxUnstarted | Unanswered:
    """How the tmux server at `socket` exited from `commands`, `given` on tmux's stdin: or that tmux was not run, so did
    nothing; or why it gave no answer within `limit`, so may have done any of it. tmux runs in the daemon's environment."""
    return await _ran(
        children,
        tmux,
        ("-S", str(socket)),
        commands,
        f"tmux at {socket} did not answer {commands[0][0]}",
        limit,
        None,
        given,
    )


async def _ran(
    children: Children,
    tmux: Path,
    options: Sequence[str],
    commands: Commands,
    unanswered: str,
    limit: float,
    environment: Mapping[str, str] | None,
    given: bytes | None = None,
) -> TmuxExit | TmuxUnstarted | Unanswered:
    """[LAW:single-enforcer] the one run of tmux that hands waits on, given its `options`, which tmux reads before any
    command, then `commands`: its exit, or that it did nothing, or `unanswered` and why. [LAW:single-enforcer] exception:
    the brain's lifeline runs one of its own at hands' end, which nothing is left to wait on (hands.brain.lifeline),
    given it by `ending`."""
    ran = await children.run(str(tmux), *options, *_argv(commands), limit=limit, env=environment, given=given)
    match ran:
        case child.Ran(ending=waitstatus.Exited(code=code), out=out, err=err):
            return TmuxExit(code, out.data, err.data)
        case child.NeverStarted():
            return TmuxUnstarted(f"tmux {child.said(ran)}")
        case child.Ran() | child.Unreaped() | child.Lost():
            return Unanswered(f"{unanswered}: tmux {child.said(ran)}")
