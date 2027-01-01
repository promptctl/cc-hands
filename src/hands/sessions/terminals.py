"""The terminals hands types into and reads past the Mac's processes: the user's tmux servers, the panes each holds and
the clients attached to it (`Terminals`), and the fritters that wrapped sessions (`Fritters`). Each has one real adapter,
`hands.sessions.tmux.TmuxTerminals` and `hands.sessions.typing.FritterSockets`, which only a composition root builds;
every other module is handed the interface."""

import os
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

from hands.core.effects import DraftTyping, Fritter, Input, Text, Type
from hands.core.screen import Box, typable
from hands.core.tmux import Pane, Server, Unanswered
from hands.sessions.child import Children
from hands.sessions.processes import Pid
from hands.sessions.waitstatus import Exited, Signalled


class Untyped(Exception):
    """Nothing was typed: fritter or tmux could not be reached, or refused, or could not write. The message says which."""


class OrdinaryFritter(Untyped):
    """The PID matches, but this connection implements only the original Fritter protocol."""


class Unconfirmed(Exception):
    """fritter or tmux was handed the input and never said whether it typed it: it may be in the session. The message
    says why no answer came."""


@dataclass(frozen=True)
class Opened:
    """A window opened in a tmux session: whether the session was made for it, the socket of the server it opened in by
    its real path, as tmux names it, the window's pane (`%12`), and the pid of the process the pane runs."""

    made: bool
    socket: Path
    pane: str
    pid: Pid


@dataclass(frozen=True)
class Unopened:
    """tmux answered that it opened no window, and why."""

    reason: str


@dataclass(frozen=True)
class Unkept:
    """A session tmux made (`Terminals.make`), its window `opened` and running, whose server will not keep it with no
    client attached, or did not say whether it will: why."""

    opened: Opened
    reason: str


@dataclass(frozen=True)
class Unended:
    """Why a session may be left: tmux, asked to end it, did not say it had; or there is no tmux to end it."""

    reason: str


# A session ended by its name, or none there by that name to end.
type SessionEnd = Literal["ended", "none"]


@dataclass(frozen=True)
class UnknownSignal:
    """A signal that ended a pane's process, as its server `printed` it, which names no signal Python knows."""

    printed: str


@dataclass(frozen=True)
class Dead:
    """A pane whose process ended and that remain-on-exit keeps: how the process ended, as its server says, or None
    where it says the pane is dead and not how."""

    ending: Exited | Signalled | UnknownSignal | None


# A pane as its server says it is: running its process, dead, or closed, with its window, since its process ended.
type PaneState = Literal["running", "closed"] | Dead


class Terminals(Protocol):
    """The user's tmux servers, as they stand when asked."""

    def sockets(self, directory: Path) -> list[Path]:
        """Every socket in `directory`, where tmux puts the sockets of the servers it starts, by its real path, as tmux
        names a server in each pane's $TMUX and Opened: one a server that exited left behind among them."""
        ...

    async def panes(self, socket: Path) -> Server:
        """The live panes the server at `socket` holds, by the device of each one's terminal: none where no server
        listens; a pane whose terminal closed since it was listed is left out, as it shows and runs nothing."""
        ...

    async def clients(self, socket: Path) -> Mapping[int, int] | Unanswered:
        """Each client attached to the server at `socket` on a terminal, by its terminal's device, to the device of the
        pane it shows: none where no server listens; a client with no terminal, as one in control mode, is on no screen."""
        ...

    async def shown(self, socket: Path, pane: str) -> str | Unanswered:
        """The text pane `pane` of the server at `socket` shows now, down to its last line drawn on: of a dead pane,
        tmux's notice that it is dead, which takes a line of what its program drew off the screen (tmux 3.8)."""
        ...

    async def styled(self, socket: Path, pane: str) -> str | Unanswered:
        """What pane `pane` of the server at `socket` shows now, as `shown` says it, with the attributes each character is
        drawn in kept as SGR: what tells Claude Code's dim placeholder from words (hands.core.screen)."""
        ...

    async def state(self, socket: Path, pane: str) -> PaneState | Unanswered:
        """Whether pane `pane` of the server at `socket` still runs its process, and how a dead one's ended."""
        ...

    async def open(
        self,
        session: str,
        folder: Path,
        command: Sequence[str],
        window: Mapping[str, str],
        environment: Mapping[str, str],
    ) -> Opened | Unopened | Unanswered:
        """Open a detached window of tmux session `session`, in `folder`, running `command` with the variables of `window`
        set, making the session where there is none, in the server a `tmux` run in `environment` reaches, as tmux picks
        it: the one its $TMUX names, or else its default one. A server this starts takes `environment` as every window's.
        Unanswered where tmux gave no answer, so a window may have opened."""
        ...

    async def make(
        self,
        session: str,
        folder: Path,
        command: Sequence[str],
        environment: Mapping[str, str],
        columns: int,
        rows: int,
    ) -> Opened | Unkept | Unopened | Unanswered:
        """Make tmux session `session`, `columns` by `rows`, its one window in `folder` running `command`, in the server
        `open` reaches in `environment`, kept with no client attached and its window closed as `command` ends, whatever
        the user's own tmux.conf says. Unopened where tmux made none, as where a session by that name is there already;
        Unkept where its server exits once no client is attached, or did not say whether it does; Unanswered where tmux
        gave no answer, so it may have made it."""
        ...

    async def end(self, session: str, environment: Mapping[str, str]) -> SessionEnd | Unended:
        """End tmux session `session`, and no other whose name it begins, in the server `open` reaches in `environment`:
        "none" where that server holds none so named, or none listens."""
        ...

    def ending(self, session: str) -> tuple[str, ...] | Unended:
        """The command that ends `session` as `end` does, for a process run in the same environment to run where nothing
        is left to wait on its answer: the brain's lifeline runs it at hands' end (hands.brain.lifeline). Unended where
        no tmux is there to run."""
        ...

    async def type(self, pane: Pane, input: Input) -> None:
        """Type `input` into `pane` as someone at its keyboard would. Raises Untyped saying why nothing was typed, or
        Unconfirmed where tmux gave no answer, so it may have been."""
        ...


# The user's tmux servers, asked through `Children` with the tmux a `tmux` run in an environment runs: what a composition
# root binds.
type TerminalsOn = Callable[[Children, Mapping[str, str]], Terminals]


type PromptStatus = Literal["available", "ordinary", "editing", "lost", "unknown"]
type InspectPrompt = Callable[[Fritter, str], PromptStatus]
type SubmitPrompt = Callable[[], Awaitable[None]]
type PreparePrompt = Callable[[Type[Text]], Awaitable[SubmitPrompt]]


class PromptWriter(Protocol):
    def prepare(self, effect: Type[Text]) -> Awaitable[SubmitPrompt]:
        """Check the destination without writing. The returned operation waits for Claude to take the prompt."""
        ...


class Fritters(PromptWriter, Protocol):
    """The fritters that wrapped sessions, each at its control socket."""

    async def type(self, fritter: Fritter, input: Input, *, session: str = "") -> None:
        """Type `input` into the session `fritter` wrapped, as someone at its keyboard would. Raises Untyped saying why
        nothing was typed, or Unconfirmed where fritter was asked and gave no answer, so it may have been."""
        ...


async def type_into(terminals: Terminals, fritters: Fritters, typed: Type[Input]) -> None:
    """Type `typed`'s input into its session by its writer: the fritter that wrapped it, or the tmux pane it runs in."""
    match typed.writer:
        case Fritter() as fritter:
            await fritters.type(fritter, typed.input, session=typed.session)
        case Pane() as pane:
            if isinstance(typed, DraftTyping):
                await _check_draft_input(terminals, pane)
            await terminals.type(pane, typed.input)


async def _check_draft_input(terminals: Terminals, pane: Pane) -> None:
    # [LAW:single-enforcer] Both reviewed sends and remote host drafts enter here.
    # A capture is evidence of what Claude drew, not a lock on its keyboard.
    shown = await terminals.styled(pane.socket, pane.id)
    if isinstance(shown, Unanswered):
        raise Untyped(f"Couldn’t read the Claude Code prompt in tmux pane {pane.id}: {shown.reason}")
    match typable(shown):
        case Box(drafted=False):
            return
        case Box(drafted=True):
            raise Untyped("There’s unfinished input in the tmux pane. Finish or save it in Claude Code before sending")
        case _:
            raise Untyped("Can’t verify an empty Claude Code prompt in the tmux pane. Check that terminal before sending")


def device(tty: str) -> int | None:
    """The device number of the terminal at `tty`, as tmux or an app names one; none for one closed since it was named,
    which is gone and shows or runs nothing. Raises OSError where it could not be read."""
    try:
        return os.stat(tty).st_rdev
    except FileNotFoundError:
        return None
