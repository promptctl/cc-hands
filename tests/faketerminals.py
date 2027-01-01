"""The user's terminals as values, for a test to hand to anything that takes `Terminals` or `Fritters`, and the Mac's screen,
for one that takes `Screen`: tmux servers by socket, each with its panes and the clients attached to it; the fritters that
wrapped sessions; and what a session's program read of what was typed into it, as tmux and fritter type it
(tests/terminalscontract.py holds the fake to both)."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import count
from pathlib import Path

from fakeprocesses import USER

from hands.core.effects import Command, Fritter, Input, Key, Text, Type
from hands.core.front import FrontUnread
from hands.core.session import Keystroke
from hands.core.tmux import Listed, Pane, Server, Unanswered
from hands.sessions import waitstatus
from hands.sessions.panes import socket_directory
from hands.sessions.processes import Pid
from hands.sessions.screen import FrontApp, FrontTab
from hands.sessions.terminals import (
    Dead,
    Opened,
    OrdinaryFritter,
    PaneState,
    PromptStatus,
    SessionEnd,
    SubmitPrompt,
    Unconfirmed,
    Unended,
    Unkept,
    Unopened,
    Untyped,
)

# How a program that asked for bracketed paste reads a paste, as tmux and fritter bracket it.
PASTE_START, PASTE_END = "\x1b[200~", "\x1b[201~"
# A fake Claude prompt ready for text, with the empty input's dim placeholder.
EMPTY_CLAUDE_PROMPT = "───────\n❯\u00a0\x1b[2mAsk Claude\x1b[0m\n───────"
# How tmux 3.8 begins the notice it writes on a dead pane's screen: "Pane is dead (signal term, <when>)".
DEAD = "Pane is dead"
# The program a fake terminals' `ending` names: one no real terminal runs.
ENDS = "fake-terminals-end"
# The columns and rows of a pane's screen, as tmux sizes a detached session's window it is given no size for.
COLUMNS, ROWS = 80, 24


@dataclass
class FakePane:
    """A pane of a fake tmux server: its id, the device of its terminal, the tmux session and window it is in, the pid of
    the process it runs, what its screen shows, how its process ended where it did and the pane was kept (`ended`), what
    its program read of what was typed into it, the variables its window was given, whether it is kept once its program
    ends (remain-on-exit), and its columns and rows."""

    id: str
    terminal: int
    session: str
    window: int = 0
    pid: int = 0
    screen: str = ""
    ended: waitstatus.Exited | waitstatus.Signalled | None = None
    read: str = ""
    # The variables the window was opened with, beyond its server's environment.
    environment: dict[str, str] = field(default_factory=dict[str, str])
    kept: bool = False
    size: tuple[int, int] = (COLUMNS, ROWS)

    def end(self, ending: waitstatus.Exited | waitstatus.Signalled) -> None:
        """Its program ends as `ending` says and the pane is kept, as remain-on-exit keeps one in tmux 3.8: the screen,
        ROWS rows, scrolls a row off, and tmux writes its notice on the bottom row, under every row the program left
        empty."""
        _, *rest = [*(rows := self.screen.split("\n")), *[""] * (ROWS - len(rows))]
        match ending:
            case waitstatus.Exited(code=code):
                how = f"status {code}"
            case waitstatus.Signalled(signal=died):
                how = f"signal {died.name.removeprefix('SIG').lower()}"
        self.screen = "\n".join([*rest, f"{DEAD} ({how})"])
        self.ended = ending


@dataclass(frozen=True)
class Answering:
    """A server that answers what it is asked."""


@dataclass(frozen=True)
class Refusing:
    """A server whose socket refuses tmux a connection, and what tmux says of it."""

    said: str


@dataclass(frozen=True)
class Wedged:
    """A server that answers nothing, and what tmux's wait for it ended with."""

    said: str


@dataclass(frozen=True)
class Exited:
    """A server that exited, as one killed does, leaving its socket behind: nothing listens there."""


@dataclass
class FakeServer:
    """A fake tmux server: its panes; each client attached to it on a terminal, by its terminal's device, to the id of
    the pane it shows; whether it answers, or has exited; and, as the user's tmux.conf has them for every session,
    whether it exits once no client is attached to it (exit-unattached), whether it destroys a session once none is
    (destroy-unattached), and whether it keeps a pane whose program ended (remain-on-exit); and the sessions that say
    for themselves they are kept with none attached."""

    panes: list[FakePane] = field(default_factory=list[FakePane])
    clients: dict[int, str] = field(default_factory=dict[int, str])
    answering: Answering | Refusing | Wedged | Exited = Answering()
    exits_unattached: bool = False
    destroys_unattached: bool = False
    remains: bool = False
    kept_unattached: set[str] = field(default_factory=set[str])

    def pane(self, id: str) -> FakePane | None:
        return next((pane for pane in self.panes if pane.id == id), None)

    def close(self, pane: FakePane) -> None:
        """`pane`'s program ends and its window closes with it."""
        self.panes.remove(pane)

    def kill(self, pane: FakePane, ending: waitstatus.Exited | waitstatus.Signalled) -> None:
        """`pane`'s program ends as `ending` says: the pane kept where it is (remain-on-exit), its window closed where not."""
        if pane.kept:
            pane.end(ending)
        else:
            self.close(pane)

    def detach(self, client: int) -> None:
        """`client` detaches: then, where the server destroys a session no client is attached to, each such session that
        does not say it is kept, as tmux 3.8a checks every session once a client goes."""
        del self.clients[client]
        attached = {pane.session for pane in self.panes if pane.id in self.clients.values()}
        for pane in [*self.panes]:
            if self.destroys_unattached and pane.session not in attached | self.kept_unattached:
                self.close(pane)


def ignored(pane: FakePane, command: Sequence[str], environment: Mapping[str, str]) -> None:
    pass


def unheeded(pane: FakePane) -> None:
    pass


def reached(environment: Mapping[str, str], user: int) -> Path:
    """The socket of the server tmux 3.8 picks for a `tmux` run in `environment` by `user`, with no -S or -L: the one
    $TMUX names, all of it before its first comma, where it is neither empty nor begins with one; or else the default
    one where tmux puts the user's sockets."""
    match environment.get("TMUX", ""):
        case str(named) if named and not named.startswith(","):
            return Path(named.partition(",")[0])
        case _:
            return socket_directory(environment, user) / "default"


class FakeTerminals:
    """Terminals that hold `servers` by socket, of the user `user`. A window opened is a new pane of the server tmux would
    pick, started there where none listens, handed to `opened` with what it runs and the environment it was opened in,
    for a test to put its process in a fake table; a pane of a session ended is handed to `closed`, as tmux hangs up the
    process it runs."""

    def __init__(
        self,
        servers: Mapping[Path, FakeServer] | None = None,
        opened: Callable[[FakePane, Sequence[str], Mapping[str, str]], None] = ignored,
        user: int = USER,
        closed: Callable[[FakePane], None] = unheeded,
        starting: Callable[[], FakeServer] = FakeServer,
    ) -> None:
        self.servers = dict(servers or {})
        self._opened = opened
        self._closed = closed
        self._user = user
        self._starting = starting
        self._ids = count(
            max((int(pane.id[1:]) + 1 for server in self.servers.values() for pane in server.panes), default=0)
        )
        self._ttys = count(0x10000100)
        self._pids = count(7000)

    def sockets(self, directory: Path) -> list[Path]:
        return [socket for socket in self.servers if socket.parent == directory]

    async def panes(self, socket: Path) -> Server:
        match self._asked(socket, "list-panes"):
            case Unanswered() as unanswered:
                return unanswered
            case None:
                return Listed({})
            case FakeServer(panes=panes):
                return Listed(
                    {
                        pane.terminal: Pane(socket, pane.id, pane.session, pane.window)
                        for pane in panes
                        if pane.ended is None
                    }
                )

    async def clients(self, socket: Path) -> Mapping[int, int] | Unanswered:
        match self._asked(socket, "list-clients"):
            case Unanswered() as unanswered:
                return unanswered
            case None:
                return {}
            case FakeServer() as server:
                return {
                    client: shown.terminal
                    for client, id in server.clients.items()
                    if (shown := server.pane(id)) is not None
                }

    async def shown(self, socket: Path, pane: str) -> str | Unanswered:
        match self._shown(socket, pane):
            case FakePane(screen=screen):
                return screen.rstrip()
            case Unanswered() as unanswered:
                return unanswered

    async def styled(self, socket: Path, pane: str) -> str | Unanswered:
        # A fake screen holds what is drawn, its attributes among it as SGR where a test draws them.
        return await self.shown(socket, pane)

    async def state(self, socket: Path, pane: str) -> PaneState | Unanswered:
        match self._asked(socket, "list-panes"):
            case Unanswered() as unanswered:
                return unanswered
            case None:
                return "closed"
            case FakeServer() as server:
                match server.pane(pane):
                    case None:
                        return "closed"
                    case FakePane(ended=ended):
                        return "running" if ended is None else Dead(ended)

    async def open(
        self,
        session: str,
        folder: Path,
        command: Sequence[str],
        window: Mapping[str, str],
        environment: Mapping[str, str],
    ) -> Opened | Unopened | Unanswered:
        socket = reached(environment, self._user)
        match self.servers.get(socket):
            case FakeServer(answering=Refusing(said=said)):
                return Unopened(f"tmux could not make session {session}: {said}")
            case FakeServer(answering=Wedged(said=said)):
                return Unanswered(f"tmux did not answer new-session: tmux {said}")
            case FakeServer(answering=Answering()) as server:
                pass
            case _:
                # Where none listens, tmux starts a server for the window.
                server = self._started(socket)
        return self._window(socket, server, session, command, window, environment, server.remains, (COLUMNS, ROWS))

    async def make(
        self,
        session: str,
        folder: Path,
        command: Sequence[str],
        environment: Mapping[str, str],
        columns: int,
        rows: int,
    ) -> Opened | Unkept | Unopened | Unanswered:
        socket = reached(environment, self._user)
        match self.servers.get(socket):
            case FakeServer(answering=Refusing(said=said)):
                return Unopened(f"tmux could not make session {session}: {said}")
            case FakeServer(answering=Wedged(said=said)):
                return Unanswered(f"tmux did not answer new-session: tmux {said}")
            case FakeServer(answering=Answering()) as server if any(pane.session == session for pane in server.panes):
                return Unopened(f"tmux could not make session {session}: duplicate session: {session}")
            case FakeServer(answering=Answering()) as server:
                pass
            case _:
                server = self._started(socket)
        made = self._window(socket, server, session, command, {}, environment, False, (columns, rows))
        server.kept_unattached.add(session)
        if server.exits_unattached:
            return Unkept(made, "its server exits once no client is attached to it (exit-unattached on)")
        return made

    async def end(self, session: str, environment: Mapping[str, str]) -> SessionEnd | Unended:
        socket = reached(environment, self._user)
        match self.servers.get(socket):
            case FakeServer(answering=Refusing(said=said)):
                return Unended(said)
            case FakeServer(answering=Wedged(said=said)):
                return Unended(f"tmux did not answer kill-session: tmux {said}")
            case FakeServer(answering=Answering()) as server if ended := [
                pane for pane in server.panes if pane.session == session
            ]:
                for pane in ended:
                    server.close(pane)
                    self._closed(pane)
                return "ended"
            case _:
                return "none"

    def ending(self, session: str) -> tuple[str, ...] | Unended:
        # The fake's own command, which `ran` runs: what tmux is given to end a session is the real adapter's alone, held
        # to tmux by test_tmux.py and the contract's run against it.
        return (ENDS, session)

    async def ran(self, command: Sequence[str], environment: Mapping[str, str]) -> None:
        """`command`, as `ending` gives it, run in `environment`."""
        match tuple(command):
            case (program, session) if program == ENDS:
                _ = await self.end(session, environment)
            case other:
                raise AssertionError(f"the fake terminals run no {other}")

    async def type(self, pane: Pane, input: Input) -> None:
        match self.servers.get(pane.socket):
            case FakeServer(answering=Wedged(said=said)):
                raise Unconfirmed(
                    f"tmux at {pane.socket} was asked to type into pane {pane.id} and never said whether it did: tmux {said}"
                )
            case FakeServer(answering=Answering()) as server if (
                typed := server.pane(pane.id)
            ) is not None and typed.ended is not None:
                raise Untyped(f"tmux at {pane.socket} did not type into pane {pane.id}: its program has exited")
            case FakeServer(answering=Answering()) as server if (typed := server.pane(pane.id)) is not None:
                typed.read += keyed(input)
            case server:
                raise Untyped(
                    f"tmux at {pane.socket} did not type into pane {pane.id}: {_refused(pane.socket, pane.id, server)}"
                )

    def _window(
        self,
        socket: Path,
        server: FakeServer,
        session: str,
        command: Sequence[str],
        window: Mapping[str, str],
        environment: Mapping[str, str],
        kept: bool,
        size: tuple[int, int],
    ) -> Opened:
        windows = [pane.window for pane in server.panes if pane.session == session]
        pane = FakePane(
            f"%{next(self._ids)}",
            next(self._ttys),
            session,
            max(windows, default=-1) + 1,
            next(self._pids),
            environment=dict(window),
            kept=kept,
            size=size,
        )
        server.panes.append(pane)
        self._opened(pane, command, environment)
        return Opened(not windows, socket, pane.id, Pid(pane.pid))

    def _started(self, socket: Path) -> FakeServer:
        """A server started at `socket`, in place of one that exited there."""
        server = self.servers[socket] = self._starting()
        return server

    def _asked(self, socket: Path, command: str) -> FakeServer | Unanswered | None:
        """The server at `socket`, none where none listens, or why it did not answer `command`, as tmux words it."""
        match self.servers.get(socket):
            case FakeServer(answering=Refusing(said=said)):
                return Unanswered(f"tmux at {socket} did not answer {command}: {said}")
            case FakeServer(answering=Wedged(said=said)):
                return Unanswered(f"tmux at {socket} did not answer {command}: tmux {said}")
            case FakeServer(answering=Exited()) | None:
                return None
            case FakeServer() as server:
                return server

    def _shown(self, socket: Path, id: str) -> FakePane | Unanswered:
        """Pane `id` of the server at `socket`, as capture-pane finds it, or why it did not show it."""
        match self.servers.get(socket):
            case FakeServer(answering=Wedged(said=said)):
                return Unanswered(f"tmux at {socket} did not answer capture-pane: tmux {said}")
            case FakeServer(answering=Answering()) as server if (shown := server.pane(id)) is not None:
                return shown
            case server:
                return Unanswered(f"tmux at {socket} did not show pane {id}: {_refused(socket, id, server)}")


def _refused(socket: Path, id: str, server: FakeServer | None) -> str:
    """What tmux says, refusing to act on pane `id` of `server` at `socket`."""
    match server:
        case FakeServer(answering=Refusing(said=said)):
            return said
        case FakeServer(answering=Exited()) | None:
            return f"no server running on {socket}"
        case FakeServer():
            return f"can't find pane: {id}"


class FakeFritters:
    """Fritters listening at the sockets of `listening`, each typing into the pid it wrapped; those of `wedged`, which
    take a request and never answer; and what each one's program read of what was typed into it, by its socket."""

    def __init__(self, listening: Mapping[Path, int] | None = None) -> None:
        self.listening = dict(listening or {})
        self.wedged: set[Path] = set()
        self.read: dict[Path, str] = {}
        self.recipients: list[str] = []
        self.prompts: dict[str, PromptStatus] = {}

    def inspect(self, fritter: Fritter, session: str) -> PromptStatus:
        if self.listening.get(fritter.socket) != fritter.pid:
            return "lost"
        return self.prompts.get(session, "unknown" if fritter.socket in self.wedged else "available")

    async def prepare(self, effect: Type[Text]) -> SubmitPrompt:
        writer = effect.writer
        if not isinstance(writer, Fritter):
            raise Untyped("Open a connected terminal.")
        if self.inspect(writer, effect.session) == "ordinary":
            raise OrdinaryFritter("Original keyboard protocol")

        async def submit() -> None:
            self._write(writer, effect.input, effect.session)

        return submit

    async def type(self, fritter: Fritter, input: Input, *, session: str = "") -> None:
        self._write(fritter, input, session)

    def _write(self, fritter: Fritter, input: Input, session: str) -> None:
        if self.listening.get(fritter.socket) != fritter.pid:
            raise Untyped(
                f"cannot talk to the fritter wrapping {fritter.pid} at {fritter.socket}: [Errno 2] No such file or directory"
            )
        if fritter.socket in self.wedged:
            raise Unconfirmed(
                f"the fritter wrapping {fritter.pid} at {fritter.socket} was asked to type and never said whether it did: timed out"
            )
        self.recipients.append(session)
        self.read[fritter.socket] = self.read.get(fritter.socket, "") + keyed(input)


def keyed(input: Input) -> str:
    """What a program that asked for bracketed paste reads of `input` typed into it: a prompt pasted and sent with Return,
    a command's name pressed and its arguments pasted behind it, and a chord as its bytes."""
    match input:
        case Text() as text:
            return f"{PASTE_START}{text.typed}{PASTE_END}\r"
        case Command(args=None) as command:
            return f"{command.word}\r"
        case Command(args=args) as command:
            return f"{command.word} {PASTE_START}{args}{PASTE_END}\r"
        case Key(key=key):
            return chord(key)


def chord(key: Keystroke) -> str:
    """The bytes a program on a terminal in raw mode reads `key` as: pyrefly holds every Keystroke to one."""
    match key:
        case "escape":
            return "\x1b"
        case "enter":
            return "\r"
        case "ctrl_c":
            return "\x03"
        case "ctrl_e":
            return "\x05"
        case "ctrl_h":
            return "\x08"
        case "ctrl_k":
            return "\x0b"
        case "ctrl_u":
            return "\x15"
        case "ctrl_q":
            return "\x11"
        case "up":
            return "\x1b[A"
        case "down":
            return "\x1b[B"
        case "tab":
            return "\t"
        case "shift_tab":
            return "\x1b[Z"


@dataclass
class FakeScreen:
    """A screen that answers `front` when asked."""

    front_app: FrontTab | FrontApp | FrontUnread

    async def front(self) -> FrontTab | FrontApp | FrontUnread:
        return self.front_app
