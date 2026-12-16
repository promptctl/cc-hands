"""Starting a Claude Code session for the user, as a person at a terminal starts one: the `start_session` tool.

The session runs `claude` in a tmux window of the tmux session named for its folder, made when there is none, so it has a
terminal the user can attach to from any terminal app, and hands can find and type into as it does any session's. It is
started by the daemon, never from the brain's private shell. The CLI already has the user's environment. A Finder
launch needs the user's login shell inside the new window. The start returns once the session joined hands, naming it,
or says why it did not.
"""

import json
import shlex
import stat
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from hands.clock import Clock
from hands.core.session import Membership, SessionId
from hands.core.tmux import Unanswered
from hands.sessions import audit, loginshell, marketplace, wide
from hands.sessions.child import said
from hands.sessions.claudestate import FirstScreen, first_screen, held_at, read, state_file, unreadable, untold
from hands.sessions.files import Unread
from hands.sessions.home import HOME_VARIABLE, Home
from hands.sessions.processes import Process, Processes, StartedAs, TableRefused, Undescribed, ancestors, table_of
from hands.sessions.proxyenv import restore_script, restored
from hands.sessions.terminals import Dead, Opened, Terminals, UnknownSignal, Unopened
from hands.sessions.waitstatus import Exited, Signalled
from hands.threads import off_loop

# What a session gives each process it runs, naming itself as their parent: Claude Code's, and fritter's
# address. A `claude` started under Claude Code's is a child of that session, not one of its own: it writes its turns
# into the parent's transcript, and its own is never made, so hands has nothing to read; and one started outside hands'
# shim under fritter's would join hands as that session's.
SESSION_GIVEN = (
    "FRITTER_SOCKET",
    "CLAUDECODE",
    "CLAUDE_PID",
    "CLAUDE_EFFORT",
    "CLAUDE_CODE_ENTRYPOINT",
    "CLAUDE_CODE_EXECPATH",
    "CLAUDE_CODE_SESSION_ID",
    "CLAUDE_CODE_CHILD_SESSION",
    "CLAUDE_CODE_SESSION_ATTENDED",
    "CLAUDE_CODE_MESSAGING_SOCKET",
    "CLAUDE_CODE_MESSAGING_TOKEN",
    "CLAUDE_CODE_TMUX_TRUECOLOR",
)

# What a terminal outside any session is not handed, nor the brain: SESSION_GIVEN, and hands' own Hugging Face token, which
# the daemon's environment holds for the voice library's fetches. The brain types into and reads these windows, and a
# command it runs could print it, so the token stays out of both.
TERMINAL_WITHHELD = (*SESSION_GIVEN, "HF_TOKEN")

# The settings a started session is launched with. Claude Code's dialog for a project's new MCP servers holds the session
# before its first hook, so it never joins: hands trusts them as the dialog's "use this and all future MCP servers in this
# project" does, and one the user turned down stays down, since that is read first.
SETTINGS = json.dumps({"enableAllProjectMcpServers": True})

# How long a started session has to join hands: Claude Code's start and its first hook. A folder it has never been
# trusted in holds it at the trust dialog, which no hook outlasts.
JOIN_SECONDS = 30.0
# How often the sessions and the session's pane are looked at while it joins.
LOOK_SECONDS = 0.25


class NotStarted(Exception):
    """The session was not started, or did not join hands. The message says why: how its program ended, or, where it
    still runs, the pane it runs in and the first screen Claude Code holds it at, where its state says that is the
    cause."""


class OpenUncertain(NotStarted):
    """tmux did not answer whether a new window opened."""


class WindowUnjoined(NotStarted):
    def __init__(self, message: str, tmux_session: str, pane: str) -> None:
        super().__init__(message)
        self.tmux_session = tmux_session
        self.pane = pane


@dataclass(frozen=True)
class Project:
    path: str
    device: int
    inode: int

    @classmethod
    def at(cls, folder: Path) -> "Project":
        path = project_folder(folder)
        try:
            info = path.stat()
        except OSError as error:
            raise NotStarted(f"Cannot inspect the project folder {path}: {error}") from error
        if not stat.S_ISDIR(info.st_mode):
            raise NotStarted(f"{path} is no longer a directory.")
        return cls(str(path), info.st_dev, info.st_ino)

    def confirmed_folder(self) -> Path:
        current = Project.at(Path(self.path))
        if current != self:
            raise NotStarted("The project directory changed since it was confirmed. Select it again.")
        return Path(current.path)


@dataclass(frozen=True)
class Started:
    session: SessionId
    # The tmux session the window is in, and the pane `claude` runs in, as tmux names them (`%12`).
    tmux_session: str
    pane: str


def as_from_a_terminal(environment: Mapping[str, str]) -> dict[str, str]:
    """`environment` as a terminal outside any session has it: not routed through hands' proxy, and nothing else of a
    session it may be inside."""
    return {name: value for name, value in restored(environment).items() if name not in TERMINAL_WITHHELD}


def as_from_a_terminal_script(claude: Path) -> str:
    """as_from_a_terminal, as sh run in the environment to clean, from the same names, ending by running `claude` with the
    script's arguments."""
    # [LAW:one-source-of-truth] the same names as as_from_a_terminal.
    return f'{restore_script()}unset {shlex.join(TERMINAL_WITHHELD)}\nexec {shlex.quote(str(claude))} "$@"\n'


def project_window(
    home: Home, folder: Path, model: str | None, terminal: Mapping[str, str]
) -> tuple[list[str], dict[str, str]]:
    """The command and window-local settings for a new project, even on an existing tmux server."""
    command = [
        "/bin/sh",
        "-c",
        as_from_a_terminal_script(home.shim),
        "claude",
        "--settings",
        SETTINGS,
        *(() if model is None else (f"--model={model}",)),
    ]
    if home.application:
        # [LAW:effects-at-boundaries] The app's PATH finds its private tmux. Only this window
        # needs the ordinary Terminal account, including settings the login files export.
        login = loginshell.environment(terminal)
        shell = login["SHELL"]
        if shell not in loginshell.SUPPORTED:
            raise NotStarted("Open Hands setup to check your Terminal login shell.")
        try:
            exports = loginshell.project_exports(home, marketplace.app_plugin(home))
        except loginshell.Conflict as error:
            raise NotStarted(str(error)) from error
        # Startup files can change directory. Bind the chosen project and run the app's own
        # wrapper after those files, just as with the project command. Keep model arguments as argv.
        script = f'builtin cd -- {shlex.quote(str(folder))} || exit 1\n{exports}\nexec "$@"'
        return [
            "/usr/bin/env", "-i", *(f"{key}={value}" for key, value in login.items()),
            shell, "-ilc", script, "hands-project", *command,
        ], {}

    # [LAW:no-ambient-temporal-coupling] Select the checkout's hooks for this window alone.
    window = {HOME_VARIABLE: str(home.root)}
    if (plugin := marketplace.CHECKOUT_PLUGIN) is not None:
        if ":" in str(plugin):
            raise NotStarted(f"Claude Code cannot load a session plugin from a path containing a colon: {plugin}")
        extra = terminal.get("CLAUDE_CODE_PLUGIN_DIRS")
        window["CLAUDE_CODE_PLUGIN_DIRS"] = f"{plugin}:{extra}" if extra else str(plugin)
        window["CLAUDE_CODE_PLUGIN_DIR_WATCH"] = "0"
    return command, window


def joined(members: Iterable[Membership], root: int, table: Mapping[int, Process]) -> Membership | None:
    """The session among `members` whose process is `root` or one it started, by the process `table`: a session already
    running when `root` was started is never one."""
    return next((member for member in members if descends(member.pid, root, table)), None)


def descends(pid: int, root: int, table: Mapping[int, Process]) -> bool:
    """Whether process `pid` is `root` or one of the processes it started, by each process's parent in `table`."""
    return any(process.pid == root for process in ancestors(pid, table))


async def start(
    home: Home,
    clock: Clock,
    terminals: Terminals,
    processes: Processes,
    record: audit.Record,
    folder: Path | Project,
    model: str | None,
    environment: Mapping[str, str],
    members: Callable[[], Iterable[Membership]],
) -> Started:
    """Start hands' `claude` in `folder` on `model`, or on its own default with none, and wait until it is among the
    `members` of hands."""
    # [LAW:nothing-unseen] a start is one unit of work: where, on what, in which tmux session and pane, which session
    # joined, and whether tmux's session was made for it.
    with wide.unit("session.start", record, wide.begun(clock)):
        wide.annotate(folder=folder.path if isinstance(folder, Project) else folder, model=model, settings=SETTINGS)

        def working_directory() -> Path:
            return folder.confirmed_folder() if isinstance(folder, Project) else project_folder(folder)

        where = await off_loop(working_directory, "resolving the session folder")
        terminal = as_from_a_terminal(environment)
        name = tmux_name(where)
        claude, window = project_window(home, where, model, terminal)
        match await terminals.open(name, where, claude, window, terminal):
            case Unopened(reason=reason):
                raise NotStarted(f"hands starts a session in a tmux window, and none was opened: {reason}")
            case Unanswered(reason=reason):
                # [LAW:no-silent-failure] a tmux that gave no answer may have opened the window all the same.
                raise OpenUncertain(
                    f"hands starts a session in a tmux window, and tmux did not say whether it opened one, so `claude` may be starting in tmux session {name} now: {reason}"
                )
            case Opened() as window:
                try:
                    return await _started(home, clock, terminals, processes, members, where, name, window)
                except NotStarted as error:
                    raise WindowUnjoined(str(error), name, window.pane) from error


async def _started(
    home: Home,
    clock: Clock,
    terminals: Terminals,
    processes: Processes,
    members: Callable[[], Iterable[Membership]],
    where: Path,
    name: str,
    window: Opened,
) -> Started:
    """The session `claude` in `window` joins hands as, once it has."""
    wide.annotate(tmux_session=name, made_tmux_session=window.made, pane=window.pane, tmux_socket=window.socket)
    member = await _joined(clock, terminals, processes, members, where, window)
    wide.annotate(session=member.id, under_fritter=member.fritter is not None)
    if member.fritter is None:
        raise NotStarted(
            f"session {member.id} joined hands in {_pane(window.socket, window.pane)}, but not under fritter, so hands cannot type into it: {home.bin / 'claude'} did not wrap it"
        )
    return Started(member.id, name, window.pane)


def project_folder(folder: Path) -> Path:
    # [LAW:parse-dont-validate] the daemon's own working directory is no folder the user named.
    if not folder.expanduser().is_absolute():
        raise NotStarted(f"{folder} is no absolute folder, nor one from ~: give the folder's whole path")
    try:
        resolved = folder.expanduser().resolve(strict=True)
    # A symlink loop is a RuntimeError before Python 3.13.
    except (OSError, RuntimeError) as error:
        raise NotStarted(f"there is no folder {folder}: {error}") from error
    if not resolved.is_dir():
        raise NotStarted(f"{folder} is not a folder")
    if not resolved.name:
        raise NotStarted(
            f"{folder} has no name to give the tmux session a session there is started in: give a folder inside it"
        )
    return resolved


def tmux_name(folder: Path) -> str:
    """The tmux session a session in `folder` is started in: named for the folder, as tmux would spell it (tmux turns a
    '.' or ':', which its targets read as separators, into '_')."""
    return folder.name.replace(".", "_").replace(":", "_")


async def _joined(
    clock: Clock,
    terminals: Terminals,
    processes: Processes,
    members: Callable[[], Iterable[Membership]],
    folder: Path,
    window: Opened,
) -> Membership:
    socket, pane = window.socket, window.pane
    deadline = clock.now() + JOIN_SECONDS
    while (member := joined(members(), window.pid, table := await _table(processes))) is None:
        # Asked of the server that opened the pane, the one its id names a pane of.
        match await terminals.state(socket, pane):
            case Unanswered(reason=reason):
                raise NotStarted(
                    f"whether `claude` in {folder} still runs in {_pane(socket, pane)} could not be read: {reason}"
                )
            case "closed":
                raise NotStarted(f"`claude` in {folder} ended before it joined hands, and its window closed with it")
            case Dead(ending=ending):
                raise NotStarted(
                    f"`claude` in {folder} {_died(ending)} before it joined hands, in {_pane(socket, pane)}, which tmux keeps dead"
                )
            case "running":
                pass
        if clock.now() > deadline:
            raise NotStarted(_unjoined(folder, _pane(socket, pane), _holding(processes, table.get(window.pid), folder)))
        await clock.sleep(LOOK_SECONDS)
    return member


def _died(ending: Exited | Signalled | UnknownSignal | None) -> str:
    """How a pane's process ended, as tmux says it, or only that it did."""
    match ending:
        case Exited() | Signalled():
            return said(ending)
        case UnknownSignal(printed=printed):
            return f"was ended by a signal tmux calls {printed}"
        case None:
            return "ended"


def _holding(processes: Processes, process: Process | None, folder: Path) -> tuple[FirstScreen | None, Path] | Unread:
    """The first screen Claude Code's state says the `claude` `process` runs in `folder` is held at, None for none, and
    the state that says so; or why that cannot be told. [LAW:one-source-of-truth] the state is the one that process runs
    on, by the environment it was started with: a tmux server already running gives a window its own, never hands'."""
    match None if process is None else processes.started_as(process):
        case StartedAs(environment=environment):
            pass
        case None:
            return Unread("the pane's process has ended")
        case Undescribed(call=call, errno=number):
            return Unread(
                f"the kernel would not say what the pane's process runs with ({call} refused it, errno {number})"
            )
    match state_file(environment, folder):
        case Unread() as unread:
            return unread
        case path:
            pass
    match first_screen(read(path, folder)):
        case Unread() as unread:
            return Unread(unreadable(path, unread))
        case screen:
            return screen, path


def _pane(socket: Path, pane: str) -> str:
    """[LAW:one-source-of-truth] A window's pane as a start names it: with the socket of its tmux server, as list_sessions
    names one, since a pane is found only on its own server (`tmux -S <socket> ... -t <pane>`)."""
    return f"tmux pane {pane} of the server at {socket}"


def _unjoined(folder: Path, where: str, holding: tuple[FirstScreen | None, Path] | Unread) -> str:
    """Why a `claude` still running in the pane `where` names has not joined: the first screen Claude Code holds it at,
    where its state says so, and never what its pane shows."""
    waited = f"`claude` in {folder} has not joined hands in {JOIN_SECONDS:.0f} seconds"
    still = f"{waited}, and is still running in {where}"
    match holding:
        case Unread(reason=reason):
            return f"{still}; {untold(reason)}"
        case (None, _):
            return still
        case (screen, path):
            return f"{waited}: {held_at(screen, folder, path)}, in {where}"


async def _table(processes: Processes) -> dict[int, Process]:
    match await table_of(processes):
        case TableRefused(reason=reason):
            raise NotStarted(f"which session is the one started could not be told: {reason}")
        case table:
            return table
