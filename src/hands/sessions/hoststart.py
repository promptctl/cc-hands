"""Resolve a launch on the machine that owns the directory and opens the terminal."""

import json
import stat
from collections.abc import Awaitable, Callable, Coroutine, Iterable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

from hands.clock import Clock
from hands.core.session import Membership
from hands.sessions.audit import Record
from hands.sessions.home import Home
from hands.sessions.hostaction import sequence
from hands.sessions.hostreport import HostName
from hands.sessions.payload import Payload, Rejected
from hands.sessions.processes import Processes
from hands.sessions.startsession import NotStarted, OpenUncertain, Started, WindowUnjoined, project_folder, start
from hands.sessions.terminals import Terminals
from hands.threads import off_loop


@dataclass(frozen=True)
class Project:
    path: str
    device: int
    inode: int


@dataclass(frozen=True)
class NoStart:
    reason: str


@dataclass(frozen=True)
class PossibleStart:
    reason: str


@dataclass(frozen=True)
class OpenWindow:
    reason: str
    tmux_session: str
    pane: str


type Resolution = Project | NoStart
type Result = Started | OpenWindow | PossibleStart | NoStart


def resolve(project: str, members: Iterable[Membership]) -> Resolution:
    """An absolute/home-relative path works on an empty host. A name refers to a directory this host knows."""
    folder = Path(project)
    if not project or "\x00" in project:
        return NoStart("Give a project name or a path on this host.")
    if not folder.is_absolute() and not project.startswith("~"):
        matches = {member.cwd for member in members if member.cwd.name == project}
        if not matches:
            return NoStart(f"No active project on this host is known as {project}. Give its full path on this host.")
        if len(matches) > 1:
            return NoStart(f"Several projects here are named {project}. Give the full path on this host.")
        folder = matches.pop()
    try:
        path = project_folder(folder)
        info = path.stat()
    except (NotStarted, OSError, RuntimeError, ValueError) as error:
        return NoStart(str(error))
    if not stat.S_ISDIR(info.st_mode):
        return NoStart(f"{path} is no longer a directory.")
    return Project(str(path), info.st_dev, info.st_ino)


class Starter:
    def __init__(
        self,
        members: Callable[[], Iterable[Membership]],
        launch: Callable[[Path, str | None], Awaitable[Started]],
    ) -> None:
        self._members = members
        self._launch = launch

    def resolve(self, name: str) -> Awaitable[Resolution]:
        members = tuple(self._members())
        return off_loop(lambda: resolve(name, members), "resolving the host project")

    def start(self, project: Project, model: str | None) -> Awaitable[Result]:
        async def launch() -> Result:
            current = await off_loop(lambda: resolve(project.path, ()), "checking the confirmed project")
            if current != project:
                return NoStart("The project directory changed since it was confirmed. Select it again.")
            try:
                return await self._launch(Path(project.path), model)
            except OpenUncertain as error:
                return PossibleStart(str(error))
            except WindowUnjoined as error:
                return OpenWindow(str(error), error.tmux_session, error.pane)
            except NotStarted as error:
                return NoStart(str(error))

        return launch()


def on_host(
    home: Home,
    clock: Clock,
    terminals: Terminals,
    processes: Processes,
    record: Record,
    environment: Mapping[str, str],
    members: Callable[[], Iterable[Membership]],
) -> Starter:
    def launch(path: Path, model: str | None) -> Coroutine[object, object, Started]:
        return start(home, clock, terminals, processes, record, path, model, environment, members)

    return Starter(members, launch)


@dataclass(frozen=True)
class OpenProject:
    project: Project
    model: str | None


@dataclass(frozen=True)
class Request:
    connection: str
    number: int
    operation: str | OpenProject

    def frame(self) -> str:
        fields: dict[str, object] = {"connection": self.connection, "number": self.number}
        match self.operation:
            case str() as name:
                fields.update(kind="resolve_project", name=name)
            case OpenProject(project=project, model=model):
                fields.update(kind="start_project", project=asdict(project), model=model)
        return json.dumps(fields)

    @classmethod
    def parse(cls, fields: Payload) -> "Request":
        scope, number = sequence(fields)
        match fields.text("kind"):
            case "resolve_project":
                return cls(scope, number, fields.text("name"))
            case "start_project":
                return cls(scope, number, OpenProject(_project(fields), fields.optional_text("model")))
            case kind:
                raise Rejected(f"unknown host launch operation {kind!r}")

    async def perform(self, starter: Starter | None) -> Resolution | Result:
        if starter is None:
            return NoStart("This host does not launch sessions.")
        match self.operation:
            case str() as name:
                return await starter.resolve(name)
            case OpenProject(project=project, model=model):
                return await starter.start(project, model)

    def answer(self, result: Resolution | Result) -> str:
        reply: dict[str, object] = {"kind": "project_receipt", "connection": self.connection, "number": self.number}
        match result:
            case Project():
                reply.update(status="resolved", project=asdict(result))
            case Started():
                reply.update(
                    status="joined", session_id=result.session, pane=result.pane, tmux_session=result.tmux_session
                )
            case OpenWindow():
                reply.update(status="opened", **asdict(result))
            case NoStart():
                reply.update(status="refused", reason=result.reason)
            case PossibleStart():
                reply.update(status="uncertain", reason=result.reason)
        return json.dumps(reply)


def _project(fields: Payload) -> Project:
    target = Payload(fields.mapping("project"))
    path, device, inode = target.text("path"), target.integer("device"), target.integer("inode")
    if not Path(path).is_absolute() or "\x00" in path or min(device, inode) < 0:
        raise Rejected("A resolved project needs an absolute path and its directory identity.")
    return Project(path, device, inode)


def receipt(fields: Payload) -> Resolution | Result:
    match fields.text("status"):
        case "resolved":
            return _project(fields)
        case "joined":
            return Started(fields.session_id(), fields.text("tmux_session"), fields.text("pane"))
        case "opened":
            return OpenWindow(fields.text("reason"), fields.text("tmux_session"), fields.text("pane"))
        case "uncertain":
            return PossibleStart(fields.text("reason"))
        case "refused":
            return NoStart(fields.text("reason"))
        case kind:
            raise Rejected(f"unknown project receipt {kind!r}")


@dataclass(frozen=True)
class Target:
    host: HostName
    epoch: int
    scope: str
    project: Project


class StartsProjects(Protocol):
    def resolve_at(self, host: HostName, name: str) -> Awaitable[Target | NoStart]: ...
    def start_at(self, target: Target, model: str | None) -> Awaitable[Result]: ...
