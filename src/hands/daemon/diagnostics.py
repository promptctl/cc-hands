"""Private results for the installed guide. No commands or spoken requests are submitted here."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from hands.daemon import discovery, readiness, service
from hands.daemon.guidance import STOP_VOICE, Page
from hands.sessions import liveness, recall
from hands.sessions.home import Home
from hands.sessions.processes import Processes
from hands.sessions.terminals import InspectPrompt


@dataclass(frozen=True, kw_only=True)
class Inspection(Page):
    """Listening can change on every poll. The check lasts only for the run it was opened on."""

    owner: service.Observed


def last_send(directory: Path, gap: bool) -> str:
    incomplete = "History incomplete. A missing send can’t be recovered by checking again."
    if gap:
        return incomplete
    try:
        history = recall.recall(directory, (), 1, kind="sent")
    except (OSError, ValueError):
        return incomplete
    if history.unreadable or history.unmatched_receipt:
        return incomplete
    if not history.moments:
        return "No send recorded. This doesn’t rule out a write."
    recent = history.moments[-1]
    return f"Last record at {recent.at.astimezone():%H:%M} · {recent.heading}"


def projects(
    owner: service.Observed, connection: discovery.Setup, processes: Processes,
    inspect_prompt: InspectPrompt, cancelled: Callable[[], bool], again: Callable[[], Page], repair: Callable[[], Page],
) -> Page:
    installed, search = readiness.app_plugin(
        connection.children, connection.login, connection.machine, connection.catalog,
    )
    home = connection.catalog.home
    sessions = readiness.app_sessions(processes, home, search, inspect_prompt, cancelled)
    issue = readiness.first_problem(sessions)
    detail = installed.said
    if isinstance(installed, readiness.Ready) or not isinstance(issue, readiness.Unknown):
        detail += f"\n\n{issue.step} · {issue.said}"
    if not cancelled():
        detail += f"\n\n{last_send(home.audit, owner.history_gap)}\nCheck the intended terminal before trying again. " \
            "Use hands recall in this app’s terminal for details."
    detail += f"\n\n{STOP_VOICE}"
    return Inspection(
        "Hands.app · Projects and sends", detail, "Check again", again,
        ("Stop voice and review setup", repair),
        owner=owner,
    )


@dataclass(frozen=True)
class ProjectList:
    names: tuple[str, ...]
    detail: str

    @property
    def summary(self) -> str:
        return ", ".join(self.names) if self.names else self.detail


def project_list(home: Home, processes: Processes, inspect: InspectPrompt) -> ProjectList:
    """[LAW:one-source-of-truth] Only joined projects count. Inspect a prompt without sending anything."""
    members, unreadable = liveness.live(processes, home)
    lines: list[str] = []
    for member in members:
        result = readiness.prompt(member, inspect)
        status = "Ready for a draft" if isinstance(result, readiness.Ready) else f"Visible · {result.said}"
        lines.append(f"{member.cwd.name} · {status}")
    if unreadable:
        lines.append("Some session information couldn’t be read.")
    return ProjectList(tuple(item.cwd.name for item in members), "\n".join(lines) or "No connected projects open")
