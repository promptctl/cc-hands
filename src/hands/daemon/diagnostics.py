"""Private results for the installed guide. No commands or spoken requests are submitted here."""

from dataclasses import dataclass
from pathlib import Path

from hands.core.session import identifier
from hands.daemon import readiness, service
from hands.sessions.payload import Rejected
from hands.sessions.transcript import session_name
from hands.daemon.guidance import Page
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


@dataclass(frozen=True)
class ProjectList:
    names: tuple[str, ...]
    detail: str
    example: str | None = None
    recent: str = ""

    @property
    def summary(self) -> str:
        return ", ".join(self.names) if self.names else self.detail


def project_list(home: Home, processes: Processes, inspect: InspectPrompt, *, history_gap: bool = False) -> ProjectList:
    """[LAW:one-source-of-truth] Only joined projects count. Inspect a prompt without sending anything."""
    members, unreadable = liveness.live(processes, home)
    lines: list[str] = []
    names: list[str] = []
    example = None
    for member in members:
        try:
            name = session_name(member.transcript)
        except (OSError, Rejected):
            name = None
        label = identifier(member.cwd, name) or str(member.cwd)
        names.append(label)
        result = readiness.prompt(member, inspect)
        status = "Ready for a draft" if isinstance(result, readiness.Ready) else f"Visible · {result.said}"
        if isinstance(result, readiness.Ready) and example is None:
            example = label
        lines.append(f"{label} · {status}")
    if unreadable:
        lines.append("Some session information couldn’t be read.")
    return ProjectList(tuple(names), "\n".join(lines) or "No connected projects open", example,
                       last_send(home.audit, history_gap))
