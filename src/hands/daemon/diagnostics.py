"""Private results for the installed guide. No commands or spoken requests are submitted here."""

from dataclasses import dataclass
from pathlib import Path

from hands.core.session import identifier
from hands.core.tmux import NotInTmux
from hands.daemon import readiness, service
from hands.daemon.guidance import Page
from hands.sessions import codex, recall
from hands.sessions.home import Home
from hands.sessions.payload import Rejected
from hands.sessions.processes import Processes
from hands.sessions.terminals import InspectPrompt
from hands.sessions.transcript import session_name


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
        if not self.names:
            return "Connect a project"
        names = ", ".join(self.names)
        if len(names) > 72:
            return f"{len(self.names)} open sessions" if len(self.names) > 1 else "View open session"
        return names


def project_list(
    home: Home, processes: Processes, inspect: InspectPrompt, *,
    account: Path | None = None, shell: readiness.Search | None = None, history_gap: bool = False, keyboards: readiness.Keyboards | None = None,
) -> ProjectList:
    """Show open projects even before their first hook, with a prompt check only for joined sessions."""
    members, unreadable, found = readiness.projects(processes, home, shell)
    panes = readiness.project_keyboards(members, keyboards)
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
        result = readiness.prompt(member, inspect, panes.get(member.pid, NotInTmux()))
        status = f"Connected · {result.detail}" if isinstance(result, readiness.Ready) else f"Visible · {result.said}"
        if isinstance(result, readiness.Ready) and example is None:
            example = label
        lines.append(f"{label} · {status}")
    if unreadable:
        lines.append("Some session information couldn’t be read.")

    if found is not None:
        # [LAW:single-enforcer] The installed CLI and Settings use the same process and login matching.
        match found:
            case readiness.Unfindable(said=reason):
                lines.append(f"Couldn’t look for other open Claude Code projects. {reason}")
            case readiness.Unrecorded(sessions=open_sessions, unread=unread):
                for item in sorted(open_sessions, key=lambda session: (session.process.cwd, session.process.pid)):
                    finding = readiness.before_join(item)
                    next_step = f" {finding.fix}." if isinstance(finding, readiness.Missing) else ""
                    lines.append(f"{item.process.cwd} · Open, connection needed\n{finding.detail}{next_step}")
                if unread:
                    lines.append("Some open Claude Code projects couldn’t be checked.")
    if account is not None:
        try:
            for chat in codex.scan(processes, account):
                names.append(chat.label)
                if example is None:
                    example = chat.label
                lines.append(f"{chat.label} · Connected · {chat.state}")
        except codex.READ_ERRORS:
            lines.append("Couldn’t read open Codex chats. Reopen Codex Desktop and refresh projects.")
    empty = "No open projects found for this Claude Code login" if shell is not None else "No projects connected to Hands"
    return ProjectList(tuple(names), "\n\n".join(lines) or empty, example,
                       last_send(home.audit, history_gap))
