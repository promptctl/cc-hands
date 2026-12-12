"""The sessions a listener was offered, and the one their follow-up refers to."""

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from hands.core.place import ClientCall, ReplyTo
from hands.sessions.hostregistry import HostView
from hands.sessions.overview import Overview, ReadDetail, ReadHosts, Row, SessionRef, overview
from hands.voice.tool import Body, Result, Tool, read_back, tool

Which = Literal["selected", "listed", "waiting", "last_seen_waiting"]


@dataclass(frozen=True)
class Choice:
    row: Row
    project: str
    work: str

    def matches(self, name: str, host: str) -> bool:
        return (not host or self.row["ref"]["host"].casefold() == host) and (
            not name or name in (self.row["label"].casefold(), self.project.casefold(), self.work.casefold())
        )


@dataclass(frozen=True)
class Picked:
    ref: SessionRef


class Selection:
    def __init__(self) -> None:
        self._offered: tuple[Choice, ...] = ()
        self._clarifying: tuple[Choice, ...] = ()
        self._selected: Picked | None = None

    def present(self, shown: Overview, hosts: tuple[HostView, ...], include_quiet: bool) -> Result:
        sessions = {(host.host, item.session.id): item.session for host in hosts for item in host.sessions}
        choices: list[Choice] = []
        words: list[str] = []
        for row in shown["sessions"]:
            ref = row["ref"]
            session = sessions[ref["host"], ref["session_id"]]
            choices.append(Choice(row, session.cwd.name, session.name or ""))
            state = row["state"]
            if row["stale"]:
                state = f"last seen {state} at {row['observed_at']}"
            words.append(f"{row['label']}, {state}.")
        self._offered = tuple(choices)
        self._clarifying = ()
        if not words:
            words.append("No sessions are listed." if include_quiet else "No sessions are known to be waiting.")
        if not include_quiet and (other := shown["other_sessions"]):
            words.append(f"{other} other {'session' if other == 1 else 'sessions'}.")
        for offline in shown["offline"]:
            last = offline["last_heard"]
            words.append(f"{offline['host']} is offline. " + (f"Last heard at {last}." if last else "No report yet."))
        return {**shown, **read_back(" ".join(words), "the session overview")}

    def choose(self, which: Which, name: str, host: str, position: int) -> Picked | Result:
        if which == "selected":
            if name or host or position:
                return {"error": "Use listed to choose by name, host or position."}
            if self._clarifying:
                return self._question()
            return self._selected or {"error": "No session has been selected in this conversation."}
        choices = self._clarifying or self._offered
        if which != "listed":
            choices = tuple(c for c in choices if c.row["waiting"] and c.row["stale"] == (which == "last_seen_waiting"))
        name, host = name.strip().casefold(), host.strip().casefold()
        choices = tuple(c for c in choices if c.matches(name, host))
        if position:
            choices = choices[position - 1 : position] if 0 < position <= len(choices) else ()
        if not choices:
            if self._clarifying:
                return self._question()
            return {"error": "No session matches that reference in this conversation’s overview."}
        if len(choices) > 1:
            self._clarifying = choices
            return self._question()
        self._clarifying = ()
        self._selected = Picked(choices[0].row["ref"])
        return self._selected

    def _question(self) -> Result:
        labels = [c.row["label"] for c in self._clarifying]
        return read_back("Which session, " + ", or ".join(labels) + "?", "which session the user meant")


class ConversationSelections:
    """The desk and the live call own separate selections. The existing call lifetime releases its state."""

    def __init__(
        self, destination: Callable[[], ReplyTo | None], when_gone: Callable[[ClientCall], asyncio.Future[None]]
    ) -> None:
        self._destination = destination
        self._when_gone = when_gone
        self._desk = Selection()
        self._remote: tuple[asyncio.Future[None], Selection] | None = None

    def current(self) -> Selection | None:
        destination = self._destination()
        if destination == "desk":
            return self._desk
        if not isinstance(destination, ClientCall):
            return None
        gone = self._when_gone(destination)
        if gone.done():
            return None
        if self._remote is None or self._remote[0] is not gone:
            self._remote = gone, Selection()
            gone.add_done_callback(self._departed)
        return self._remote[1]

    def _departed(self, gone: asyncio.Future[None]) -> None:
        if self._remote is not None and self._remote[0] is gone:
            self._remote = None


def session_overview_tool(hosts: ReadHosts, current: Callable[[], Selection | None]) -> Tool[Result]:
    async def session_overview(include_quiet: bool = False) -> Result:
        """Find sessions waiting for the user on the hub and its enrolled hosts. Read this for an attention overview.

        Lead with the sessions waiting now. For an offline host say when it was last heard from, and qualify any
        waiting session there as last seen waiting. Give a short count of other sessions. Keep the host and session ID together; a remote ID alone cannot address a local tool.

        Args:
            include_quiet: Include all sessions for an inventory such as “what is running?”.
        """
        snapshot = hosts()
        shown = overview(snapshot, include_quiet=include_quiet)
        selection = current()
        return shown if selection is None else selection.present(shown, snapshot, include_quiet)

    body: Body[Result] = session_overview
    return tool(body)


def follow_session_tool(read: ReadDetail, current: Callable[[], Selection | None]) -> Tool[Result]:
    async def follow_session(which: Which, name: str = "", host: str = "", position: int = 0) -> Result:
        """Read the session the speaker referred to, or ask which they meant. Give only qualifiers the speaker supplied.
        For a clarification use the user's answer. A list or question read aloud by Hands needs no additional words.

        Args:
            which: selected for “there” or “that session”, waiting for a current wait, last_seen_waiting for an offline wait, listed for a choice from the list or clarification.
            name: Project, work name or spoken label named by the user.
            host: Host named by the user.
            position: One-based spoken ordinal, only when supplied by the user.
        """
        selection = current()
        if selection is None:
            return {"error": "This request has no active desk or call conversation."}
        choice = selection.choose(which, name, host, position)
        if isinstance(choice, Picked):
            return await read(choice.ref)
        return choice

    body: Body[Result] = follow_session
    return tool(body)
