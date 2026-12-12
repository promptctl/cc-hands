"""The sessions a listener was offered, and the one their follow-up refers to."""

import asyncio
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Literal

from hands.core.place import ClientCall, ReplyTo
from hands.core.spoken import spoken
from hands.sessions.hostregistry import HostView
from hands.sessions.overview import Overview, ReadDetail, ReadHosts, Row, SessionRef, overview, session_ref
from hands.sessions.payload import Rejected
from hands.voice.tool import Body, Result, Tool, read_back, tool

Which = Literal["selected", "listed", "waiting", "last_seen_waiting"]


@dataclass(frozen=True)
class Choice:
    row: Row
    label: str
    project: str
    work: str
    position: int

    def matches(self, which: Which, name: str, host: str) -> bool:
        if which != "listed" and (not self.row["waiting"] or self.row["stale"] != (which == "last_seen_waiting")):
            return False
        return (not host or _as_heard(self.row["ref"]["host"]) == host) and (
            not name
            or name
            in (_as_heard(self.label), _as_heard(self.row["label"]), _as_heard(self.project), _as_heard(self.work))
        )


def _as_heard(words: str) -> str:
    return " ".join(spoken(words).text.casefold().split())


def _spoken_choices(choices: tuple[Choice, ...]) -> tuple[Choice, ...]:
    """Assign the labels this presentation will both speak and accept on the next turn."""
    labels = [spoken(choice.row["label"]).text for choice in choices]
    counts = Counter(_as_heard(label) for label in labels)
    occupied = set(counts)
    presented: list[Choice] = []
    for position, (choice, label) in enumerate(zip(choices, labels, strict=True), start=1):
        if not label or counts[_as_heard(label)] > 1:
            label = f"choice {position}, {label or choice.row['ref']['host']}"
            while _as_heard(label) in occupied:
                label = f"choice {position}, {label}"
            occupied.add(_as_heard(label))
        presented.append(replace(choice, label=label))
    return tuple(presented)


@dataclass(frozen=True)
class Picked:
    ref: SessionRef
    choice: Choice | None = None
    observed: tuple[str, str] | None = None


class Selection:
    def __init__(self, on_readback: Callable[[Callable[[], None]], None]) -> None:
        self._on_readback = on_readback
        self._issued = self._overview_at = self._clarification_at = 0
        self._offered: tuple[Choice, ...] = ()
        self._clarifying: tuple[Choice, ...] = ()
        self._selected: Picked | None = None

    @property
    def chosen(self) -> Picked | None:
        return None if self._clarifying else self._selected

    def present(self, shown: Overview, hosts: tuple[HostView, ...], include_quiet: bool) -> Result:
        sessions = {(host.host, item.session.id): item.session for host in hosts for item in host.sessions}
        choices: list[Choice] = []
        words: list[str] = []
        for position, row in enumerate(shown["sessions"], start=1):
            ref = row["ref"]
            session = sessions[ref["host"], ref["session_id"]]
            choices.append(Choice(row, row["label"], session.cwd.name, session.name or "", position))
        offered = _spoken_choices(tuple(choices))
        for choice in offered:
            row = choice.row
            state = row["state"]
            if row["stale"]:
                state = f"last seen {state} at {row['observed_at']}"
            words.append(f"{choice.label}, {state}.")

        version = self._next()

        def remember() -> None:
            if version > self._overview_at:
                self._offered = offered
                self._overview_at = version
            if version > self._clarification_at:
                self._clarifying = ()
                self._clarification_at = version

        self._on_readback(remember)
        if not words:
            words.append("No sessions are listed." if include_quiet else "No sessions are known to be waiting.")
        if not include_quiet and (other := shown["other_sessions"]):
            words.append(f"{other} other {'session' if other == 1 else 'sessions'}.")
        for offline in shown["offline"]:
            last = offline["last_heard"]
            words.append(f"{offline['host']} is offline. " + (f"Last heard at {last}." if last else "No report yet."))
        return {**shown, **read_back(" ".join(words), "the session overview")}

    def _next(self) -> int:
        self._issued += 1
        return self._issued

    def select(self, ref: SessionRef, choice: Choice | None = None) -> Picked:
        self._clarification_at = self._next()
        self._clarifying = ()
        self._selected = Picked(ref, choice)
        return self._selected

    def observed(self, picked: Picked, detail: Result) -> Result:
        membership, generation = detail.get("membership"), detail.get("host_membership")
        if (
            self._selected is picked
            and picked.observed is None
            and isinstance(membership, str)
            and isinstance(generation, str)
            and (picked.choice is None or picked.choice.row["membership"] == membership)
        ):
            # A view can follow an id across a restart. A selection used to write stays bound to its first read.
            self._selected = replace(picked, observed=(membership, generation))
        return detail

    def choose(self, which: Which, name: str, host: str, position: int) -> Picked | Result:
        if which == "selected":
            if name or host or position:
                return {"error": "Use listed to choose by name, host or position."}
            if self._clarifying:
                return self._question(self._clarifying)
            return self._selected or {"error": "No session has been selected in this conversation."}
        name, host = _as_heard(name), _as_heard(host)
        choices = tuple(c for c in (self._clarifying or self._offered) if c.matches(which, name, host))
        if not choices and self._clarifying and (name or host or which != "listed"):
            choices = tuple(c for c in self._offered if c.matches(which, name, host))
        if position:
            if self._clarifying and len(self._clarifying) > 3:
                choices = tuple(c for c in choices if c.position == position)
            else:
                choices = choices[position - 1 : position] if 0 < position <= len(choices) else ()
        if not choices:
            if self._clarifying:
                return self._question(self._clarifying)
            return {"error": "No session matches that reference in this conversation’s overview."}
        if len(choices) > 1:
            self._selected = None
            return self._question(choices)
        return self.select(choices[0].row["ref"], choices[0])

    def _question(self, choices: tuple[Choice, ...]) -> Result:
        if len(choices) <= 3:
            choices = _spoken_choices(choices)
        version = self._next()

        def remember() -> None:
            if version > self._clarification_at:
                self._clarification_at = version
                self._clarifying = choices

        self._on_readback(remember)
        if len(choices) > 3:
            question = (
                f"{len(choices)} sessions match. Which host, work name, or number from the overview did you mean?"
            )
        else:
            question = "Which session, " + ", or ".join(choice.label for choice in choices) + "?"
        return read_back(question, "which session the user meant")


class ConversationSelections:
    """The desk and the live call own separate selections. The existing call lifetime releases its state."""

    def __init__(
        self,
        destination: Callable[[], ReplyTo | None],
        when_gone: Callable[[ClientCall], asyncio.Future[None]],
        on_readback: Callable[[Callable[[], None]], None],
    ) -> None:
        self._destination = destination
        self._when_gone = when_gone
        self._on_readback = on_readback
        self._desk = Selection(on_readback)
        self._remote: tuple[asyncio.Future[None], Selection] | None = None

    def current(self) -> Selection | None:
        return self.for_destination(self._destination())

    def for_destination(self, destination: ReplyTo | None) -> Selection | None:
        if destination == "desk":
            return self._desk
        if not isinstance(destination, ClientCall):
            return None
        gone = self._when_gone(destination)
        if gone.done():
            return None
        if self._remote is None or self._remote[0] is not gone:
            self._remote = gone, Selection(self._on_readback)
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
            return selection.observed(choice, await read(choice.ref))
        return choice

    body: Body[Result] = follow_session
    return tool(body)


def session_detail_tool(read: ReadDetail, current: Callable[[], Selection | None] = lambda: None) -> Tool[Result]:
    async def session_detail(host: str, session_id: str) -> Result:
        """Read the selected session's pending question or latest update from its owning host.
        Use only when the caller explicitly supplies both the host and session ID. Use follow_session for spoken references. A stale standing includes its observation time.
        This leaves the current session focus in place.
        """
        try:
            ref = session_ref(host, session_id)
        except Rejected as error:
            return {"error": str(error)}
        if (selection := current()) is not None:
            picked = selection.select(ref)
            return selection.observed(picked, await read(ref))
        return await read(ref)

    body: Body[Result] = session_detail
    return tool(body)
