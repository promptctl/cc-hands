"""The sessions a listener was offered, and the one their follow-up refers to."""

import asyncio
import re
from collections import Counter
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field, replace
from typing import Literal

from hands.core.place import ClientCall, ReplyTo
from hands.core.session import DraftName, Known, Session, SessionId
from hands.core.spoken import spoken, spoken_count
from hands.sessions.codex import is_chat
from hands.sessions.hostregistry import HostView
from hands.sessions.hostreport import HostName, HostSession, host_session
from hands.sessions.overview import Overview, ReadDetail, ReadHosts, Row, SessionRef, overview, session_ref
from hands.sessions.payload import Rejected
from hands.sessions.registry import Listing, Sessions
from hands.voice.tool import Body, Result, Tool, read_back, tool

Which = Literal["selected", "listed", "waiting", "last_seen_waiting"]


@dataclass
class FirstRead:
    """All references to one offered name share the identity learned from its first answer."""

    membership: tuple[str, str] | None = None

    def observe(self, detail: Result) -> Result:
        hub, host = detail.get("membership"), detail.get("host_membership")
        if self.membership is None and isinstance(hub, str) and isinstance(host, str):
            self.membership = hub, host
        return detail


@dataclass(frozen=True)
class Choice:
    row: Row
    label: str
    session: HostSession
    position: int
    first: FirstRead = field(default_factory=FirstRead)

    @property
    def project(self) -> str:
        return self.session.cwd.name

    @property
    def work(self) -> str:
        return self.session.name or ""

    def names(self) -> set[str]:
        aliases = {as_heard(text) for text in (self.label, self.row["label"], self.project, self.work) if text}
        if is_chat(self.session.id):
            aliases.update(as_heard(text) for text in (self.work.removeprefix("Codex, "), f"Codex {self.project}"))
        number = f"choice {self.position}"
        if self.label.startswith(f"{number}, "):
            aliases.add(number)
        return aliases

    def current(self, hosts: tuple[HostView, ...]) -> bool:
        ref = self.row["ref"]
        return any(
            item.membership == self.row["membership"] and self.session.same_choice(item.session)
            for host in hosts
            if host.host == ref["host"]
            for item in host.sessions
        )

    def matches_local(self, listing: Listing[Known] | None) -> bool:
        """A local restart or rename may not have reached the host report yet."""
        return (
            listing is not None
            and isinstance(listing.session, Session)
            and self.session.same_choice(host_session(listing.session, listing.name))
        )

    def matches(self, which: Which, name: str, host: str) -> bool:
        if which != "listed" and (not self.row["waiting"] or self.row["stale"] != (which == "last_seen_waiting")):
            return False
        return (not host or as_heard(self.row["ref"]["host"]) == host) and (not name or name in self.names())


_NUMBERS = {"zero": "0", **{spoken_count(i): str(i) for i in range(1, 13)}}


def as_heard(words: str) -> str:
    """Use the words that survive playback and transcription, including numbered qualifiers."""
    tokens = re.sub(r"[\W_]+", " ", spoken(words).text.casefold()).split()
    return " ".join(_NUMBERS.get(word, word) for word in tokens)


def _short(label: str) -> str:
    # Generated work names are already short. A folder or a manual title can be a sentence.
    return " ".join(spoken(label).text.split()[:6])[:60].rstrip(" ,")


def _spoken_choices(choices: tuple[Choice, ...]) -> tuple[Choice, ...]:
    """Assign the labels this presentation will both speak and accept on the next turn."""
    # [LAW:one-source-of-truth] a session's title can also be another project's name.
    # Reserve every phrase the resolver accepts before offering any as an unambiguous answer.
    choices = tuple(replace(c, label=_short(c.row["label"])) for c in choices)
    counts = Counter(alias for choice in choices for alias in choice.names())
    occupied = set(counts)
    presented: list[Choice] = []
    for choice in choices:
        label = choice.label
        if not as_heard(label) or counts[as_heard(label)] > 1:
            label = f"choice {choice.position}, {label or choice.row['ref']['host']}"
            while as_heard(label) in occupied:
                label = f"choice {choice.position}, {label}"
            occupied.add(as_heard(label))
        presented.append(replace(choice, label=label))
    return tuple(presented)


@dataclass(frozen=True)
class Picked:
    ref: SessionRef
    choice: Choice | None
    first: FirstRead

    @property
    def observed(self) -> tuple[str, str] | None:
        return self.first.membership

    def accepts(self, detail: Result, hosts: tuple[HostView, ...]) -> bool:
        if detail.get("kind") in ("gone", "absent"):
            return False
        if self.choice is not None and not self.choice.current(hosts):
            return False
        # A legacy listing may omit the generation, but after a read we know both
        # the continuous appearance at the hub and the membership on the host.
        generation = self.choice.session.generation if self.choice else None
        if self.observed:
            membership, generation = self.observed
            if detail.get("membership") != membership:
                return False
        if generation is not None and detail.get("kind") in ("standing", "dialog", "update"):
            return detail.get("host_membership") == generation
        return True


@dataclass
class DraftChoice:
    name: DraftName
    number: int
    heard: bool = False


class Selection:
    def __init__(self, on_readback: Callable[[Callable[[], None]], None], *, application: bool = False) -> None:
        self._on_readback = on_readback
        self._application = application
        self._issued = self._overview_at = self._clarification_at = 0
        self._offered: tuple[Choice, ...] = ()
        self._clarifying: tuple[Choice, ...] = ()
        self._selected: Picked | None = None
        self.last_draft: DraftName | None = None
        self._drafts: dict[DraftName, DraftChoice] = {}
        self._last_number = 0

    def number_drafts(self, names: list[DraftName], active: list[DraftName]) -> list[DraftChoice]:
        """Numbers survive interrupted clarifications, repeats and edits. A new dictation gets a new name object."""
        self._drafts = {name: self._drafts[name] for name in active if name in self._drafts}
        choices: list[DraftChoice] = []
        for name in names:
            if name not in self._drafts:
                self._last_number += 1
                self._drafts[name] = DraftChoice(name, self._last_number)
            choices.append(self._drafts[name])

        def remember() -> None:
            for choice in choices:
                choice.heard = True

        self._on_readback(remember)
        return choices

    def draft_number(self, name: DraftName) -> int | None:
        choice = self._drafts.get(name)
        return choice.number if choice and choice.heard else None

    def offered(self, host: HostName, session: SessionId) -> Choice | None:
        ref = SessionRef(host=host, session_id=session)
        return next((c for c in self._offered if c.row["ref"] == ref), None)

    @property
    def chosen(self) -> Picked | None:
        return None if self._clarifying else self._selected

    def present(
        self, shown: Overview, hosts: tuple[HostView, ...], include_quiet: bool, *, desktop_only: bool = False
    ) -> Result:
        sessions = {(host.host, item.session.id): item.session for host in hosts for item in host.sessions}
        choices: list[Choice] = []
        words: list[str] = []
        for position, row in enumerate(shown["sessions"], start=1):
            ref = row["ref"]
            session = sessions[ref["host"], ref["session_id"]]
            choices.append(Choice(row, row["label"], session, position))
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
            if include_quiet and desktop_only:
                words.append("No Codex chats are open. Open a chat in Codex Desktop and ask again.")
            elif include_quiet:
                words.append("No sessions are open.")
                if self._application:
                    words.append("Open Claude Code in Hands Settings for the command to run in your project.")
                else:
                    words.append("Open a new terminal in your project and run Claude.")
                words.append("Review any folder trust prompt in that terminal.")
            else:
                words.append("No sessions are known to be waiting.")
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
        # Each selection is a new decision for action confirmation. A repeated
        # name still refers to the same session, even after visiting another one.
        self._selected = Picked(ref, choice, choice.first if choice is not None else FirstRead())
        return self._selected

    def changed(self, hosts: tuple[HostView, ...]) -> Result:
        """Retire a stale reference. The new choices become usable only once heard."""
        self._selected = None
        # A newer inventory can have played during this read. Only playback can
        # replace its ordinals. Every pick is checked against live membership.
        self._clarification_at = self._next()
        self._clarifying = ()
        shown = self.present(overview(hosts, include_quiet=True), hosts, True)
        return {**shown, "kind": "absent", "says": f"That session changed or closed. {shown['says']}"}

    def choose(self, which: Which, name: str, host: str, position: int, hosts: tuple[HostView, ...]) -> Picked | Result:
        if self._clarifying and any(not c.current(hosts) for c in self._clarifying):
            return self.changed(hosts)
        if which == "selected":
            if name or host or position:
                return {"error": "Use listed to choose by name, host or position."}
            if self._clarifying:
                return self._question(self._clarifying)
            if self._selected and self._selected.choice and not self._selected.choice.current(hosts):
                return self.changed(hosts)
            return self._selected or {"error": "No session has been selected in this conversation."}
        if (name and not as_heard(name)) or (host and not as_heard(host)):
            return {"error": "Please repeat the project or session name."}
        name, host = as_heard(name), as_heard(host)
        available = self._clarifying or self._offered
        choices = tuple(c for c in available if c.matches(which, name, host))
        if not choices and self._clarifying and (name or host or which != "listed"):
            choices = tuple(c for c in self._offered if c.matches(which, name, host))
        if not choices and name:
            # A fragment may invite clarification, but it never silently picks a session.
            fragments = tuple(
                c
                for c in available
                if c.matches(which, "", host) and any(f" {name} " in f" {alias} " for alias in c.names())
            )
            if len(fragments) > 1:
                choices = fragments
        if position:
            if self._clarifying and len(self._clarifying) > 3:
                choices = tuple(c for c in choices if c.position == position)
            else:
                choices = choices[position - 1 : position] if 0 < position <= len(choices) else ()
        if not choices:
            if self._clarifying:
                return self._question(self._clarifying)
            return {"error": "No session matches that reference in this conversation’s overview."}
        if any(not c.current(hosts) for c in choices):
            return self.changed(hosts)
        if len(choices) > 1:
            self._selected = None
            return self._question(choices)
        return self.select(choices[0].row["ref"], choices[0])

    def destination(self, name: str, hosts: tuple[HostView, ...]) -> Choice | Result:
        """Resolve a name from the spoken inventory without changing the follow-up selection."""
        heard = as_heard(name)
        matches = tuple(c for c in self._offered if heard and c.matches("listed", heard, ""))
        if not matches:
            return {"error": "No session matches that name in this conversation’s overview."}
        if any(not c.current(hosts) for c in matches):
            return self.changed(hosts)
        if len(matches) > 1:
            return self._ask(matches)
        return matches[0]

    def _question(self, choices: tuple[Choice, ...]) -> Result:
        # [LAW:one-source-of-truth] A clarification repeats labels from the list. Renumbering
        # a subset would let the same spoken name refer to two different sessions.
        version = self._next()

        def remember() -> None:
            if version > self._clarification_at:
                self._clarification_at = version
                self._clarifying = choices

        self._on_readback(remember)
        return self._ask(choices)

    @staticmethod
    def _ask(choices: tuple[Choice, ...]) -> Result:
        if len(choices) > 3:
            question = (
                f"{len(choices)} sessions match. Which host, work name, or number from the overview did you mean?"
            )
        else:
            question = "Which session, " + ", or ".join(choice.label for choice in choices) + "?"
        return read_back(question, "which session the user meant")


async def local_choice(
    session: str, sessions: Sessions, local_host: HostName, hosts: ReadHosts, selection: Selection | None
) -> Choice | Result | None:
    """A listed local project, a clarification or refusal, or an ID straight from the local briefing."""
    if selection is None:
        return None
    # [LAW:single-enforcer] Drafts and watches bind to the same name the listener heard.
    snapshot = hosts()
    id = SessionId(session)
    listing = sessions.listing(id)
    if listing is not None or id in sessions.chats:
        choice = selection.offered(local_host, id)
        if choice is None:
            return None
    else:
        choice = selection.destination(session, snapshot)
        if not isinstance(choice, Choice):
            return choice
        if choice.row["ref"]["host"] != local_host:
            return {"error": "That session is on another host. Choose a local session."}
    chat = sessions.chats.get(choice.session.id)
    if chat is None:
        await sessions.refresh_title(choice.session.id)
        listing = sessions.listing(choice.session.id)
    same = choice.session.same_choice(chat.report()) if chat else choice.matches_local(listing)
    if not choice.current(hosts()) or not same:
        return {"error": "That session changed or closed. Ask for the current list."}
    return choice


class ConversationSelections:
    """The desk and the live call own separate selections. The existing call lifetime releases its state."""

    def __init__(
        self,
        destination: Callable[[], ReplyTo | None],
        when_gone: Callable[[ClientCall], asyncio.Future[None]],
        on_readback: Callable[[Callable[[], None]], None],
        *,
        application: bool = False,
    ) -> None:
        self._destination = destination
        self._when_gone = when_gone
        self._on_readback = on_readback
        self._application = application
        self._desk = Selection(on_readback, application=application)
        self._typed = Selection(on_readback, application=application)
        self._remote: tuple[asyncio.Future[None], Selection] | None = None

    def current(self) -> Selection | None:
        return self.for_destination(self._destination())

    def for_destination(self, destination: ReplyTo | None) -> Selection | None:
        if destination == "desk":
            return self._desk
        if destination == "conversation":
            return self._typed
        if not isinstance(destination, ClientCall):
            return None
        gone = self._when_gone(destination)
        if gone.done():
            return None
        if self._remote is None or self._remote[0] is not gone:
            self._remote = gone, Selection(self._on_readback, application=self._application)
            gone.add_done_callback(self._departed)
        return self._remote[1]

    def _departed(self, gone: asyncio.Future[None]) -> None:
        if self._remote is not None and self._remote[0] is gone:
            self._remote = None


def session_overview_tool(hosts: ReadHosts, current: Callable[[], Selection | None]) -> Tool[Result]:
    async def session_overview(
        include_quiet: bool = False, agent: Literal["all", "codex", "claude"] = "all"
    ) -> Result:
        """List open sessions by their spoken names. For “Which sessions are open?” set include_quiet to true.
        For “What needs my attention?” leave it false. Hands speaks this list. Use follow_session for the next question.

        Lead with the sessions waiting now. For an offline host say when it was last heard from, and qualify any
        waiting session there as last seen waiting. Give a short count of other sessions. Keep the host and session ID together; a remote ID alone cannot address a local tool.

        Args:
            include_quiet: Include all sessions for an inventory such as “what is running?”.
            agent: Restrict the list if the speaker asks specifically for Codex Desktop or Claude Code.
        """
        snapshot = hosts()
        if agent != "all":
            snapshot = tuple(
                replace(host, sessions=tuple(
                    item for item in host.sessions if is_chat(item.session.id) == (agent == "codex")
                )) for host in snapshot
            )
        shown = overview(snapshot, include_quiet=include_quiet)
        selection = current()
        return shown if selection is None else selection.present(
            shown, snapshot, include_quiet, desktop_only=agent == "codex"
        )

    body: Body[Result] = session_overview
    return tool(body)


CompletedQuestion = Literal["answer", "tests"]
ReadCompleted = Callable[[Choice, CompletedQuestion, str], Awaitable[Result | None]]


def follow_session_tool(
    read: ReadDetail, current: Callable[[], Selection | None], hosts: ReadHosts, completed: ReadCompleted | None = None
) -> Tool[Result]:
    async def follow_session(
        which: Which,
        name: str = "",
        host: str = "",
        position: int = 0,
        question: Literal["current", "answer", "tests"] = "current",
        answer_id: str = "",
    ) -> Result:
        """Read a session from the spoken list without moving working focus. Give only the speaker's qualifiers.
        For a clarification use the user's answer. When the session changed, Hands speaks the current choices.
        Wait for the user to choose again. A list or question read aloud by Hands needs no additional words.

        Args:
            which: selected for “there” or “that session”, waiting for a current wait, last_seen_waiting for an offline wait, listed for a choice from the list or clarification.
            name: Project, work name or spoken label, including “choice two” when given.
            host: Host named by the user.
            position: Spoken ordinal such as “the second one” in the last list or question.
            question: current for standing or a pending decision, answer for the last completed local turn, tests for its test results.
            answer_id: For more detail about an answer, copy the answer_id it returned.
        """
        selection = current()
        if selection is None:
            return {"error": "This request has no active desk or call conversation."}
        snapshot = hosts()
        picked = selection.choose(which, name, host, position, snapshot)
        if not isinstance(picked, Picked):
            return picked
        offered = picked.choice
        if question != "current":
            if not completed or not offered:
                return {"error": "Completed answers are available for local sessions in the spoken list."}
            result = await completed(offered, question, answer_id)
            if result is None:
                return selection.changed(snapshot)
            return {**result, "ref": picked.ref, "project": offered.project, "label": offered.label}
        detail = await read(picked.ref)
        now = hosts()
        if not picked.accepts(detail, now):
            if selection.chosen is not picked:
                return {"kind": "absent", "error": "The previous session is no longer available."}
            return selection.changed(now)
        if offered is not None:
            detail = {**detail, "project": offered.project, "label": offered.label}
        return picked.first.observe(detail)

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
            return picked.first.observe(await read(ref))
        return await read(ref)

    body: Body[Result] = session_detail
    return tool(body)
