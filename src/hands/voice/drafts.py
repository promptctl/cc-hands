"""The listener reviews a draft by its destination, independently of current working focus."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Protocol, TypedDict

from hands.core.drafts import (
    AmendDraft,
    DiscardDraft,
    DraftAmended,
    DraftDiscarded,
    DraftOutcome,
    DraftRequest,
    DraftStaged,
    SendDraft,
    StageDraft,
)
from hands.core.reach import SessionEnded
from hands.core.session import DraftName, Known, PendingDraft, Resolution, Session, SessionId, Staged
from hands.sessions.hostreport import HostName, host_session
from hands.sessions.overview import ReadHosts
from hands.sessions.payload import Rejected, prompt_text
from hands.sessions.registry import Listing, Sessions
from hands.voice.readback import draft_reading, identifier, readback, spoken_name
from hands.voice.selection import Choice, Selection, as_heard
from hands.voice.tool import Body, Result, Tool, read_back, tool


class Drafts(Protocol):
    def draft(self, request: DraftRequest) -> Awaitable[DraftOutcome]: ...


class Resolved(TypedDict):
    heard: str
    meant: str


def parse_draft(text: str, resolutions: list[Resolved]) -> Staged:
    return Staged(
        prompt_text(text, "the draft text"),
        tuple(Resolution(heard=item["heard"], meant=item["meant"]) for item in resolutions),
    )


def corrected(before: Staged, original: str, text: str, resolutions: list[Resolved]) -> Staged:
    if not original:
        return parse_draft(text, resolutions)
    # [LAW:one-source-of-truth] Only the requested span is rewritten. A restriction
    # elsewhere in the prompt survives even when the correction never mentions it.
    start = before.text.find(original)
    if start < 0 or before.text.rfind(original) != start:
        raise Rejected(
            "Those words don't identify one place in the draft. Read it again and specify the exact passage."
        )
    left, right = before.text[:start], before.text[start + len(original) :]
    after = parse_draft(left + text + right, resolutions)
    kept = tuple(
        r
        for r in before.resolutions
        if r not in after.resolutions and (r.meant not in before.text or r.meant in left or r.meant in right)
    )
    return Staged(after.text, kept + after.resolutions)


@dataclass(frozen=True)
class Destination:
    id: SessionId
    name: DraftName


@dataclass(frozen=True)
class Review:
    id: SessionId
    pending: PendingDraft

    def matches(self, name: str) -> bool:
        return name in self.pending.name.aliases or name in (self.number, as_heard(self.qualified))

    @property
    def number(self) -> str:
        return f"draft {self.pending.name.number}"

    @property
    def qualified(self) -> str:
        return f"{self.number} for {self.pending.name.label}"


def draft_tools(
    sessions: Sessions,
    local_host: HostName,
    hosts: ReadHosts = tuple,
    current: Callable[[], Selection | None] = lambda: None,
) -> list[Tool[Result]]:
    drafts: Drafts = sessions

    def named(id: SessionId, label: str, aliases: set[str]) -> Destination:
        # A closed session drops out of the inventory. Its draft still needs a
        # stable spoken number when another project takes the same name.
        number = 1 + max((d.name.number for d in sessions.pending_drafts.values()), default=0)
        return Destination(id, DraftName(label, frozenset(aliases), number))

    def local(id: SessionId, listing: Listing[Known] | None) -> Destination:
        label = id if listing is None else identifier(listing)
        aliases = {as_heard(label)}
        if listing is not None:
            aliases.add(as_heard(listing.session.membership.cwd.name))
            if listing.name:
                aliases.add(as_heard(listing.name))
        return named(id, label, aliases)

    def destination(session: str) -> Destination | Result:
        id = SessionId(session)
        listing = sessions.listing(id)
        selection = current()
        if selection is None:
            return local(id, listing)
        snapshot = hosts()
        if listing is not None:
            choice = selection.offered(local_host, id)
            if choice is None:
                return local(id, listing)
        else:
            choice = selection.resolve("listed", session, "", 0, snapshot)
            if not isinstance(choice, Choice):
                return choice
            if choice.row["ref"]["host"] != local_host:
                return {"error": "That session is on another host. Use its host action for the prompt."}
            id = choice.row["ref"]["session_id"]
            listing = sessions.listing(id)
        # A rename or restart can be visible here before the next report to the hub.
        if (
            not choice.current(snapshot)
            or listing is None
            or not isinstance(listing.session, Session)
            or not choice.session.same_choice(host_session(listing.session, listing.name))
        ):
            return {"error": "That session changed or closed. Ask for the current list before drafting."}
        return named(id, choice.label, choice.names())

    def review(draft: str) -> Review | Result:
        pending = sessions.pending_drafts
        selection = current()
        if draft and (exact := pending.get(SessionId(draft))) is not None:
            return Review(SessionId(draft), exact)
        name = as_heard(draft)
        available = [Review(id, item) for id, item in pending.items()]
        matches = [r for r in available if not draft or r.matches(name)]
        if len(matches) > 1:
            labels = ", or ".join(choice(entry, available) for entry in matches)
            return read_back(f"Which draft, {labels}?", "which draft the user meant")
        if not matches:
            label = spoken_name(sessions, SessionId(draft)) if draft else ""
            return {"error": f"There is no draft for {label}." if label else "There is no draft to review."}
        chosen = matches[0]
        # Discarding one of two drafts cannot turn “it” into the survivor.
        if not draft and selection and selection.last_draft not in (None, chosen.id):
            return {"error": f"The previous draft is gone. Name {chosen.pending.name.label} to use its draft."}
        return chosen

    def choice(entry: Review, available: list[Review]) -> str:
        label = entry.pending.name.label
        if any(other.matches(as_heard(label)) for other in available if other is not entry):
            live = entry.pending.belongs_to(sessions.live_session(entry.id))
            return entry.qualified if live else entry.qualified + ", now closed"
        return label

    def live_draft(draft: str) -> Review | Result:
        target = review(draft)
        if isinstance(target, Review) and not target.pending.belongs_to(sessions.live_session(target.id)):
            return {"error": readback(SessionEnded(target.id), target.pending.name.label)}
        return target

    def remember(id: SessionId) -> None:
        if (selection := current()) is not None:
            selection.last_draft = id

    async def stage_draft(session: str, text: str, resolutions: list[Resolved]) -> Result:
        """Stage a new prompt for review. Hands reads it back without sending it.

        Args:
            session: The spoken name from the last overview, or a local session ID from the briefing.
            text: The prompt, including every restriction the speaker gave.
            resolutions: Each spoken phrase turned into an exact name, with its intended spelling. Empty when none.
        """
        target = destination(session)
        if not isinstance(target, Destination):
            return target
        try:
            words = parse_draft(text, resolutions)
        except Rejected as error:
            return {"error": str(error)}
        outcome = await drafts.draft(StageDraft(target.id, words, target.name))
        line = readback(outcome, target.name.label)
        if isinstance(outcome, DraftStaged):
            remember(target.id)
            return read_back(line, f"the draft for {target.name.label} read back")
        return {"error": line}

    async def amend_draft(text: str, resolutions: list[Resolved], draft: str = "", original: str = "") -> Result:
        """Correct the existing draft. For a local change replace only the exact passage the speaker changed.

        Args:
            text: Replacement words. For a full rewrite give the whole new prompt.
            resolutions: New spelling decisions for a passage, or all resolutions for a full rewrite.
            draft: Draft name or local ID the user identified. Leave empty for “that draft”.
            original: The unique passage to replace verbatim. Leave empty for a full rewrite.
        """
        target = live_draft(draft)
        if not isinstance(target, Review):
            return target
        try:
            words = corrected(target.pending.words, original, text, resolutions)
        except Rejected as error:
            return {"error": str(error)}
        outcome = await drafts.draft(AmendDraft(target.id, words))
        label = target.pending.name.label
        if isinstance(outcome, DraftAmended):
            remember(target.id)
            return read_back(readback(outcome, label), f"the amended draft for {label} read back")
        return {"error": readback(outcome, label)}

    async def read_draft(draft: str = "") -> Result:
        """Read the current draft in full, including after an interruption. Hands speaks the words.

        Args:
            draft: Draft name or local ID the user identified. Leave empty for “that draft”.
        """
        target = live_draft(draft)
        if not isinstance(target, Review):
            return target
        remember(target.id)
        label = target.pending.name.label
        return read_back(draft_reading(target.pending.words, label), f"the draft for {label} read back")

    async def discard_draft(draft: str = "") -> Result:
        """Throw away the identified draft. Hands speaks the result.

        Args:
            draft: Draft name or local ID the user identified. Leave empty for “that draft”.
        """
        target = review(draft)
        if not isinstance(target, Review):
            return target
        outcome = await drafts.draft(DiscardDraft(target.id))
        label = target.pending.name.label
        if isinstance(outcome, DraftDiscarded):
            remember(target.id)
            return read_back(readback(outcome, label), f"discarded the draft for {label}")
        return {"error": readback(outcome, label)}

    async def send_draft(draft: str = "") -> Result:
        """Submit the staged words only when the user has said to send that draft. Say the returned readback.

        Args:
            draft: Draft name or local ID the user identified. Leave empty for “that draft”.
        """
        target = review(draft)
        if not isinstance(target, Review):
            return target
        remember(target.id)
        outcome = await drafts.draft(SendDraft(target.id))
        return {"readback": readback(outcome, target.pending.name.label)}

    bodies: tuple[Body[Result], ...] = stage_draft, amend_draft, read_draft, discard_draft, send_draft
    return [tool(body) for body in bodies]
