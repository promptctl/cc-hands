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
    Reviewed,
    SendDraft,
    StageDraft,
)
from hands.core.effects import MaybeTyped, Typed
from hands.core.reach import SessionEnded
from hands.core.session import DraftName, Known, PendingDraft, Resolution, Session, SessionId, Staged
from hands.sessions.hostaction import Outcome
from hands.sessions.hostreport import HostName, host_session
from hands.sessions.overview import ReadHosts, SessionRef
from hands.sessions.payload import Rejected, prompt_text
from hands.sessions.registry import Listing, Sessions
from hands.voice.readback import draft_reading, identifier, readback, spoken_name
from hands.voice.selection import Choice, Selection, as_heard
from hands.voice.tool import Body, Result, Tool, read_back, tool


class Drafts(Protocol):
    def draft(self, request: DraftRequest) -> Awaitable[DraftOutcome]: ...


@dataclass(frozen=True)
class LocalDraft:
    """The exact version and destination read back by this tool call."""
    ref: SessionRef
    pending: PendingDraft
    label: str
    drafts: Drafts

async def submit_draft(target: LocalDraft, attempt: str) -> Outcome:
    result = await target.drafts.draft(SendDraft(target.ref["session_id"], Reviewed(target.pending, attempt, target.label)))
    message = readback(result, target.label)
    if isinstance(result, Typed):
        return Outcome("written", message)
    if isinstance(result, MaybeTyped):
        return Outcome("possibly_written", message)
    return Outcome("unwritten", message)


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

    def untouched(resolution: Resolution) -> bool:
        spelling = resolution.meant if resolution.meant in before.text else resolution.heard
        return spelling in left or spelling in right

    kept = tuple(r for r in before.resolutions if r not in after.resolutions and untouched(r))
    return Staged(after.text, kept + after.resolutions)


@dataclass(frozen=True)
class Destination:
    id: SessionId
    name: DraftName


@dataclass(frozen=True)
class Review:
    id: SessionId
    pending: PendingDraft
    number: int | None

    @property
    def label(self) -> str:
        raw = self.pending.name.label
        return raw if self.number is None else f"{raw}, draft {self.number}"

    def matches(self, name: str) -> bool:
        if name in self.pending.name.aliases:
            return True
        if self.number is None:
            return False
        prefix = f"draft {self.number}"
        return name in (prefix, as_heard(self.label), as_heard(f"{prefix} for {self.pending.name.label}"))


def draft_tools(
    sessions: Sessions,
    local_host: HostName,
    hosts: ReadHosts = tuple,
    current: Callable[[], Selection | None] = lambda: None,
    offer: Callable[[LocalDraft], None] | None = None,
) -> list[Tool[Result]]:
    drafts: Drafts = sessions

    def local(id: SessionId, listing: Listing[Known] | None) -> Destination:
        label = id if listing is None else identifier(listing)
        aliases = {as_heard(label)}
        if listing is not None:
            aliases.add(as_heard(listing.session.membership.cwd.name))
            if listing.name:
                aliases.add(as_heard(listing.name))
        return Destination(id, DraftName(label, frozenset(aliases)))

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
            choice = selection.destination(session, snapshot)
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
        return Destination(id, DraftName(choice.label, frozenset(choice.names())))

    def review(draft: str) -> Review | Result:
        pending = sessions.pending_drafts
        selection = current()
        available = [
            Review(id, item, selection.draft_number(item.name) if selection else None) for id, item in pending.items()
        ]
        name = as_heard(draft)
        matches = [r for r in available if not draft or r.matches(name)]
        if draft and SessionId(draft) in pending:
            matches = [r for r in available if r.id == draft]
        if len(matches) > 1:
            if any(
                other.matches(as_heard(entry.label)) for entry in matches for other in available if other is not entry
            ):
                if selection is None:
                    return {"error": "Name the draft by its session ID."}
                options = selection.number_drafts(
                    [r.pending.name for r in matches], [r.pending.name for r in available]
                )
                labels = ", or ".join(choice(r, option.number) for r, option in zip(matches, options, strict=True))
            else:
                labels = ", or ".join(r.label for r in matches)
            return read_back(f"Which draft, {labels}?", "which draft the user meant")
        if not matches:
            label = spoken_name(sessions, SessionId(draft)) if draft else ""
            return {"error": f"There is no draft for {label}." if label else "There is no draft to review."}
        chosen = matches[0]
        # Discarding one of two drafts cannot turn “it” into the survivor.
        if (
            not draft
            and selection
            and selection.last_draft is not None
            and selection.last_draft is not chosen.pending.name
        ):
            return {"error": f"The previous draft is gone. Name {chosen.label} to use its draft."}
        return chosen

    def choice(entry: Review, number: int) -> str:
        live = entry.pending.belongs_to(sessions.live_session(entry.id))
        label = f"draft {number} for {entry.pending.name.label}"
        return label if live else label + ", now closed"

    def live_draft(draft: str) -> Review | Result:
        target = review(draft)
        if isinstance(target, Review) and not target.pending.belongs_to(sessions.live_session(target.id)):
            return {"error": readback(SessionEnded(target.id), target.label)}
        return target

    def remember(name: DraftName) -> None:
        if (selection := current()) is not None:
            selection.last_draft = name

    def present(id: SessionId, label: str, line: str, description: str) -> Result:
        pending = sessions.pending_drafts[id]
        remember(pending.name)
        if offer is not None:
            offer(LocalDraft(SessionRef(host=local_host, session_id=id), pending, label, drafts))
        return read_back(line, description)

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
            return present(target.id, target.name.label, line, f"the draft for {target.name.label} read back")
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
        label = target.label
        if isinstance(outcome, DraftAmended):
            return present(target.id, label, readback(outcome, label), f"the amended draft for {label} read back")
        return {"error": readback(outcome, label)}

    async def read_draft(draft: str = "") -> Result:
        """Read the current draft in full, including after an interruption. Hands speaks the words.

        Args:
            draft: Draft name or local ID the user identified. Leave empty for “that draft”.
        """
        target = live_draft(draft)
        if not isinstance(target, Review):
            return target
        label = target.label
        return present(target.id, label, draft_reading(target.pending.words, label), f"the draft for {label} read back")

    async def discard_draft(draft: str = "") -> Result:
        """Throw away the identified draft. Hands speaks the result.

        Args:
            draft: Draft name or local ID the user identified. Leave empty for “that draft”.
        """
        target = review(draft)
        if not isinstance(target, Review):
            return target
        outcome = await drafts.draft(DiscardDraft(target.id))
        label = target.label
        if isinstance(outcome, DraftDiscarded):
            remember(target.pending.name)
            return read_back(readback(outcome, label), f"discarded the draft for {label}")
        return {"error": readback(outcome, label)}

    bodies: tuple[Body[Result], ...] = stage_draft, amend_draft, read_draft, discard_draft
    return [tool(body) for body in bodies]
