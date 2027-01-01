"""What the user asks of a draft, what came of it, and the one function that decides."""

from dataclasses import dataclass, replace

from hands.core.effects import DraftTyping, Fritter, MaybeTyped, NotTyped, Submission, Text, Type, Typed
from hands.core.reach import AtItsDialog, SessionEnded, UnknownSession, Unreached, Unwrapped, writer
from hands.core.session import DraftName, Gone, PendingDraft, PromptText, Registry, SessionId, Staged
from hands.core.standing import AtDialog, standing_of
from hands.core.tmux import Keyboard, Pane


@dataclass(frozen=True)
class StageDraft:
    session: SessionId
    draft: Staged
    name: DraftName


@dataclass(frozen=True)
class AmendDraft:
    session: SessionId
    draft: Staged


@dataclass(frozen=True)
class DiscardDraft:
    session: SessionId


@dataclass(frozen=True)
class Reviewed:
    version: PendingDraft
    attempt: str
    label: str


@dataclass(frozen=True)
class SendDraft:
    session: SessionId
    authorization: Reviewed | PromptText


DraftRequest = StageDraft | AmendDraft | DiscardDraft | SendDraft


@dataclass(frozen=True)
class Sending:
    """A send, with where keys typed for its session go in tmux, read just before it is decided.

    [LAW:types-are-the-program] only a send types, so only a send carries a pane: staging, amending, and discarding are
    decided the moment they are asked, in the order they were asked, with nothing read first.
    """

    session: SessionId
    pane: Keyboard
    authorization: Reviewed | PromptText


Decidable = StageDraft | AmendDraft | DiscardDraft | Sending


@dataclass(frozen=True)
class DraftStaged:
    session: SessionId
    draft: Staged
    replaced: Staged | None


@dataclass(frozen=True)
class DraftAmended:
    session: SessionId
    before: Staged
    after: Staged


@dataclass(frozen=True)
class DraftDiscarded:
    session: SessionId
    draft: Staged


@dataclass(frozen=True)
class NothingStaged:
    session: SessionId


@dataclass(frozen=True)
class DifferentDraft:
    session: SessionId


@dataclass(frozen=True)
class DestinationUnavailable:
    session: SessionId


@dataclass(frozen=True)
class Queued:
    session: SessionId


@dataclass(frozen=True)
class DraftKept(NotTyped[Text]):
    """The terminal refused before typing and the reviewed version is still staged."""


DraftOutcome = (
    Queued
    | DestinationUnavailable
    | DifferentDraft
    | DraftStaged
    | DraftAmended
    | DraftDiscarded
    | NothingStaged
    | Unreached
    | Typed[Text]
    | NotTyped[Text]
    | MaybeTyped[Text]
)


def review(
    registry: Registry, request: Decidable | SendDraft, generation: int | None
) -> tuple[Registry, DraftOutcome | PromptText]:
    """Stage an edit or identify the exact words authorized for dispatch, independently of delivery."""
    id = request.session
    pending = registry.drafts.get(id)
    if isinstance(request, DiscardDraft):
        if pending is None:
            return registry, NothingStaged(id)
        return registry.unstage(id), DraftDiscarded(id, pending.words)
    if isinstance(request, StageDraft):
        if generation is None:
            return registry, SessionEnded(id)
        new = PendingDraft(request.draft, generation, request.name)
        return registry.stage(id, new), DraftStaged(id, new.words, pending.words if pending else None)

    # [LAW:one-source-of-truth] A host action carries its own confirmed words. It
    # neither claims a local draft nor consumes one, even if the words coincide.
    if isinstance(request, Sending | SendDraft) and isinstance(request.authorization, str):
        if pending and pending.words.text != request.authorization:
            return registry, DifferentDraft(id)
        text = request.authorization
    else:
        if pending is None:
            return registry, NothingStaged(id)
        # An ended draft can still be discarded. A resume can reuse its id, but
        # only same-process compaction keeps the generation [LAW:no-ambient-temporal-coupling].
        if generation != pending.generation:
            return registry, SessionEnded(id)
        if isinstance(request, AmendDraft):
            edited = replace(pending, words=request.draft)
            return registry.stage(id, edited), DraftAmended(id, pending.words, edited.words)
        # Each amendment is a new review, even when the resulting words are identical.
        if not isinstance(request.authorization, Reviewed) or request.authorization.version is not pending:
            return registry, DifferentDraft(id)
        text = pending.words.text
    if generation is None:
        return registry, SessionEnded(id)
    if isinstance(request.authorization, Reviewed):
        return registry.unstage(id), text
    return registry, text


def decide(registry: Registry, request: Decidable) -> tuple[Registry, DraftOutcome | Type[Text]]:
    """One draft request in; the next registry and what came of it out, or what to type. No I/O."""
    id = request.session
    session = registry.sessions.get(id)
    if session is None:
        # The first hook arrives only after any workspace trust prompt.
        return registry, UnknownSession(id)
    after, text = review(registry, request, None if isinstance(session, Gone) else session.generation)
    if not isinstance(text, str):
        return after, text
    if isinstance(session, Gone) or not isinstance(request, Sending):
        return registry, SessionEnded(id)
    match (standing_of(session), writer(session.membership, request.pane)):
        case (_, Unwrapped() as unwrapped):
            return registry, unwrapped
        case (AtDialog(), _):
            return registry, AtItsDialog(id)
        case (_, Fritter() | Pane() as by):
            if isinstance(request.authorization, Reviewed):
                reviewed = request.authorization
                # A tmux attempt keeps its version available until the writer answers.
                return (registry if isinstance(by, Pane) else after), Submission(
                    id, by, Text(text), reviewed.attempt, reviewed.label
                )
            return registry, DraftTyping(id, by, Text(text))
