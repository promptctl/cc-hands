"""What the user asks of a draft, what came of it, and the one function that decides."""

from dataclasses import dataclass

from hands.core.effects import Fritter, MaybeTyped, NotTyped, Text, Type, Typed
from hands.core.reach import AtItsDialog, SessionEnded, UnknownSession, Unreached, Unwrapped, writer
from hands.core.session import Gone, Known, PromptText, Registry, Session, SessionId, Staged
from hands.core.standing import AtDialog, standing_of
from hands.core.tmux import Keyboard, Pane


@dataclass(frozen=True)
class StageDraft:
    session: SessionId
    draft: Staged


@dataclass(frozen=True)
class AmendDraft:
    session: SessionId
    draft: Staged


@dataclass(frozen=True)
class DiscardDraft:
    session: SessionId


@dataclass(frozen=True)
class SendDraft:
    session: SessionId
    authorized_text: PromptText | None = None


DraftRequest = StageDraft | AmendDraft | DiscardDraft | SendDraft


@dataclass(frozen=True)
class Sending:
    """A send, with where keys typed for its session go in tmux, read just before it is decided.

    [LAW:types-are-the-program] only a send types, so only a send carries a pane: staging, amending, and discarding are
    decided the moment they are asked, in the order they were asked, with nothing read first.
    """

    session: SessionId
    pane: Keyboard
    authorized_text: PromptText | None = None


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


DraftOutcome = (
    DifferentDraft
    | DraftStaged
    | DraftAmended
    | DraftDiscarded
    | NothingStaged
    | Unreached
    | Typed[Text]
    | NotTyped[Text]
    | MaybeTyped[Text]
)


def decide(registry: Registry, request: Decidable) -> tuple[Registry, DraftOutcome | Type[Text]]:
    """One draft request in; the next registry and what came of it out, or what to type. No I/O."""
    match registry.sessions.get(request.session):
        case None:
            # This is also what keeps a draft out of a session at a startup dialog - workspace trust, a project's new MCP
            # servers - since Claude Code runs no hook, SessionStart included, until they are answered.
            return registry, UnknownSession(request.session)
        case known:
            return _decide(registry, request, known, registry.drafts.get(request.session))


def _decide(
    registry: Registry, request: Decidable, session: Known, staged: Staged | None
) -> tuple[Registry, DraftOutcome | Type[Text]]:
    id = request.session
    if isinstance(request, Sending) and request.authorized_text is not None:
        if staged is not None and staged.text != request.authorized_text:
            return registry, DifferentDraft(id)
        staged = Staged(request.authorized_text, ())
    match (request, staged, session):
        case (AmendDraft() | DiscardDraft() | Sending(), None, _):
            return registry, NothingStaged(id)
        case (DiscardDraft(), Staged() as draft, _):
            # A draft outlives its session's end so that it can still be thrown away.
            return registry.unstage(id), DraftDiscarded(id, draft)
        case (_, _, Gone()):
            return registry, SessionEnded(id)
        case (StageDraft(draft=draft), _, _):
            return registry.stage(id, draft), DraftStaged(id, draft, replaced=staged)
        case (AmendDraft(draft=after), Staged() as before, _):
            return registry.stage(id, after), DraftAmended(id, before, after)
        case (Sending(pane=pane, authorized_text=authorized), Staged() as draft, Session(membership=member) as session):
            match (standing_of(session), writer(member, pane)):
                case (_, Unwrapped() as unwrapped):
                    return registry, unwrapped
                case (AtDialog(), _):
                    return registry, AtItsDialog(id)
                case (_, Fritter() | Pane() as by):
                    # Only a request to send the local draft consumes it. A separately confirmed remote
                    # prompt can have the same words while the local user still owns their draft.
                    after = registry.unstage(id) if authorized is None else registry
                    return after, Type(id, by, Text(draft.text))
