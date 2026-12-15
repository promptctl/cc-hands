"""Drafts as a table: registry before, request, and what came of it. No I/O."""

from dataclasses import replace
from pathlib import Path

import pytest

from hands.core import status
from hands.core.drafts import (
    AmendDraft,
    Decidable,
    DifferentDraft,
    DiscardDraft,
    DraftAmended,
    DraftDiscarded,
    DraftStaged,
    NothingStaged,
    Reviewed,
    Sending,
    StageDraft,
    decide,
)
from hands.core.effects import Fritter, Submission, Text, Type
from hands.core.reach import AtItsDialog, SessionEnded, UnknownSession, Unwrapped
from hands.core.session import (
    DraftName,
    Gone,
    Held,
    Idle,
    Membership,
    PendingDraft,
    Permission,
    PromptText,
    Registry,
    RequestId,
    Resolution,
    Running,
    Session,
    SessionId,
    SessionState,
    Staged,
    Unreported,
)
from hands.core.status import Busy, Going, Shell, Stamp, UnknownReason, Waiting
from hands.core.tmux import NotInTmux, Pane

ONE = Membership(SessionId("s1"), pid=1, cwd=Path("/code/a"), transcript=Path("/t/s1.jsonl"))
TWO = Membership(SessionId("s2"), pid=2, cwd=Path("/code/b"), transcript=Path("/t/s2.jsonl"))
A = DraftName("a", frozenset({"a"}))
B = DraftName("b", frozenset({"b"}))
FIX = Staged(PromptText("/fix the auth middleware"), (Resolution("auth middleware", "authMiddleware.ts"),))
BETTER = Staged(PromptText("fix the token helper"), ())


WRAPPED = replace(ONE, fritter=Path("/tmp/fritter-1/session.sock"))


BUSY = Busy()


def running(going: Going = BUSY) -> Running:
    return Running(going, Stamp(1), idled=Stamp(1))


AT_DIALOG = running(Waiting("permission prompt"))


IDLE = Idle(status.Idle(), Stamp(1), after=None)
# At its prompt with a background shell command still running.
SHELLING = Idle(Shell(), Stamp(1), after=None)


def registry(
    state: SessionState = IDLE, drafts: dict[SessionId, Staged] | None = None, member: Membership = ONE
) -> Registry:
    return Registry(
        sessions={ONE.id: Session(member, state, mode=None)},
        drafts={sid: PendingDraft(draft, 0, A) for sid, draft in (drafts or {}).items()},
    )


def gone(drafts: dict[SessionId, Staged] | None = None, member: Membership = ONE) -> Registry:
    return Registry(
        sessions={ONE.id: Gone(member)},
        drafts={sid: PendingDraft(draft, 0, A) for sid, draft in (drafts or {}).items()},
    )


def staged(state: SessionState = IDLE) -> Registry:
    return registry(state, {ONE.id: FIX})


@pytest.mark.parametrize("state", [IDLE, running(), AT_DIALOG])
def test_staging_holds_the_draft(state: SessionState) -> None:
    assert decide(registry(state), StageDraft(ONE.id, FIX, A)) == (
        staged(state),
        DraftStaged(ONE.id, FIX, replaced=None),
    )


def test_staging_over_a_draft_replaces_it_and_says_so() -> None:
    assert decide(staged(), StageDraft(ONE.id, BETTER, A)) == (
        registry(drafts={ONE.id: BETTER}),
        DraftStaged(ONE.id, BETTER, replaced=FIX),
    )


def test_amending_replaces_the_draft_and_keeps_both_versions_for_the_readback() -> None:
    assert decide(staged(), AmendDraft(ONE.id, BETTER)) == (
        registry(drafts={ONE.id: BETTER}),
        DraftAmended(ONE.id, before=FIX, after=BETTER),
    )


@pytest.mark.parametrize("request_", [AmendDraft(ONE.id, BETTER), DiscardDraft(ONE.id)])
def test_with_nothing_staged_there_is_nothing_to_amend_or_discard(request_: Decidable) -> None:
    assert decide(registry(), request_) == (registry(), NothingStaged(ONE.id))


def test_discarding_clears_the_draft_even_after_the_session_ended() -> None:
    assert decide(gone({ONE.id: FIX}), DiscardDraft(ONE.id)) == (gone(), DraftDiscarded(ONE.id, FIX))


@pytest.mark.parametrize("request_", [StageDraft(ONE.id, BETTER, A), AmendDraft(ONE.id, BETTER)])
def test_an_ended_session_takes_no_draft(request_: Decidable) -> None:
    assert decide(gone({ONE.id: FIX}), request_) == (gone({ONE.id: FIX}), SessionEnded(ONE.id))


@pytest.mark.parametrize("request_", [StageDraft(TWO.id, FIX, B), AmendDraft(TWO.id, FIX), DiscardDraft(TWO.id)])
def test_a_session_that_never_joined_is_named_unknown(request_: Decidable) -> None:
    assert decide(staged(), request_) == (staged(), UnknownSession(TWO.id))


def test_a_discard_touches_only_its_own_session() -> None:
    both = Registry(
        sessions={ONE.id: Session(ONE, IDLE, mode=None), TWO.id: Session(TWO, IDLE, mode=None)},
        drafts={ONE.id: PendingDraft(FIX, 0, A), TWO.id: PendingDraft(BETTER, 0, B)},
    )
    after, _ = decide(both, DiscardDraft(TWO.id))
    assert after.drafts == {ONE.id: PendingDraft(FIX, 0, A)}


def wrapped(state: SessionState = IDLE, drafts: dict[SessionId, Staged] | None = None) -> Registry:
    return registry(state, drafts, member=WRAPPED)


@pytest.mark.parametrize("state", [IDLE, running(), SHELLING, Unreported()])
def test_a_send_is_typed_into_the_fritter_that_wrapped_the_session_and_the_draft_is_gone_at_once(
    state: SessionState,
) -> None:
    before = wrapped(state, {ONE.id: FIX})
    typed = Submission(ONE.id, Fritter(Path("/tmp/fritter-1/session.sock"), pid=1), Text(FIX.text), "send", "a")
    assert decide(before, sending(before)) == (wrapped(state), typed)


UNWRAPPED = NotInTmux()


def sending(before: Registry, pane: Pane | NotInTmux = UNWRAPPED) -> Sending:
    return Sending(ONE.id, pane, Reviewed(before.drafts[ONE.id], "send", "a"))


def test_even_an_identical_edit_must_be_reviewed_again() -> None:
    before = wrapped(IDLE, {ONE.id: FIX})
    updated, _ = decide(before, AmendDraft(ONE.id, FIX))
    assert decide(updated, sending(before)) == (updated, DifferentDraft(ONE.id))
    assert isinstance(decide(updated, sending(updated))[1], Submission)


def test_a_directed_prompt_can_only_send_the_text_authorized_for_its_session() -> None:
    pane = Pane(Path("/tmp/tmux-501/default"), "%3", "work", 1)
    requested = Sending(ONE.id, pane, FIX.text)
    for original in (registry(), staged()):
        assert decide(original, requested) == (original, Type(ONE.id, pane, Text(FIX.text)))
    amended = registry(drafts={ONE.id: BETTER})
    assert decide(amended, requested) == (amended, DifferentDraft(ONE.id))
    assert decide(registry(AT_DIALOG), requested) == (registry(AT_DIALOG), AtItsDialog(ONE.id))


def test_text_is_typed_behind_a_space_so_a_leading_sigil_is_read_as_text() -> None:
    assert Text(FIX.text).typed == " /fix the auth middleware"


def test_a_session_nobody_wrapped_is_refused_by_name_and_keeps_its_draft() -> None:
    before = staged()
    assert decide(before, sending(before)) == (before, Unwrapped(ONE.id, NotInTmux()))


@pytest.mark.parametrize("state", [IDLE, running(), Unreported()])
def test_a_send_to_a_session_nobody_wrapped_is_typed_into_its_tmux_pane_and_the_draft_is_gone_at_once(
    state: SessionState,
) -> None:
    pane = Pane(Path("/tmp/tmux-501/default"), "%3", "work", 1)
    before = registry(state, {ONE.id: FIX})
    assert decide(before, sending(before, pane)) == (
        registry(state),
        Submission(ONE.id, pane, Text(FIX.text), "send", "a"),
    )


@pytest.mark.parametrize("state", [AT_DIALOG, running(Waiting(UnknownReason("a dialog this version does not know")))])
def test_a_session_at_a_dialog_is_sent_nothing_and_keeps_its_draft(state: SessionState) -> None:
    before = wrapped(state, {ONE.id: FIX})
    assert decide(before, sending(before)) == (before, AtItsDialog(ONE.id))


def test_a_session_held_at_a_dialog_before_its_status_says_waiting_is_sent_nothing_and_keeps_its_draft() -> None:
    held = Held(Permission("Bash", {}), RequestId("r"), asked=1.0)
    before = Registry(
        sessions={ONE.id: Session(WRAPPED, IDLE, mode=None, dialogs=(held,))},
        drafts={ONE.id: PendingDraft(FIX, 0, A)},
    )
    assert decide(before, sending(before)) == (before, AtItsDialog(ONE.id))


def test_an_ended_session_is_sent_nothing() -> None:
    before = gone({ONE.id: FIX}, WRAPPED)
    assert decide(before, sending(before)) == (before, SessionEnded(ONE.id))


def test_with_nothing_staged_there_is_nothing_to_send() -> None:
    assert decide(wrapped(), sending(staged())) == (wrapped(), NothingStaged(ONE.id))
