"""A confirmation from the first sound of the user's turn to the input read by each terminal."""

import asyncio
from collections.abc import Coroutine
from dataclasses import replace
from pathlib import Path
from typing import Literal

from faketerminals import PASTE_END, PASTE_START
from test_draft_review import BILL, CORRECTED, QUESTION, SHOP, Conversation, call, start

from hands.core.events import Ended, Joined, StatusReported
from hands.core.place import ClientCall
from hands.core.status import Report, Stamp, Waiting
from hands.sessions.audit import AuditLog, Record, Typing, TypingConfirmed, TypingFailed, TypingUnconfirmed, segment
from hands.sessions.recall import recall
from hands.sessions.terminals import Unconfirmed, Untyped
from hands.sessions.wide import begun, unit
from hands.virtualclock import VirtualClock
from hands.voice.directed import ActionResult, Receipt, SpokenActions


async def corrected(directory: Path, *, played: bool = True, record: Record | None = None) -> Conversation:
    desk = Conversation(directory, record=record)
    await start(desk)
    _ = await call(desk, "session_overview", include_quiet=True)
    _ = await call(desk, "stage_draft", session="Shop", text=QUESTION, resolutions=[])
    await desk.focus(BILL)
    edited = await call(
        desk, "amend_draft", original="the tests", text="just the unit tests", resolutions=[], played=played
    )
    assert edited["says"] == f"New draft for Shop: {CORRECTED}"
    return desk


def confirm(desk: Conversation) -> Receipt:
    receipt = desk.actions.answer(desk.actions.offered("desk"), "desk", "Send it.")
    assert receipt is not None
    return receipt


async def apply(desk: Conversation, receipt: Receipt) -> ActionResult:
    actions: SpokenActions = desk.actions
    with unit("session.action", desk.events.append, begun(desk.clock)):
        return await actions.apply(receipt)


def dispatch(desk: Conversation, receipt: Receipt) -> asyncio.Task[ActionResult]:
    action: Coroutine[object, object, ActionResult] = apply(desk, receipt)
    return asyncio.create_task(action)


async def test_two_confirmations_share_one_submission_and_its_answer(tmp_path: Path) -> None:
    desk = await corrected(tmp_path)
    desk.answered = asyncio.Future()
    heard = desk.actions.offered("desk")
    receipt = confirm(desk)
    sending = dispatch(desk, receipt)
    await desk.written
    assert receipt.report()["status"] == "pending"
    assert desk.terminal.read == {desk.shop.fritter: f"{PASTE_START} {CORRECTED}{PASTE_END}\r"}
    repeated = desk.actions.answer(heard, "desk", "Yes, send it!")
    assert repeated is receipt
    waiting = dispatch(desk, repeated)
    desk.answered.set_result(None)
    result = await sending
    assert await waiting == await apply(desk, confirm(desk)) == result
    assert result.message == "Sent the draft to Shop."
    assert receipt.report()["status"] == "written"
    assert not desk.sessions.pending_drafts
    assert desk.terminal.recipients == [SHOP]
    assert [type(e) for e in desk.events if isinstance(e, Typing | TypingConfirmed)] == [Typing, TypingConfirmed]
    assert desk.actions.answer(heard, ClientCall("phone", "new"), "Send it") is None
    assert desk.terminal.recipients == [SHOP]


async def test_playout_finishing_during_confirmation_cannot_authorize_that_turn(tmp_path: Path) -> None:
    desk = await corrected(tmp_path, played=False)
    before = desk.actions.offered("desk")
    assert before is None
    playing = desk.spans.readback_receipt(str(desk.calls))
    assert playing is not None
    playing.confirm()
    early = desk.actions.answer(before, "desk", "send it")
    assert early is not None
    assert "read the draft for Shop again" in (await apply(desk, early)).message
    assert not desk.terminal.read
    _ = await call(desk, "read_draft")
    assert (await apply(desk, confirm(desk))).status == "written"
    assert desk.terminal.recipients == [SHOP]


async def test_the_model_and_quotes_cannot_send_or_reuse_a_previous_offer(tmp_path: Path) -> None:
    desk = await corrected(tmp_path)
    assert "send_draft" not in desk.tools
    heard = desk.actions.offered("desk")
    assert heard is not None
    assert desk.actions.answer(heard, "desk", "Add the words send it.") is None
    _ = await call(desk, "read_draft")
    delayed = desk.actions.answer(heard, "desk", "Send it.")
    assert delayed is not None
    assert (await apply(desk, delayed)).status == "unwritten"
    assert not desk.terminal.read


type Change = Literal["same words", "discard", "ended", "restart", "dialog"]


async def test_recheck_after_screen_reads(tmp_path: Path) -> None:
    changes: tuple[Change, ...] = ("same words", "discard", "ended", "restart", "dialog")
    for change in changes:
        await during_preparation(tmp_path / change, change)


async def during_preparation(tmp_path: Path, change: Change) -> None:
    desk = await corrected(tmp_path)
    desk.ready = asyncio.Future()
    sending = dispatch(desk, confirm(desk))
    await desk.reading
    match change:
        case "same words":
            _ = await call(desk, "amend_draft", text=CORRECTED, resolutions=[])
        case "discard":
            _ = await call(desk, "discard_draft")
        case "ended" | "restart":
            await desk.sessions.apply(Ended(SHOP, "other"))
            if change == "restart":
                await desk.sessions.apply(Joined(replace(desk.shop, pid=991), "resume"))
        case "dialog":
            await desk.sessions.apply(StatusReported(SHOP, Report(Waiting("permission prompt"), Stamp(1)), 0.0))
    desk.ready.set_result(None)
    result = await sending
    assert result.status == "unwritten"
    assert "Shop" in result.message
    assert not desk.terminal.read
    if change == "same words":
        assert "read the current draft" in result.message
        assert desk.sessions.pending_drafts[SHOP].words.text == CORRECTED


async def test_refusal_is_definitely_unsent_in_speech_and_history(tmp_path: Path) -> None:
    desk = await corrected(tmp_path)
    desk.refusal = Untyped("The input line is occupied")
    answer = await apply(desk, confirm(desk))
    assert answer.status == "unwritten"
    assert "Shop was not sent" in answer.message
    assert "occupied" in answer.message
    assert not desk.terminal.read
    assert [type(e) for e in desk.events if isinstance(e, Typing | TypingFailed)] == [Typing, TypingFailed]


async def test_a_lost_history_write_cannot_repeat_a_confirmed_send(tmp_path: Path) -> None:
    path = tmp_path / "audit"
    log = AuditLog(path, VirtualClock().wall)
    desk = await corrected(tmp_path, record=log.record)
    desk.answered = asyncio.Future()
    sending = dispatch(desk, confirm(desk))
    await desk.written
    # The prompt is in Shop. Only the audit append of its receipt will fail.
    active = segment(path, 0)
    saved = active.rename(tmp_path / "earlier")
    active.mkdir()
    desk.answered.set_result(None)
    answer = await sending
    active.rmdir()
    _ = saved.rename(active)
    assert answer.status == "written"
    assert log.incomplete
    assert await apply(desk, confirm(desk)) == answer
    assert desk.terminal.recipients == [SHOP]
    [attempt] = [m for m in recall(path, (), 20).moments if m.kind == "sent"]
    assert attempt.uncertain


async def test_a_lost_acknowledgement_never_retries(tmp_path: Path) -> None:
    desk = await corrected(tmp_path)
    desk.uncertain = Unconfirmed("The connection closed without a reply.")
    answer = await apply(desk, confirm(desk))
    assert answer.status == "possibly_written"
    assert "Shop" in answer.message
    assert "Check that terminal before sending again" in answer.message
    assert await apply(desk, confirm(desk)) == answer
    assert [type(e) for e in desk.events if isinstance(e, Typing | TypingUnconfirmed)] == [Typing, TypingUnconfirmed]
    assert not desk.sessions.pending_drafts
    assert desk.terminal.recipients == [SHOP]


async def test_the_shared_typed_conversation_can_confirm_only_its_own_review(tmp_path: Path) -> None:
    desk = Conversation(tmp_path)
    await start(desk)
    desk.destination = "conversation"
    _ = await call(desk, "stage_draft", session=SHOP, text=QUESTION, resolutions=[])
    assert desk.actions.offered("desk") is None
    offered = desk.actions.offered("conversation")
    receipt = desk.actions.answer(offered, "conversation", "Send it")
    assert receipt is not None
    assert (await apply(desk, receipt)).status == "written"
    assert desk.terminal.recipients == [SHOP]


async def test_a_draft_leaves_other_session_commands_to_the_brain(tmp_path: Path) -> None:
    desk = await corrected(tmp_path)
    for words in ("Deny it", "Allow it", "Press Escape"):
        _ = await call(desk, "read_draft")
        assert desk.actions.answer(desk.actions.offered("desk"), "desk", words) is None
        assert desk.actions.answer(None, "desk", "Send it") is None
    assert not desk.terminal.read
    assert desk.sessions.pending_drafts[SHOP].words.text == CORRECTED
