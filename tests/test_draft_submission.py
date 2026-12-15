"""A confirmation from the first sound of the user's turn to the input read by each terminal."""

import asyncio
from collections.abc import Coroutine
from dataclasses import replace
from pathlib import Path
from typing import Literal

from faketerminals import PASTE_END, PASTE_START
from pipecat.frames.frames import InterruptionFrame
from test_draft_review import BILL, CORRECTED, QUESTION, SHOP, Conversation, HeldLines, call, start
from test_playback import ended, spoken_line

from hands.core.effects import Allow, AllowWith, Approve, Asking, Deny, HookReply, Withdraw
from hands.core.events import Abandoned, Ended, Joined, PermissionRequested, StatusReported, ToolFinished
from hands.core.permissions import SpokenAnswer
from hands.core.place import ClientCall, ReadbackReceipt
from hands.core.playback import Labelled
from hands.core.session import AskedQuestion, Blocker, Permission, Plan, Question, RequestId, SessionId
from hands.core.status import Report, Stamp, Waiting
from hands.sessions.audit import AuditLog, Record, Typing, TypingConfirmed, TypingFailed, TypingUnconfirmed, segment
from hands.sessions.hooks import hook_output
from hands.sessions.recall import recall
from hands.sessions.terminals import Unconfirmed, Untyped
from hands.sessions.wide import begun, unit
from hands.virtualclock import VirtualClock
from hands.voice.directed import ActionResult, Receipt, SpokenActions
from hands.voice.tool import said_back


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


def present(
    desk: Conversation, session: SessionId, request: str, on: Blocker, words: str, *, played: bool = True
) -> tuple[asyncio.Future[HookReply], ReadbackReceipt]:
    identity = RequestId(request)
    waiting = desk.sessions.hold(PermissionRequested(session, desk.clock.now(), identity, on, None))
    offered = desk.actions.question(Asking(session, identity, on), words)
    assert offered is not None
    destination, line = offered
    assert destination == desk.floor.gate.listener
    assert line.text == words
    assert line.receipt is not None
    if played:
        line.receipt.confirm()
    return waiting, line.receipt


def response(desk: Conversation, words: str) -> SpokenAnswer:
    return SpokenAnswer(desk.actions.questions_at_start(desk.destination), words)


async def test_billing_can_interrupt_shop_for_an_immediate_decision(tmp_path: Path) -> None:
    desk = Conversation(tmp_path)
    await start(desk)
    _ = await call(desk, "session_overview", include_quiet=True)
    initial = await call(desk, "stage_draft", session="Shop", text=QUESTION, resolutions=[])
    assert initial["says"] == f"Draft for Shop: {QUESTION}"
    earlier = desk.actions.offered("desk")
    assert earlier is not None
    await desk.focus(BILL)
    question = "Billing wants to change the sample database. Allow that?"
    waiting, _ = present(desk, BILL, "db", Permission("Edit", {"file_path": "sample.db"}), question)
    assert desk.actions.offered("desk") is None
    repeat = response(desk, "Repeat that.")
    assert (await call(desk, "repeat_decision", request="db", response=repeat))["says"] == question
    _ = await call(desk, "answer_permission", request="db", decision="allow", response=repeat)
    assert not waiting.done()
    reason = "Ask me before changing the database."
    reply = response(desk, f"Deny that. {reason}")
    assert desk.actions.answer(None, "desk", reply.words) is None
    result = await call(desk, "answer_permission", request="db", decision="deny", message=reason, response=reply)
    assert result["says"] == "Denied Edit for Billing."
    assert waiting.done()
    assert hook_output(waiting.result()) == {
        "hookSpecificOutput": {"hookEventName": "PermissionRequest", "decision": {"behavior": "deny", "message": reason}}
    }
    assert desk.sessions.pending_drafts[SHOP].words.text == QUESTION
    stale = desk.actions.answer(earlier, "desk", "Send it")
    assert stale is not None
    assert (await apply(desk, stale)).status == "unwritten"
    assert not desk.terminal.read
    changed = await call(desk, "amend_draft", original="the tests", text="just the unit tests", resolutions=[])
    assert changed["says"] == f"New draft for Shop: {CORRECTED}"
    assert (await apply(desk, confirm(desk))).status == "written"
    assert desk.terminal.read == {desk.shop.fritter: f"{PASTE_START} {CORRECTED}{PASTE_END}\r"}
    assert desk.terminal.recipients == [SHOP]


async def test_two_questions_require_a_choice_and_cannot_inherit_an_answer(tmp_path: Path) -> None:
    desk = Conversation(tmp_path)
    await start(desk)
    edit = Permission("Edit", {"file_path": "sample.db"})
    first, _ = present(desk, SHOP, "db", edit, "Shop wants to edit the database. Allow that?")
    second, _ = present(desk, BILL, "list", Permission("Bash", {"command": "ls"}), "Billing wants to list files. Allow it?")
    await desk.focus(BILL)
    ambiguous = await call(desk, "answer_permission", request="list", decision="allow", response=response(desk, "Yes."))
    assert "Which request" in str(ambiguous["says"])
    assert not first.done()
    assert not second.done()
    _ = await call(desk, "repeat_decision", request="db", response=response(desk, "Shop."), played=False)
    reading = desk.spans.readback_receipt(str(desk.calls))
    assert reading is not None
    stale = response(desk, "Allow Shop.")
    assert first.cancel()
    await desk.sessions.apply(Abandoned(SHOP, RequestId("db"), 2))
    reading.confirm()
    _ = await call(desk, "answer_permission", request="db", decision="allow", response=stale)
    _ = await call(desk, "answer_permission", request="list", decision="allow", response=stale)
    _ = await call(desk, "answer_permission", request="list", decision="allow", response=response(desk, "Yes."))
    assert not second.done()
    _ = await call(desk, "repeat_decision", request="list", response=response(desk, "Repeat Billing."))
    await desk.focus(SHOP)
    receipt = await call(desk, "answer_permission", request="list", decision="allow", response=response(desk, "Allow it."))
    assert receipt["says"] == "Allowed Bash for Billing."
    assert second.result() == Allow()
    assert first.cancelled()
    assert not desk.writes


async def test_press_echo_and_keyboard_answer_leave_a_later_request_alone(tmp_path: Path) -> None:
    desk = Conversation(tmp_path)
    await start(desk)
    edit = Permission("Edit", {"file_path": "sample.db"})
    question = "Shop wants to edit the database. Allow it?"
    first, reading = present(desk, SHOP, "db", edit, question, played=False)
    began = desk.clock.now()
    desk.clock.advance(0.1)
    reading.confirm()
    desk.actions.desk_capture(3, began)
    early = SpokenAnswer(desk.actions.questions_at_start("desk", 3), "Yes.")
    for turn in (early, response(desk, question), response(desk, ""), response(desk, "Repeat that.")):
        _ = await call(desk, "answer_permission", request="db", decision="allow", response=turn)
    assert not first.done()
    answer = response(desk, "Yes.")
    await desk.sessions.apply(ToolFinished(SHOP, 2, edit, None))
    second, _ = present(desk, SHOP, "other", edit, question)
    _ = await call(desk, "answer_permission", request="other", decision="allow", response=answer)
    _ = await call(desk, "answer_permission", request="db", decision="allow", response=answer)
    assert first.result() == Withdraw()
    assert not second.done()
    desk.sessions.release_waiting()


async def test_questions_need_all_answers_and_plan_approval_is_distinct(tmp_path: Path) -> None:
    desk = Conversation(tmp_path)
    await start(desk)
    asked = Question((AskedQuestion("Color?", (), False), AskedQuestion("Size?", (), False)), {})
    waiting, _ = present(desk, SHOP, "options", asked, "Shop asks for a color and size.")
    _ = await call(desk, "answer_question", request="options", answers=["Blue"], response=response(desk, "Blue"))
    assert not waiting.done()
    _ = await call(desk, "answer_question", request="options", answers=["Blue", "Large"], response=response(desk, "Large"))
    assert waiting.result() == AllowWith({"answers": {"Color?": "Blue", "Size?": "Large"}})
    plan, _ = present(desk, SHOP, "plan", Plan("Add a chart."), "Shop plans to add a chart. Approve?")
    _ = await call(desk, "answer_plan", request="plan", decision="approve", response=response(desk, "Approve it."))
    assert plan.result() == Approve("resume")
    assert not desk.writes


async def test_withdrawing_the_named_request_never_redirects_to_an_earlier_selection(tmp_path: Path) -> None:
    desk = Conversation(tmp_path)
    await start(desk)
    edit = Permission("Edit", {"file_path": "example"})
    shop, _ = present(desk, SHOP, "shop", edit, "Shop wants to edit the sample. Allow that?")
    bill, _ = present(desk, BILL, "bill", edit, "Billing wants to edit its sample. Allow that?")
    _ = await call(desk, "repeat_decision", request="shop", response=response(desk, "Shop."))
    answer = response(desk, "Allow Billing.")
    assert bill.cancel()
    await desk.sessions.apply(Abandoned(BILL, RequestId("bill"), 2))
    _ = await call(desk, "answer_permission", request="shop", decision="allow", response=answer)
    assert not shop.done()
    for words in ("Shop", "Repeat Shop’s question", "Repeat that please", "Can you say it again?", "Don’t allow that"):
        _ = await call(desk, "answer_permission", request="shop", decision="allow", response=response(desk, words))
        assert not shop.done()
    desk.sessions.release_waiting()


async def test_two_requests_from_shop_can_be_selected_and_heard_separately(tmp_path: Path) -> None:
    desk = Conversation(tmp_path)
    await start(desk)
    change = "Shop wants to edit a file. Allow that?"
    listing = "Shop wants to list files. Allow that?"
    first, _ = present(desk, SHOP, "edit", Permission("Edit", {}), change)
    second, _ = present(desk, SHOP, "list", Permission("Bash", {"command": "ls"}), listing)
    choose = await call(desk, "answer_permission", request="edit", decision="allow", response=response(desk, "Shop"))
    assert choose["says"] == f"Which request do you mean? Request one. {change} Request two. {listing}"
    pick = response(desk, "Request two.")
    _ = await call(desk, "answer_permission", request="list", decision="allow", response=pick)
    assert not second.done()
    repeat = await call(desk, "repeat_decision", request="list", response=pick)
    assert repeat["says"] == listing
    _ = await call(desk, "answer_permission", request="list", decision="allow", response=response(desk, "Yes"))
    assert second.result() == Allow()
    assert not first.done()
    desk.sessions.release_waiting()


async def test_a_new_replay_immediately_retires_the_first_selection(tmp_path: Path) -> None:
    desk = Conversation(tmp_path)
    await start(desk)
    edit = Permission("Edit", {"file_path": "sample.db"})
    shop, _ = present(desk, SHOP, "shop", edit, "Shop wants to edit the database. Allow it?")
    bill, _ = present(desk, BILL, "bill", edit, "Billing wants to edit its database. Allow it?")
    _ = await call(desk, "repeat_decision", request="shop", response=response(desk, "Shop."))
    _ = await call(desk, "repeat_decision", request="bill", response=response(desk, "Billing."), played=False)
    reading = desk.spans.readback_receipt(str(desk.calls))
    assert reading is not None
    first = response(desk, "Yes.")
    second = response(desk, "Allow Billing.")
    reading.confirm()
    _ = await call(desk, "answer_permission", request="shop", decision="allow", response=first)
    _ = await call(desk, "answer_permission", request="bill", decision="allow", response=second)
    assert not shop.done()
    assert not bill.done()
    _ = await call(desk, "repeat_decision", request="shop", response=response(desk, "Shop."))
    await desk.sessions.apply(ToolFinished(BILL, 2, edit, None))
    assert bill.result() == Withdraw()
    for words in ("Allow request two.", "Allow Billing."):
        _ = await call(desk, "answer_permission", request="shop", decision="allow", response=response(desk, words))
        assert not shop.done()
    reason = "Ask me again after the backup. Do not repeat the operation in Billing."
    _ = await call(
        desk, "answer_permission", request="shop", decision="deny", message=reason,
        response=response(desk, f"Deny that. {reason}"),
    )
    assert shop.result() == Deny(reason)


async def test_a_new_question_cannot_inherit_a_reference_to_a_closed_group(tmp_path: Path) -> None:
    desk = Conversation(tmp_path)
    await start(desk)
    edit = Permission("Edit", {"file_path": "sample.db"})
    first, _ = present(desk, SHOP, "one", edit, "Shop wants to edit the database. Allow it?")
    second, _ = present(desk, BILL, "two", edit, "Billing wants to edit its database. Allow it?")
    for who in (SHOP, BILL):
        await desk.sessions.apply(ToolFinished(who, 2, edit, None))
    assert first.result() == second.result() == Withdraw()
    new, _ = present(desk, SHOP, "three", Permission("Bash", {"command": "ls"}), "Shop wants to list files. Allow it?")
    for phrase in ("Allow request two", "Allow request one", "Allow Billing", "Deny Billing", "Allow request nine"):
        _ = await call(
            desk, "answer_permission", request="three", decision="deny" if phrase.startswith("Deny") else "allow",
            response=response(desk, phrase),
        )
        assert not new.done()
    _ = await call(desk, "answer_permission", request="three", decision="allow", response=response(desk, "Allow it."))
    assert new.result() == Allow()


async def replay_interrupted(desk: Conversation, line: Labelled, tool: str) -> None:
    desk.player.handed(spoken_line(line))
    desk.player.played(InterruptionFrame())
    output = HeldLines(desk.player)
    desk.player.lines = output
    _ = await call(desk, tool)
    [replay] = output.held
    assert replay.text == line.text
    if replay.receipt is not None:
        replay.receipt.confirm()


async def test_resuming_a_draft_is_separate_from_reviewing_the_current_version(tmp_path: Path) -> None:
    for change in ("keep", "replace", "discard"):
        await resume_draft(tmp_path / change, change)


async def resume_draft(tmp_path: Path, change: str) -> None:
    desk = await corrected(tmp_path)
    review = said_back(await call(desk, "read_draft", played=False))
    original = desk.spans.readback_receipt(str(desk.calls))
    assert review is not None
    assert original is not None
    assert review.text.endswith("Don't run them.")
    assert desk.actions.answer(None, "desk", "Go back to what you were saying.") is None
    if change == "replace":
        _ = await call(desk, "amend_draft", text="List the unit tests.", resolutions=[], played=False)
    elif change == "discard":
        _ = await call(desk, "discard_draft")
    await replay_interrupted(desk, replace(review, receipt=original), "resume")
    assert not original.played
    assert desk.actions.offered("desk") is None
    premature = desk.actions.answer(None, "desk", "Send it.")
    if premature is not None:
        assert (await apply(desk, premature)).status == "unwritten"
    assert not desk.terminal.read
    if change == "discard":
        assert "error" in await call(desk, "read_draft")
    else:
        words = "List the unit tests." if change == "replace" else CORRECTED
        assert (await call(desk, "read_draft"))["says"] == f"Draft for Shop: {words}"
        assert (await apply(desk, confirm(desk))).status == "written"
        assert desk.terminal.read == {desk.shop.fritter: f"{PASTE_START} {words}{PASTE_END}\r"}


async def test_a_recording_of_an_unfinished_question_cannot_offer_a_decision(tmp_path: Path) -> None:
    await repeat_question(tmp_path / "current", withdrawn=False)
    await repeat_question(tmp_path / "withdrawn", withdrawn=True)


async def repeat_question(tmp_path: Path, *, withdrawn: bool) -> None:
    desk = Conversation(tmp_path)
    await start(desk)
    words = "Billing wants to list files. Allow it?"
    waiting, original = present(desk, BILL, "list", Permission("Bash", {"command": "ls"}), words, played=False)
    if withdrawn:
        assert waiting.cancel()
        await desk.sessions.apply(Abandoned(BILL, RequestId("list"), 2))
    await replay_interrupted(desk, Labelled(words, "the question from Billing", original), "repeat")
    assert not original.played
    _ = await call(desk, "answer_permission", request="list", decision="allow", response=response(desk, "Allow it."))
    if withdrawn:
        assert waiting.cancelled()
        assert not desk.actions.questions_at_start("desk").presented
    else:
        assert not waiting.done()
        fresh = await call(desk, "repeat_decision", request="list", response=response(desk, "Repeat Billing."))
        assert fresh["says"] == words
        _ = await call(desk, "answer_permission", request="list", decision="allow", response=response(desk, "Allow it."))
        assert waiting.result() == Allow()
    assert not desk.terminal.read


async def test_resuming_a_withdrawn_question_cannot_redirect_the_answer_to_a_different_operation(tmp_path: Path) -> None:
    await stale_question(tmp_path / "other", BILL, "Billing", "Allow it.")
    await stale_question(tmp_path / "same", SHOP, "Shop", "Allow Shop.")


async def stale_question(tmp_path: Path, previous: SessionId, label: str, answer: str) -> None:
    desk = Conversation(tmp_path)
    await start(desk)
    edit = Permission("Edit", {"file_path": "sample.db"})
    old = f"{label} wants to list files. Allow that?"
    waiting, original = present(desk, previous, "old", Permission("Bash", {"command": "ls"}), old, played=False)
    interrupted = spoken_line(Labelled(old, f"the question from {label}", original))
    interrupted.reply_to = "desk"
    desk.player.handed(interrupted)
    desk.player.played(InterruptionFrame())
    assert waiting.cancel()
    await desk.sessions.apply(Abandoned(previous, RequestId("old"), 2))

    current = "Shop wants to edit the sample. Allow that?"
    shop, heard = present(desk, SHOP, "new", edit, current)
    fresh = spoken_line(Labelled(current, "the question from Shop", heard))
    fresh.reply_to, fresh.receipt = "desk", heard
    desk.player.handed(fresh)
    desk.player.played(fresh)
    desk.player.played(ended(current))
    desk.player.played(InterruptionFrame())
    output = HeldLines(desk.player)
    desk.player.lines = output
    _ = await call(desk, "resume")
    [recording] = output.held
    assert recording.text == old
    _ = await call(desk, "answer_permission", request="new", decision="allow", response=response(desk, answer))
    assert not shop.done()
    _ = await call(desk, "repeat_decision", request="new", response=response(desk, "Repeat Shop."))
    _ = await call(desk, "answer_permission", request="new", decision="allow", response=response(desk, "Allow it."))
    assert shop.result() == Allow()


async def test_a_new_listener_can_request_a_fresh_reading_but_cannot_inherit_an_answer(tmp_path: Path) -> None:
    desk = Conversation(tmp_path)
    await start(desk)
    asked = Question((AskedQuestion("Which color?", (), False),), {})
    waiting, _ = present(desk, SHOP, "color", asked, "Shop asks which color.")
    desk.clock.advance(2)
    desk.destination = "conversation"
    _ = await call(desk, "answer_question", request="color", answers=["Blue"], response=response(desk, "Blue"))
    assert not waiting.done()
    reading = await call(desk, "repeat_decision", request="color", response=response(desk, "Repeat Shop."))
    assert "Which color?" in str(reading["says"])
    for words, value in (
        ("Repeat that", "Repeat that"),
        ("Repeat the question from Shop", "Repeat the question from Shop"),
        ("Could you please repeat request one?", "Repeat request one"),
        ("Shop, repeat that", "Repeat that"),
        ("Request one, repeat that", "Request one, repeat that"),
    ):
        _ = await call(desk, "answer_question", request="color", answers=[value], response=response(desk, words))
        assert not waiting.done()
    _ = await call(desk, "answer_question", request="color", answers=["Blue"], response=response(desk, "Blue"))
    assert waiting.result() == AllowWith({"answers": {"Which color?": "Blue"}})


async def test_a_late_press_cannot_choose_a_replacement_dialog(tmp_path: Path) -> None:
    desk = Conversation(tmp_path)
    await start(desk)
    first = desk.sessions.hold(PermissionRequested(SHOP, 0, RequestId("first"), Plan("Add a chart."), None))
    original = response(desk, "Repeat Shop.")
    assert first.cancel()
    await desk.sessions.apply(Abandoned(SHOP, RequestId("first"), 1))
    second = desk.sessions.hold(PermissionRequested(SHOP, 3, RequestId("next"), Plan("Remove a chart."), None))
    desk.clock.advance(4)
    desk.actions.desk_capture(1, 2)
    assert not desk.actions.questions_at_start("desk", 1).presented
    stale = await call(desk, "repeat_decision", request="first", response=original)
    assert "no longer available" in str(stale["says"])
    repeated = await call(desk, "repeat_decision", request="next", response=response(desk, "Repeat Shop."))
    assert "Remove a chart." in str(repeated["says"])
    assert not second.done()
    _ = await call(desk, "answer_plan", request="next", decision="approve", response=response(desk, "Approve it."))
    assert second.result() == Approve("resume")


async def test_the_phone_must_hear_the_current_shop_draft_after_answering_billing(tmp_path: Path) -> None:
    desk = Conversation(tmp_path)
    await start(desk)
    _ = await call(desk, "session_overview", include_quiet=True)
    first = await call(desk, "stage_draft", session="Shop", text=QUESTION, resolutions=[])
    old = desk.actions.offered("desk")
    assert old is not None
    await desk.focus(BILL)
    phone = ClientCall("phone", "first")
    desk.floor.go("phone", phone)
    desk.destination = phone
    assert desk.actions.offered(phone) is None
    assert (await call(desk, "read_draft", played=False))["says"] == first["says"]
    late = desk.spans.readback_receipt(str(desk.calls))
    assert late is not None
    waiting, _ = present(
        desk, BILL, "db", Permission("Edit", {"file_path": "sample.db"}), "Billing wants to edit sample.db. Allow it?",
        played=False,
    )
    late.confirm()
    assert desk.actions.offered(phone) is None
    _ = await call(desk, "repeat_decision", request="db", response=response(desk, "Repeat that."), played=False)
    _ = await call(desk, "answer_permission", request="db", decision="allow", response=response(desk, "Allow it"))
    assert not waiting.done()
    _ = await call(desk, "repeat_decision", request="db", response=response(desk, "Repeat the question."))
    reason = "Ask me before changing the database."
    _ = await call(
        desk, "answer_permission", request="db", decision="deny", message=reason, response=response(desk, f"Deny that. {reason}"),
    )
    assert waiting.result() == Deny(reason)
    assert desk.sessions.pending_drafts[SHOP].words.text == QUESTION
    obsolete = desk.actions.answer(old, "desk", "Send it")
    assert obsolete is not None
    assert (await apply(desk, obsolete)).status == "unwritten"
    assert not desk.terminal.read
    changed = await call(desk, "amend_draft", original="the tests", text="just the unit tests", resolutions=[])
    assert changed["says"] == f"New draft for Shop: {CORRECTED}"
    previous = desk.actions.offered(phone)
    assert previous is not None
    desk.floor.go("desk")
    second = ClientCall("phone", "second")
    desk.floor.go("phone", second)
    desk.destination = second
    assert desk.actions.answer(previous, second, "Send it") is None
    assert (await call(desk, "read_draft"))["says"] == f"Draft for Shop: {CORRECTED}"
    authorized = desk.actions.answer(desk.actions.offered(second), second, "Send it")
    assert authorized is not None
    assert (await apply(desk, authorized)).status == "written"
    assert desk.terminal.read == {desk.shop.fritter: f"{PASTE_START} {CORRECTED}{PASTE_END}\r"}
    assert desk.terminal.recipients == [SHOP]


async def test_a_handoff_retires_queued_and_preparing_sends_but_keeps_a_real_receipt(tmp_path: Path) -> None:
    for phase in ("queued", "preparing", "written"):
        desk = await corrected(tmp_path / phase)
        receipt = confirm(desk)
        if phase == "preparing":
            desk.ready = asyncio.Future()
        if phase == "written":
            desk.answered = asyncio.Future()
        pending = None if phase == "queued" else dispatch(desk, receipt)
        if phase == "preparing":
            await desk.reading
        elif phase == "written":
            await desk.written
        desk.floor.go("phone", ClientCall("phone", phase))
        desk.floor.go("desk")
        if desk.ready is not None:
            desk.ready.set_result(None)
        if desk.answered is not None:
            desk.answered.set_result(None)
        result = await pending if pending is not None else await apply(desk, receipt)
        assert await apply(desk, receipt) == result
        if phase == "written":
            assert result.status == "written"
            assert desk.terminal.recipients == [SHOP]
        else:
            assert result.status == "unwritten"
            assert not desk.terminal.read
            assert desk.sessions.pending_drafts[SHOP].words.text == CORRECTED


async def test_a_desk_answer_captured_before_the_round_trip_cannot_answer_the_same_request(tmp_path: Path) -> None:
    desk = Conversation(tmp_path)
    await start(desk)
    waiting, _ = present(desk, BILL, "edit", Permission("Edit", {}), "Billing. May I edit?")
    answer = response(desk, "Allow it")
    desk.floor.go("phone", ClientCall("phone", "first"))
    desk.floor.go("desk")
    repeated = await call(desk, "repeat_decision", request="edit", response=response(desk, "Repeat that."))
    assert "Billing" in str(repeated["says"])
    _ = await call(desk, "answer_permission", request="edit", decision="allow", response=answer)
    assert not waiting.done()
    _ = await call(desk, "answer_permission", request="edit", decision="allow", response=response(desk, "Allow it"))
    assert waiting.result() == Allow()
