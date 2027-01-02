"""Choose a destination for new prompts without sending anything to the selected session."""

from collections.abc import Awaitable, Callable
from dataclasses import replace
from pathlib import Path

from served import DESK
from test_codex_desktop import SHOP as RECEIPTS
from test_codex_desktop import Chats, join
from test_draft_review import BILL, SHOP, Conversation, call, start

from hands.core.events import Ended, Joined
from hands.core.session import SessionId
from hands.sessions.focus import focused
from hands.sessions.hostreport import HostName, dropped
from hands.voice.sessionpicker import SessionPicker


async def test_click_and_voice_move_one_focus_and_leave_existing_drafts_alone(tmp_path: Path) -> None:
    desk = Conversation(tmp_path)
    await start(desk)
    picker = SessionPicker(desk.home, desk.sessions, desk.hosts, DESK)
    first = await picker.view()
    assert first["clear"] is None
    billing, shop = first["options"]
    assert (billing["label"], shop["label"]) == ("Billing", "Shop")
    assert shop["agent"] == "Claude Code"
    assert await picker.choose(shop["action"]) is None
    assert (await picker.view())["options"][1]["selected"]
    _ = await call(desk, "stage_draft", session="", text="Run tests.", resolutions=[])
    _ = await call(desk, "focus_session", session=BILL)
    switched = await picker.view()
    assert switched["current"] == "Billing"
    assert [row["selected"] for row in switched["options"]] == [True, False]
    _ = await call(desk, "stage_draft", session="", text="Read the logs.", resolutions=[])
    assert switched["clear"]
    assert await picker.choose(switched["clear"]) is None
    assert focused(desk.home) is None
    assert {sid: draft.words.text for sid, draft in desk.sessions.pending_drafts.items()} == {
        SHOP: "Run tests.", BILL: "Read the logs.",
    }
    assert not desk.writes


async def test_a_codex_chat_is_selectable_alongside_claude_in_the_same_project(tmp_path: Path) -> None:
    desk = Conversation(tmp_path)
    chats = Chats(RECEIPTS)
    await join(chats, desk)
    picker = SessionPicker(desk.home, desk.sessions, desk.hosts, DESK)
    before = await picker.view()
    [chat] = [row for row in before["options"] if row["agent"] == "Codex"]
    assert "Receipts" in chat["label"]
    chats.chats[0] = replace(RECEIPTS, status="completed")
    _ = await chats.desktop.refresh()
    desk.report()
    assert await picker.choose(chat["action"]) is None
    assert focused(desk.home) == RECEIPTS.id
    _ = await call(desk, "stage_draft", session="", text="Check the totals.", resolutions=[])
    assert desk.sessions.pending_drafts[RECEIPTS.id].words.text == "Check the totals."
    assert not chats.sent
    assert not chats.reads
    assert not desk.writes


async def test_a_stale_click_cannot_select_a_replacement_or_a_namesake(tmp_path: Path) -> None:
    desk = Conversation(tmp_path)
    await desk.sessions.apply(Joined(desk.shop, "startup"))
    await desk.sessions.apply(Joined(replace(desk.bill, cwd=desk.shop.cwd), "startup"))
    desk.report(HostName("away"))
    picker = SessionPicker(desk.home, desk.sessions, desk.hosts, DESK)
    assert not (await picker.view())["options"]
    desk.report()
    await desk.focus(BILL)
    shop, bill = (await picker.view())["options"]
    assert shop["label"] != bill["label"]
    assert bill["selected"]

    # Force a restart between resolving the click and completing the transcript title read.
    async def restart(sid: SessionId) -> None:
        assert sid == SHOP
        await desk.sessions.apply(Ended(sid, "other"))
        await desk.sessions.apply(Joined(replace(desk.shop, pid=799), "resume"))

    refresh: Callable[[SessionId], Awaitable[None]] = restart
    desk.sessions.attach_title_reader(refresh)
    assert await picker.choose(shop["action"])
    assert focused(desk.home) == BILL
    desk.report()
    assert await picker.choose(shop["action"])
    assert focused(desk.home) == BILL
    desk.hosts.lost(DESK, 1, dropped("offline"))
    unavailable = await picker.view()
    assert not unavailable["options"]
    assert unavailable["clear"]
    assert "no longer available" in unavailable["current"]


async def test_failed_focus_is_visible_and_does_not_show_a_false_selection(tmp_path: Path) -> None:
    desk = Conversation(tmp_path)
    await start(desk)
    desk.home.focus.mkdir(parents=True)
    picker = SessionPicker(desk.home, desk.sessions, desk.hosts, DESK)
    view = await picker.view()
    assert "Couldn’t read" in view["current"]
    assert await picker.choose(view["options"][0]["action"])
    assert not any(row["selected"] for row in (await picker.view())["options"])
