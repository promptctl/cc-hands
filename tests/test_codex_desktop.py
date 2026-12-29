"""A speaker following Desktop work alongside Claude Code and sending one reviewed follow-up."""

import asyncio
import json
import sqlite3
from collections.abc import Awaitable, Callable
from contextlib import closing
from dataclasses import replace
from pathlib import Path

from fakechildren import NOT_THERE, FakeChildren, exited
from fakeprocesses import FakeProcesses, Running
from faketerminals import FakeFritters
from test_draft_review import BILL, Conversation, call, start
from test_draft_submission import apply, confirm, dispatch

from hands.core.drafts import Queued
from hands.core.effects import MaybeTyped, NotTyped
from hands.core.session import PromptText
from hands.daemon.diagnostics import project_list
from hands.sessions import codex
from hands.sessions.audit import AuditLog
from hands.sessions.codex import queue_prompt
from hands.sessions.focus import focused
from hands.sessions.home import Home
from hands.sessions.recall import recall
from hands.virtualclock import VirtualClock
from hands.voice.vocabulary import Vocabulary

BINARY = Path("/Applications/ChatGPT.app/Contents/Resources/codex-cli/CodexCLI.app/Contents/MacOS/codex")
SERVER = codex.Server(BINARY, Path("/Users/reader/.codex"), 10)
SHOP = codex.Chat(SERVER, "00000000-0000-0000-0000-000000000001", Path("/work/Shop"), "Receipts", "inProgress")
OTHER = replace(SHOP, thread="00000000-0000-0000-0000-000000000002", title="Refunds", status="completed")


class Chats:
    def __init__(self, *chats: codex.Chat) -> None:
        self.chats = list(chats)
        self.busy = False
        self.empty = False
        self.sent: list[tuple[codex.Chat, str]] = []
        self.queued: asyncio.Future[None] = asyncio.Future()
        self.receipt: asyncio.Future[None] = asyncio.Future()
        self.reads: list[tuple[codex.Chat, bool, str]] = []

        async def submit(chat: codex.Chat, text: PromptText) -> codex.QueueResult:
            self.sent.append((chat, text))
            self.queued.set_result(None)
            await self.receipt
            return Queued(chat.id)

        enqueue: Callable[[codex.Chat, PromptText], Awaitable[codex.QueueResult]] = submit
        self.desktop: codex.Conversations = codex.Desktop(self.discover, enqueue, lambda: None, self.read)

    def discover(self) -> list[codex.Chat]:
        if self.busy:
            raise sqlite3.OperationalError("database is busy")
        return self.chats.copy()

    def read(self, chat: codex.Chat, *, completed: bool, answer: str) -> codex.Reading | None:
        if self.empty:
            return None
        self.reads.append((chat, completed, answer))
        return codex.Reading("answer-1", "All receipts match." if completed else "Checking the totals.")


async def join(chats: Chats, desk: Conversation) -> None:
    desk.sessions.desktop = chats.desktop
    _ = await chats.desktop.refresh()
    await start(desk)


async def test_mixed_project_selection_reading_and_corrected_submission(tmp_path: Path) -> None:
    history = tmp_path / "audit"
    log = AuditLog(history, VirtualClock().wall)
    desk = Conversation(tmp_path, record=log.record)
    chats = Chats(SHOP, OTHER)
    await join(chats, desk)
    all_open = await call(desk, "session_overview", include_quiet=True)
    assert "Billing" in str(all_open["says"])
    ambiguous = await call(desk, "stage_draft", session="Shop", text="Recheck.", resolutions=[])
    assert "Which session" in str(ambiguous["says"])
    assert not desk.sessions.pending_drafts
    listed = str((await call(desk, "session_overview", include_quiet=True, agent="codex"))["says"])
    assert "Receipts" in listed
    assert "Refunds" in listed
    assert "Billing" not in listed
    assert not chats.reads
    reply = await call(desk, "follow_session", which="listed", name="Receipts", question="answer")
    assert reply["turn"] == "All receipts match."
    assert chats.reads == [(SHOP, True, "")]
    now = await call(desk, "read_session", session=SHOP.id)
    assert now["turn"] == "Checking the totals."
    assert now["now"] == "working"
    _ = await call(desk, "focus_session", session=SHOP.id)
    assert focused(desk.home) == SHOP.id
    draft = await call(desk, "stage_draft", session="", text="Recheck all lines.", resolutions=[])
    assert "Receipts" in str(draft["says"])
    await desk.focus(BILL)
    _ = await call(desk, "amend_draft", original="all", text="the last two", resolutions=[])
    assert not chats.sent
    chats.chats[0] = replace(SHOP, status="completed")
    receipt = confirm(desk)
    sending = dispatch(desk, receipt)
    await chats.queued
    [before] = recall(history, (), 2, kind="sent").moments
    assert before.uncertain
    repeated = dispatch(desk, confirm(desk))
    chats.receipt.set_result(None)
    result = await sending
    assert result == await repeated
    assert "Queued" in result.message
    assert "Receipts" in result.message
    assert chats.sent == [(chats.chats[0], "Recheck the last two lines.")]
    [after] = recall(history, (), 2, kind="sent").moments
    assert after.text == "Recheck the last two lines."
    assert after.heading.startswith("queued for ")
    assert "Receipts" in after.heading
    assert not after.uncertain
    assert not desk.sessions.pending_drafts
    assert not desk.writes


async def test_closed_or_reopened_thread_cannot_inherit_an_old_confirmation(tmp_path: Path) -> None:
    desk = Conversation(tmp_path)
    chats = Chats(SHOP)
    await join(chats, desk)
    _ = await call(desk, "stage_draft", session=SHOP.id, text="Recheck.", resolutions=[])
    receipt = confirm(desk)
    chats.chats.clear()
    _ = await chats.desktop.refresh()
    chats.chats.append(SHOP)
    chats.receipt.set_result(None)
    _ = await apply(desk, receipt)
    assert not chats.sent
    assert not desk.writes
    discarded = await call(desk, "discard_draft", draft=SHOP.id)
    assert "Discarded" in str(discarded["says"])


async def test_send_rechecks_desktop_even_before_its_next_poll(tmp_path: Path) -> None:
    desk = Conversation(tmp_path)
    chats = Chats(SHOP)
    await join(chats, desk)
    _ = await call(desk, "stage_draft", session=SHOP.id, text="Recheck.", resolutions=[])
    chats.chats.clear()
    chats.receipt.set_result(None)
    _ = await apply(desk, confirm(desk))
    assert not chats.sent
    assert not desk.writes
    desk.report()
    empty = await call(desk, "session_overview", agent="codex", include_quiet=True)
    assert "Codex Desktop" in str(empty["says"])
    assert "Claude" not in str(empty["says"])
    listed = await call(desk, "list_sessions")
    assert "Billing" in str(listed)
    assert "Receipts" not in str(listed)


async def test_busy_scan_keeps_the_draft_and_rename_preserves_the_target(tmp_path: Path) -> None:
    desk = Conversation(tmp_path)
    chats = Chats(SHOP)
    await join(chats, desk)
    _ = await call(desk, "stage_draft", session=SHOP.id, text="Check.", resolutions=[])
    version = desk.sessions.pending_drafts[SHOP.id]
    chats.busy = True
    refused = await apply(desk, confirm(desk))
    assert "saved" in refused.message
    assert not chats.sent
    assert desk.sessions.pending_drafts[SHOP.id] is version
    chats.busy = False
    chats.chats[0] = replace(SHOP, title="Today's receipts")
    assert await chats.desktop.refresh()
    desk.report()
    _ = await call(desk, "read_draft")
    chats.receipt.set_result(None)
    _ = await apply(desk, confirm(desk))
    assert chats.sent == [(chats.chats[0], "Check.")]


async def test_new_chat_names_prime_speech_and_working_is_a_normal_answer(tmp_path: Path) -> None:
    desk = Conversation(tmp_path)
    chats = Chats(SHOP, OTHER)
    chats.empty = True
    await join(chats, desk)
    prompt = await Vocabulary(desk.sessions, desk.children, desk.home, {}, desk.events.append)()
    assert prompt
    assert "Receipts" in prompt
    assert "Refunds" in prompt
    reply = await call(desk, "tell_turn", session=SHOP.id)
    assert reply["working"] is True
    assert "error" not in reply
    for tool in ("read_screen", "interrupt_session"):
        answer = await call(desk, tool, session=SHOP.id)
        assert "Codex Desktop" in str(answer["error"])
    assert not desk.writes


async def test_queue_receipt_identifies_the_actual_target_and_preserves_exact_text() -> None:
    text = PromptText("--literal 'quote'\nand a second line")
    for response, expected in (
        (exited(0, f"Queued message abc-123 for thread {SHOP.thread}.\n".encode()), Queued),
        (exited(0, f"Queued message abc-123 for thread {OTHER.thread}.\n".encode()), MaybeTyped),
        (exited(1), MaybeTyped),
        (NOT_THERE, NotTyped),
    ):
        children = FakeChildren(VirtualClock(), {str(BINARY): response})
        result = await queue_prompt(SHOP, text, children, {"PATH": "/bin"})
        assert isinstance(result, expected)
        [command] = children.asked
        assert command.argv == (str(BINARY), "queue", "--thread", SHOP.thread, f"--message={text}")
        assert command.env == {"PATH": "/bin", "CODEX_HOME": str(SERVER.home)}


def test_loaded_user_threads_and_visible_replies_only(tmp_path: Path) -> None:
    home = tmp_path / ".codex"
    home.mkdir()
    state = home / "state_5.sqlite"
    history = home / "thread_history_1.sqlite"
    tid = SHOP.thread
    with closing(sqlite3.connect(state)) as db:
        _ = db.execute(
            """CREATE TABLE threads(id, cwd, name, title, archived, originator, source, thread_source, recency_at_ms)"""
        )
        for n, origin, kind, archived in (
            (1, "Codex Desktop", "user", 0),
            (2, "Codex Desktop", "user", 0),
            (3, "Codex Desktop", "subagent", 0),
            (4, "codex_cli_rs", "user", 0),
            (5, "Codex Desktop", "user", 1),
            (6, "Codex Desktop", "voice_chat", 0),
        ):
            _ = db.execute(
                "INSERT INTO threads VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    f"00000000-0000-0000-0000-{n:012}",
                    str(SHOP.project),
                    SHOP.title,
                    "old",
                    archived,
                    origin,
                    "vscode",
                    kind,
                    n,
                ),
            )
        db.commit()
    with closing(sqlite3.connect(history)) as db:
        _ = db.execute("CREATE TABLE thread_turns(thread_id, turn_id, status, final_agent_item_id, rollout_ordinal)")
        _ = db.execute("CREATE TABLE thread_items(thread_id, turn_id, item_type, item_id, item_json, rollout_ordinal)")
        _ = db.executemany(
            "INSERT INTO thread_turns VALUES (?, ?, ?, ?, ?)",
            [(tid, "first", "completed", "a", 1), (tid, "next", "inProgress", None, 2)],
        )
        for i, (turn, kind, words) in enumerate(
            (
                ("first", "agentMessage", "Done."),
                ("next", "agentMessage", "Adding totals."),
                ("next", "reasoning", "Private"),
                ("next", "commandExecution", "Tool output"),
            )
        ):
            _ = db.execute(
                "INSERT INTO thread_items VALUES (?, ?, ?, ?, ?, ?)",
                (tid, turn, kind, "a", json.dumps({"type": kind, "text": words}), i),
            )
        db.commit()
    locks = {home / "thread-writer-locks" / f"00000000-0000-0000-0000-{n:012}.lock" for n in (1, 3, 4, 5, 6)}
    process = Running(
        45,
        path=BINARY,
        start=10,
        environment={"HOME": str(tmp_path)},
        arguments=("-c", "flag", "app-server"),
        files=frozenset({state, history, *locks}),
    )
    processes = FakeProcesses({45: process})
    assert not codex.scan(processes, tmp_path / "elsewhere")
    [chat] = codex.scan(processes, tmp_path)
    assert chat == replace(SHOP, server=replace(SERVER, home=home))
    projects = project_list(
        Home(tmp_path / "hands", application=True), processes, FakeFritters().inspect, account=tmp_path
    )
    assert projects.example == chat.label
    assert "Codex, Receipts · Connected · working" in projects.detail
    assert codex.read(chat) == codex.Reading("next", "Adding totals.")
    assert codex.read(chat, completed=True) == codex.Reading("first", "Done.")
    assert codex.read(chat, completed=True, answer="missing") is None
    processes.add(replace(process, path=Path("/opt/bin/codex")))
    assert not codex.scan(processes, tmp_path)
