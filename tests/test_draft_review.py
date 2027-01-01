"""Exercise the real voice tools with two local sessions and no terminal or account."""

import asyncio
import json
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import override

from fakechildren import FakeChildren
from faketerminals import FakeFritters
from fixtures.sessionregistry import new_sessions, reader_for
from pipecat.frames.frames import Frame, InterruptionFrame
from pipecat.processors.frame_processor import FrameDirection
from served import DESK, every_act
from test_playback import ended, spoken_line

from hands.brain.mcp import CallSpans
from hands.core.effects import Input, Text, Type
from hands.core.events import Ended, Joined
from hands.core.permissions import SpokenAnswer
from hands.core.place import ReplyTo
from hands.core.session import Membership, SessionId
from hands.sessions.audit import Entry, Record
from hands.sessions.delta import Changes
from hands.sessions.focus import focused
from hands.sessions.home import Home
from hands.sessions.hostaction import Operation, Outcome
from hands.sessions.hostlistener import HostOrder, HostReport
from hands.sessions.hostregistry import HostRegistry
from hands.sessions.hostreport import HostName, HostSnapshot
from hands.sessions.overview import ReadDetail, SessionRef
from hands.sessions.reporter import Reporter
from hands.sessions.terminals import Fritters, SubmitPrompt, Unconfirmed, Untyped
from hands.sessions.wide import root
from hands.virtualclock import VirtualClock
from hands.voice.braindoor import brain_door
from hands.voice.clips import ReplyAddress
from hands.voice.directed import DirectedActions
from hands.voice.floorcontrol import FloorControl
from hands.voice.modelswitch import Switches
from hands.voice.narrator import HeldSummaries
from hands.voice.player import LineFrame, Lines, Player
from hands.voice.refocus import Refocus
from hands.voice.selection import ConversationSelections
from hands.voice.tool import Result, result_of, said_back

SHOP, BILL = SessionId("first"), SessionId("second")
QUESTION = "How do I run the tests? Don't run them."
CORRECTED = "How do I run just the unit tests? Don't run them."


class HeldLines(Lines):
    """Queue the player's output, but leave its arrival at the speaker to the test."""

    def __init__(self, player: Player) -> None:
        super().__init__(player)
        self.held: list[LineFrame] = []

    @override
    async def push_frames(self, frames: Sequence[Frame], direction: FrameDirection = FrameDirection.DOWNSTREAM) -> None:
        assert direction is FrameDirection.DOWNSTREAM
        self._player.queued(frames)
        self.held.extend(frame for frame in frames if isinstance(frame, LineFrame))


class NoHostActions:
    async def act_at(
        self, host: HostName, session: SessionId, epoch: int, operation: Operation, membership: str
    ) -> Outcome:
        raise AssertionError(f"Unexpected host operation {host} {session} {epoch} {operation} {membership}")


class Conversation:
    def __init__(
        self, directory: Path, spans: CallSpans | None = None, *, record: Record | None = None,
        changes: Changes | None = None, floor: FloorControl | None = None,
    ) -> None:
        self.clock = VirtualClock()
        self.home = Home(directory / "desk")
        self.writes: list[Type[Input]] = []
        self.events: list[Entry] = []
        self.reading: asyncio.Future[None] = asyncio.Future()
        self.ready: asyncio.Future[None] | None = None
        self.written: asyncio.Future[None] = asyncio.Future()
        self.answered: asyncio.Future[None] | None = None
        self.replies: dict[SessionId, str] = {}
        self.refusal: Untyped | None = None
        self.uncertain: Unconfirmed | None = None
        self.terminal = FakeFritters({directory / "first.sock": 401, directory / "second.sock": 402})

        async def prepare(effect: Type[Text]) -> SubmitPrompt:
            if not self.reading.done():
                self.reading.set_result(None)
            if self.ready is not None:
                await self.ready
            if self.refusal is not None:
                raise self.refusal
            terminal: Fritters = self.terminal
            write = await terminal.prepare(effect)

            async def submit() -> None:
                await write()
                self.writes.append(effect)
                if not self.written.done():
                    self.written.set_result(None)
                if self.answered is not None:
                    await self.answered
                if self.uncertain is not None:
                    raise self.uncertain

            return submit

        adapter: Callable[[Type[Text]], Awaitable[SubmitPrompt]] = prepare
        self.sessions = new_sessions(
            clock=self.clock, changes=changes, prepare_prompt=adapter, record=self.events.append if record is None else record
        )
        self.hosts = HostRegistry()
        self.reader = reader_for(self.sessions)
        self.reporter = Reporter(self.sessions, asyncio.Event(), self.clock, 5)
        self.spans = spans or CallSpans()
        self.shop = Membership(SHOP, 401, Path("/work/Shop"), directory / "shop.jsonl", directory / "first.sock")
        self.bill = Membership(BILL, 402, Path("/work/Billing"), directory / "billing.jsonl", directory / "second.sock")
        self.destination: ReplyTo = "desk"
        self.floor = floor or FloorControl(self.clock, self.events.append)
        choices = ConversationSelections(
            lambda: self.spans.reply_address().destination, self.floor.when_gone, self.spans.on_selection
        )

        async def read(ref: SessionRef) -> Result:
            session = self.reporter.standing()[ref["session_id"]]
            return {
                "ref": ref,
                "kind": "standing",
                "host_membership": session.generation,
                "text": self.replies.get(session.id, f"Reading {session.id}"),
            }

        details: ReadDetail = read

        self.actions = DirectedActions(
            self.spans.reply_address,
            self.floor.when_gone,
            choices.for_destination,
            self.spans.on_readback,
            self.hosts,
            details,
            NoHostActions(),
            self.clock,
            sessions=self.sessions,
            listener=lambda: self.floor.gate.listener,
        )
        self.floor.on_departure(self.actions.departed)
        self.player = Player(lambda _: None, self.spans.reply_address, replaying=self.actions.replaying)
        self.focus = Refocus(self.sessions, self.home, lambda _: None)
        door = brain_door(self.sessions, self.home, self.player, self.focus, lambda: None, Switches(self.player))
        self.held = HeldSummaries()
        self.children = FakeChildren(self.clock)
        acts = every_act(
            self.sessions,
            self.home,
            self.hosts.snapshot,
            held_summaries=self.held,
            children=self.children,
            read_detail=details,
            current_selection=choices.current,
            local_host=DESK,
            directed=self.actions,
            player=self.player,
        )
        self.tools = {served.tool.name: served.tool for served in door.serve(acts)}
        self.calls = 0

    def report(self, host: HostName = DESK) -> None:
        self.hosts.reported(
            HostReport(
                host,
                HostOrder(1, self.hosts.revision),
                self.clock.wall(),
                HostSnapshot(tuple(self.reporter.standing().values())),
            )
        )


async def start(desk: Conversation) -> None:
    for member in (desk.shop, desk.bill):
        await desk.sessions.apply(Joined(member, "startup"))
    await desk.reader.read()
    desk.report()


async def call(
    desk: Conversation, tool: str, *, played: bool = True, response: SpokenAnswer | None = None, **arguments: object
) -> Result:
    desk.calls += 1
    name = str(desk.calls)
    desk.spans.opened(name, root(desk.clock), ReplyAddress(desk.destination, name, answer=response))
    with desk.spans.running(name):
        result = result_of(await desk.tools[tool].body(**arguments))
    if played and (receipt := desk.spans.readback_receipt(name)):
        receipt.confirm()
    return result


async def test_correct_only_the_question_after_another_project_took_focus(tmp_path: Path) -> None:
    desk = Conversation(tmp_path)
    await start(desk)
    before = desk.sessions.live_sessions()
    assert "Shop" in str((await call(desk, "session_overview", include_quiet=True))["says"])
    first = await call(desk, "stage_draft", session="Shop", text=QUESTION, resolutions=[], played=False)
    assert first["says"] == f"Draft for Shop: {QUESTION}"
    assert desk.sessions.pending_drafts[SHOP].words.text == QUESTION
    assert not desk.writes
    await desk.focus(BILL)
    assert (await call(desk, "read_draft"))["says"] == first["says"]
    edited = await call(desk, "amend_draft", original="the tests", text="just the unit tests", resolutions=[])
    assert edited["says"] == f"New draft for Shop: {CORRECTED}"
    assert desk.sessions.pending_drafts[SHOP].words.text == CORRECTED
    assert focused(desk.home) == BILL
    assert not desk.writes
    assert desk.sessions.live_sessions() == before

    more = await call(desk, "amend_draft", draft="Shop", original="unit", text="three unit", resolutions=[])
    assert more["says"] == "New draft for Shop: How do I run just the three unit tests? Don't run them."
    last = await call(desk, "amend_draft", draft="Shop", original="Don't", text="Never", resolutions=[], played=False)
    assert last["says"] == "New draft for Shop: How do I run just the three unit tests? Never run them."
    delayed = said_back(last)
    assert delayed is not None
    desk.player.handed(spoken_line(delayed))
    desk.player.played(InterruptionFrame())
    output = HeldLines(desk.player)
    desk.player.lines = output
    _ = await call(desk, "repeat")
    [repeated] = output.held
    assert repeated.line == delayed
    assert (await call(desk, "discard_draft"))["says"] == "Discarded the draft for Shop."
    # The output transport finishes the queued readback only after discard.
    desk.player.handed(spoken_line(repeated.line))
    desk.player.played(ended(repeated.line.text))
    assert "error" in await call(desk, "read_draft")
    assert "error" in await call(desk, "amend_draft", text="never", resolutions=[])
    assert "send_draft" not in desk.tools
    assert not desk.sessions.pending_drafts
    assert not desk.writes
    assert desk.sessions.live_sessions() == before


async def test_which_draft_never_means_the_project_that_just_took_focus(tmp_path: Path) -> None:
    desk = Conversation(tmp_path)
    await start(desk)
    _ = await call(desk, "stage_draft", session=SHOP, text=QUESTION, resolutions=[])
    _ = await call(desk, "stage_draft", session=BILL, text="List the invoices.", resolutions=[])
    await desk.focus(BILL)
    pending = desk.sessions.pending_drafts
    question = await call(desk, "amend_draft", original="the tests", text="just the unit tests", resolutions=[])
    assert question["says"] == "Which draft, Shop, or Billing?"
    assert desk.sessions.pending_drafts == pending
    assert "Which draft" in str((await call(desk, "discard_draft"))["says"])
    _ = await call(desk, "amend_draft", draft="Shop", original="the tests", text="just the unit tests", resolutions=[])
    assert desk.sessions.pending_drafts[SHOP].words.text == CORRECTED
    _ = await call(desk, "discard_draft", draft="Shop")
    assert "send_draft" not in desk.tools
    assert "error" in await call(desk, "amend_draft", text="new question", resolutions=[])
    assert desk.sessions.pending_drafts == {BILL: pending[BILL]}
    assert not desk.writes


async def test_a_numbered_name_is_kept_on_every_readback(tmp_path: Path) -> None:
    desk = Conversation(tmp_path)
    _ = desk.bill.transcript.write_text(
        json.dumps({"type": "custom-title", "customTitle": "Shop", "sessionId": BILL}, separators=(",", ":")) + "\n"
    )
    await start(desk)
    overview = await call(desk, "session_overview", include_quiet=True)
    assert "choice 2, Shop" in str(overview["says"])
    question = await call(desk, "stage_draft", session="Shop", text=QUESTION, resolutions=[])
    assert "Which session" in str(question["says"])
    assert not desk.sessions.pending_drafts
    staged = await call(desk, "stage_draft", session="choice two Shop", text=QUESTION, resolutions=[])
    assert staged["says"] == f"Draft for choice 2, Shop: {QUESTION}"
    await desk.focus(BILL)
    edited = await call(desk, "amend_draft", draft="choice 2 Shop", text="unit tests", original="tests", resolutions=[])
    assert edited["says"] == f"New draft for choice 2, Shop: {QUESTION.replace('tests', 'unit tests')}"
    assert (await call(desk, "read_draft", draft="choice two"))[
        "says"
    ] == f"Draft for choice 2, Shop: {QUESTION.replace('tests', 'unit tests')}"
    assert list(desk.sessions.pending_drafts) == [SHOP]
    assert not desk.writes


async def test_compaction_keeps_the_draft_but_a_replacement_cannot_inherit_it(tmp_path: Path) -> None:
    desk = Conversation(tmp_path)
    await start(desk)
    _ = await call(desk, "session_overview", include_quiet=True)
    _ = await call(desk, "stage_draft", session="Shop", text=QUESTION, resolutions=[])
    await desk.sessions.apply(Joined(desk.shop, "compact"))
    assert (await call(desk, "read_draft"))["says"] == f"Draft for Shop: {QUESTION}"
    await desk.sessions.apply(Ended(SHOP, "other"))
    assert "ended" in str((await call(desk, "read_draft"))["error"])
    assert "ended" in str((await call(desk, "amend_draft", original="missing", text="new", resolutions=[]))["error"])
    await desk.sessions.apply(Joined(replace(desk.shop, pid=991), "resume"))
    assert "error" in await call(desk, "stage_draft", session="Shop", text="new", resolutions=[])
    assert "ended" in str((await call(desk, "amend_draft", text="new", resolutions=[]))["error"])
    assert "send_draft" not in desk.tools
    assert (await call(desk, "discard_draft"))["says"] == "Discarded the draft for Shop."
    assert not desk.sessions.pending_drafts
    assert not desk.writes


async def test_a_remote_offer_with_the_same_id_cannot_stage_for_the_local_project(tmp_path: Path) -> None:
    desk = Conversation(tmp_path)
    await desk.sessions.apply(Joined(desk.shop, "startup"))
    desk.report(HostName("away"))
    _ = await call(desk, "session_overview", include_quiet=True)
    assert "another host" in str(
        (await call(desk, "stage_draft", session="Shop", text=QUESTION, resolutions=[]))["error"]
    )
    assert not desk.sessions.pending_drafts
    assert not desk.writes


async def test_an_edit_must_address_one_passage_and_keeps_unaffected_spelling(tmp_path: Path) -> None:
    desk = Conversation(tmp_path)
    await start(desk)
    prompt = "Compare 3 tests with 3 checks in Parser.ts. Don't run them."
    _ = await call(
        desk, "stage_draft", session=SHOP, text=prompt, resolutions=[{"heard": "parser", "meant": "Parser.ts"}]
    )
    before = desk.sessions.pending_drafts[SHOP]
    for fragment in ("3", "five"):
        assert "error" in await call(desk, "amend_draft", original=fragment, text="4", resolutions=[])
        assert desk.sessions.pending_drafts[SHOP] == before
    spoken = await call(desk, "amend_draft", original="3 tests", text="4 tests", resolutions=[])
    after = desk.sessions.pending_drafts[SHOP]
    assert after.words.resolutions == before.words.resolutions
    assert after.words.text == "Compare 4 tests with 3 checks in Parser.ts. Don't run them."
    assert "4 tests" in str(spoken["says"])
    assert not desk.writes

    _ = await call(
        desk,
        "amend_draft",
        original="Parser.ts",
        text="Parser.tsx",
        resolutions=[{"heard": "parser", "meant": "Parser.tsx"}],
    )
    reread = await call(desk, "read_draft")
    assert str(reread["says"]).count("reading 'parser'") == 1
    assert [r.meant for r in desk.sessions.pending_drafts[SHOP].words.resolutions] == ["Parser.tsx"]


async def test_a_closed_project_and_its_namesake_have_independently_addressable_drafts(tmp_path: Path) -> None:
    desk = Conversation(tmp_path)
    await desk.sessions.apply(Joined(desk.shop, "startup"))
    _ = await call(desk, "stage_draft", session=SHOP, text=QUESTION, resolutions=[])
    await desk.sessions.apply(Ended(SHOP, "other"))
    await desk.sessions.apply(Joined(replace(desk.bill, cwd=desk.shop.cwd), "startup"))
    desk.report()
    _ = await call(desk, "session_overview", include_quiet=True)
    _ = await call(desk, "stage_draft", session="Shop", text="What changed?", resolutions=[])
    question = await call(desk, "discard_draft", draft="Shop")
    assert question["says"] == "Which draft, draft 1 for Shop, now closed, or draft 2 for Shop?"
    assert "ended" in str((await call(desk, "read_draft", draft="draft one"))["error"])
    assert "What changed?" in str((await call(desk, "read_draft", draft="draft two for Shop"))["says"])
    removed = await call(desk, "discard_draft", draft="draft one")
    assert removed["says"] == "Discarded the draft for Shop, draft 1."
    assert list(desk.sessions.pending_drafts) == [BILL]
    assert "error" in await call(desk, "discard_draft", draft="draft one")
    edited = await call(desk, "amend_draft", draft="draft two", original="changed", text="failed", resolutions=[])
    assert edited["says"] == "New draft for Shop, draft 2: What failed?"
    assert not desk.writes


async def test_a_refused_stage_leaves_the_selected_project_in_place(tmp_path: Path) -> None:
    desk = Conversation(tmp_path)
    await start(desk)
    _ = await call(desk, "session_overview", include_quiet=True)
    chosen = await call(desk, "follow_session", which="listed", name="Billing")
    assert chosen["text"] == f"Reading {BILL}"
    assert "error" in await call(desk, "stage_draft", session="Shop", text=" ", resolutions=[])
    assert (await call(desk, "follow_session", which="selected"))["text"] == chosen["text"]
    assert not desk.sessions.pending_drafts
    assert not desk.writes


async def test_a_typed_discard_does_not_redirect_a_later_correction(tmp_path: Path) -> None:
    desk = Conversation(tmp_path)
    await start(desk)
    desk.destination = "conversation"
    _ = await call(desk, "stage_draft", session=SHOP, text=QUESTION, resolutions=[])
    _ = await call(desk, "stage_draft", session=BILL, text="What changed?", resolutions=[])
    _ = await call(desk, "discard_draft", draft=SHOP)
    assert "error" in await call(desk, "amend_draft", text="New words", resolutions=[])
    assert desk.sessions.pending_drafts[BILL].words.text == "What changed?"
    assert not desk.writes


async def test_numbered_drafts_are_bound_by_playback_and_never_reassigned_by_staging(tmp_path: Path) -> None:
    desk = Conversation(tmp_path)
    await desk.sessions.apply(Joined(desk.shop, "startup"))
    await desk.sessions.apply(Joined(replace(desk.bill, cwd=desk.shop.cwd), "startup"))
    for project in (SHOP, BILL):
        _ = await call(desk, "stage_draft", session=project, text=QUESTION, resolutions=[])
    _ = await call(desk, "read_draft", draft="Shop", played=False)
    assert "error" in await call(desk, "discard_draft", draft="draft two")
    _ = await call(desk, "read_draft", draft="Shop")
    assert "draft 2" in str((await call(desk, "read_draft", draft="draft two"))["says"])
    _ = await call(desk, "discard_draft", draft="draft two")
    assert list(desk.sessions.pending_drafts) == [SHOP]
    _ = await call(desk, "stage_draft", session=BILL, text="A replacement.", resolutions=[])
    assert "error" in await call(desk, "discard_draft", draft="draft two")
    assert desk.sessions.pending_drafts[BILL].words.text == "A replacement."
    assert not desk.writes


async def test_a_replayed_clarification_keeps_the_survivor_and_offers_the_new_draft(tmp_path: Path) -> None:
    desk = Conversation(tmp_path)
    await desk.sessions.apply(Joined(desk.shop, "startup"))
    await desk.sessions.apply(Joined(replace(desk.bill, cwd=desk.shop.cwd), "startup"))
    for project in (SHOP, BILL):
        _ = await call(desk, "stage_draft", session=project, text=QUESTION, resolutions=[])
    _ = await call(desk, "read_draft", draft="Shop")
    _ = await call(desk, "discard_draft", draft="draft one")
    _ = await call(desk, "stage_draft", session=SHOP, text="A different question.", resolutions=[])
    await desk.sessions.apply(Ended(SHOP, "other"))
    question = said_back(await call(desk, "discard_draft", draft="Shop", played=False))
    assert question is not None
    assert question.text == "Which draft, draft 2 for Shop, or draft 3 for Shop, now closed?"
    original = replace(question, receipt=desk.spans.readback_receipt(str(desk.calls)))
    desk.player.handed(spoken_line(original))
    desk.player.played(InterruptionFrame())
    output = HeldLines(desk.player)
    desk.player.lines = output
    _ = await call(desk, "repeat")
    [repeated] = output.held
    assert repeated.line.text == original.text
    assert repeated.receipt is not None
    repeated.receipt.confirm()
    removed = await call(desk, "discard_draft", draft="draft three")
    assert removed["says"] == "Discarded the draft for Shop, draft 3."
    assert list(desk.sessions.pending_drafts) == [BILL]
    assert (await call(desk, "read_draft", draft="draft two"))["says"] == f"Draft for Shop, draft 2: {QUESTION}"
    assert not desk.writes


async def test_a_new_project_name_uses_the_full_inventory_after_a_draft_clarification(tmp_path: Path) -> None:
    desk = Conversation(tmp_path)
    third = replace(
        desk.bill, id=SessionId("third"), pid=403, transcript=tmp_path / "fees.jsonl", fritter=tmp_path / "third.sock"
    )
    for project, title in ((desk.bill, "Shop"), (third, "Fees")):
        _ = project.transcript.write_text(
            json.dumps({"type": "custom-title", "customTitle": title, "sessionId": project.id}, separators=(",", ":"))
            + "\n"
        )
    await desk.sessions.apply(Joined(third, "startup"))
    await start(desk)
    overview = await call(desk, "session_overview", include_quiet=True)
    assert "choice 3, Shop" in str(overview["says"])
    for name in ("Shop", "Billing"):
        offered = await call(desk, "stage_draft", session=name, text=QUESTION, resolutions=[])
        assert "Which session" in str(offered["says"])
        if name == "Shop":
            _ = await call(desk, "stage_draft", session="choice three Shop", text=QUESTION, resolutions=[])
    assert list(desk.sessions.pending_drafts) == [SHOP]
    assert not desk.writes


async def test_an_edit_retires_a_spoken_spelling_when_the_phrase_is_removed(tmp_path: Path) -> None:
    desk = Conversation(tmp_path)
    await start(desk)
    _ = await call(
        desk,
        "stage_draft",
        session=SHOP,
        text="Use the token helper",
        resolutions=[{"heard": "token helper", "meant": "tokenHelper.ts"}],
    )
    _ = await call(desk, "amend_draft", original="token helper", text="parser", resolutions=[])
    assert (await call(desk, "read_draft"))["says"] == "Draft for Shop: Use the parser"
