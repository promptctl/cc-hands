"""Drive the desk and remote follow-up tools against two hosts without opening a voice or network device."""

import asyncio
from dataclasses import replace
from pathlib import Path

from fixtures.sessionregistry import new_sessions
from served import served_tools

from hands.brain.mcp import CallSpans
from hands.core.place import ClientCall
from hands.core.session import SessionId
from hands.core.standing import AtRest
from hands.sessions.audit import Entry
from hands.sessions.focus import focused, set_focus
from hands.sessions.home import Home
from hands.sessions.hostaction import Operation, Outcome
from hands.sessions.hostdetail import Detail
from hands.sessions.hostlistener import HostOrder, HostReport
from hands.sessions.hostregistry import HostRegistry
from hands.sessions.hostreport import HostName, HostSession, HostSnapshot, StatusDialog, dropped
from hands.sessions.overview import SessionRef, selected_reader
from hands.sessions.wide import root
from hands.virtualclock import VirtualClock
from hands.voice.braindoor import brain_door
from hands.voice.clips import ReplyAddress
from hands.voice.directed import DirectedActions, SpokenActions, directed_tools
from hands.voice.modelswitch import Switches
from hands.voice.player import Player
from hands.voice.refocus import Refocus
from hands.voice.selection import (
    ConversationSelections,
    follow_session_tool,
    session_detail_tool,
    session_overview_tool,
)
from hands.voice.tool import Result, result_of, said_back

EAST, WEST = HostName("east"), HostName("west")
WAIT = HostSession(SessionId("same"), Path("/src/site"), "review", StatusDialog("permission prompt"))
IDLE = replace(WAIT, standing=AtRest())


class Hosts:
    def __init__(self) -> None:
        self.clock = VirtualClock()
        self.registry = HostRegistry()
        self.epochs = {EAST: 1, WEST: 2}
        self.reads: list[SessionRef] = []
        self.member = "host-member"
        self.hold: asyncio.Future[None] | None = None
        self.reading: asyncio.Future[None] = asyncio.get_running_loop().create_future()

    def report(self, host: HostName, sequence: int, *sessions: HostSession) -> None:
        epoch = self.epochs[host]
        self.registry.reported(HostReport(host, HostOrder(epoch, sequence), self.clock.wall(), HostSnapshot(sessions)))

    def admitted_at(self, host: HostName, epoch: int) -> bool:
        return epoch == self.epochs[host]

    async def read_at(self, host: HostName, session: SessionId, epoch: int) -> Detail:
        assert self.admitted_at(host, epoch)
        self.reads.append(SessionRef(host=host, session_id=session))
        if self.hold is not None:
            if not self.reading.done():
                self.reading.set_result(None)
            await self.hold
        return Detail("dialog", f"{host} asks about {session}", membership=self.member)


async def test_follow_the_wait_then_reread_the_same_ref_as_the_overview_changes(tmp_path: Path) -> None:
    hosts = Hosts()
    hosts.report(EAST, 0, IDLE)
    hosts.report(WEST, 0, WAIT)
    home = Home(tmp_path)
    set_focus(home, SessionId("editor"))
    spans = CallSpans()
    spans.opened("desk", root(hosts.clock), ReplyAddress("desk"))
    selections = ConversationSelections(
        lambda: spans.reply_address().destination, lambda _: asyncio.Future(), lambda heard: heard()
    )
    show = session_overview_tool(hosts.registry.snapshot, selections.current)
    follow = follow_session_tool(
        selected_reader(hosts.registry, hosts, hosts.clock), selections.current, hosts.registry.snapshot
    )
    with spans.running("desk"):
        said = await show.body()
        assert "site, review on west" in str(said["says"])
        assert "1 other session" in str(said["says"])
        assert (await follow.body(which="waiting"))["text"] == "west asks about same"
        hosts.report(EAST, 1, WAIT)
        said = await show.body()
        words = str(said["says"])
        assert words.index("on east") < words.index("on west")
        assert (await follow.body(which="selected"))["text"] == "west asks about same"
        question = await follow.body(which="waiting")
        assert question["says"] == "Which session, site, review on east, or site, review on west?"
        assert await follow.body(which="listed", host="elsewhere") == question
        assert await follow.body(which="selected") == question
        assert len(hosts.reads) == 2
        hosts.report(EAST, 2, IDLE)
        assert (await follow.body(which="listed", position=1))["text"] == "east asks about same"
        hosts.registry.lost(EAST, 1, dropped("gone"))
        stale = await follow.body(which="selected")
        assert stale["kind"] == "stale"
        assert stale["observed_at"] == hosts.clock.wall().isoformat()
        hosts.epochs[EAST] = 3
        hosts.report(EAST, 0)
        assert (await follow.body(which="selected"))["kind"] == "absent"
    assert focused(home) == SessionId("editor")
    assert [ref["host"] for ref in hosts.reads] == [WEST, WEST, EAST]


async def test_desk_and_successive_calls_keep_their_own_choices_during_a_read() -> None:
    hosts = Hosts()
    hosts.report(EAST, 0, WAIT, replace(WAIT, id=SessionId("also")))
    hosts.report(WEST, 0, WAIT)
    spans = CallSpans()
    a, b = ClientCall("phone", "a"), ClientCall("phone", "b")
    lives = {call: asyncio.get_running_loop().create_future() for call in (a, b)}
    for key, address in (("desk", ReplyAddress("desk")), ("first", ReplyAddress(a)), ("next", ReplyAddress(b))):
        spans.opened(key, root(hosts.clock), address)
    selections = ConversationSelections(
        lambda: spans.reply_address().destination, lives.__getitem__, lambda heard: heard()
    )
    show = session_overview_tool(hosts.registry.snapshot, selections.current)
    follow = follow_session_tool(
        selected_reader(hosts.registry, hosts, hosts.clock), selections.current, hosts.registry.snapshot
    )
    with spans.running("desk"):
        await show.body()
        assert (await follow.body(which="listed", host="west"))["text"] == "west asks about same"
    with spans.running("first"):
        assert "error" in await follow.body(which="selected")
        await show.body()
        asked = await follow.body(which="listed", name="review", host="east")
        assert "on east, session 1, or site, review on east, session 2?" in str(asked["says"])
        hosts.hold = asyncio.get_running_loop().create_future()
        old = asyncio.ensure_future(follow.body(which="listed", position=2))
        await hosts.reading
        lives[a].set_result(None)
        assert "error" in await follow.body(which="selected")
    with spans.running("next"):
        assert "error" in await follow.body(which="selected")
        await show.body()
        hosts.hold.set_result(None)
        assert (await old)["text"] == "east asks about same"
        assert "error" in await follow.body(which="selected")
    with spans.running("desk"):
        assert (await follow.body(which="selected"))["text"] == "west asks about same"
    assert said_back(await show.body()) is None
    assert "error" in await follow.body(which="selected")


async def test_ordinals_follow_delivery_and_an_explicit_read_becomes_the_followup() -> None:
    hosts = Hosts()
    hosts.report(EAST, 0, replace(WAIT, name="alpha"))
    hosts.report(WEST, 0, replace(WAIT, name="bravo"))
    spans = CallSpans()
    selections = ConversationSelections(
        lambda: spans.reply_address().destination, lambda _: asyncio.Future(), spans.on_selection
    )
    read = selected_reader(hosts.registry, hosts, hosts.clock)
    show = session_overview_tool(hosts.registry.snapshot, selections.current)
    follow = follow_session_tool(read, selections.current, hosts.registry.snapshot)
    explicit = session_detail_tool(read, selections.current)
    spans.opened("first", root(hosts.clock), ReplyAddress("desk"))
    with spans.running("first"):
        await show.body()
        before = await follow.body(which="listed", position=2)
        assert "error" in before
    first = spans.readback_receipt("first")
    assert first is not None
    first.confirm()
    hosts.report(EAST, 1, replace(WAIT, name="zulu"))
    spans.opened("refresh", root(hosts.clock), ReplyAddress("desk"))
    with spans.running("refresh"):
        await show.body()
    spans.ended(["refresh"])  # Its turn ended without playing the new list.
    with spans.running("first"):
        assert (await follow.body(which="listed", position=2))["text"] == "west asks about same"
        assert (await explicit.body(host=EAST, session_id="same"))["text"] == "east asks about same"
        assert (await follow.body(which="selected"))["text"] == "east asks about same"


async def test_homophones_remain_ambiguous_and_a_named_choice_can_leave_clarification() -> None:
    hosts = Hosts()
    hosts.report(EAST, 0, replace(WAIT, cwd=Path("/red_team"), name=None))
    hosts.report(
        WEST, 0, replace(WAIT, cwd=Path("/red team"), name=None), replace(IDLE, id=SessionId("idle"), name="archive")
    )
    selections = ConversationSelections(lambda: "desk", lambda _: asyncio.Future(), lambda heard: heard())
    show = session_overview_tool(hosts.registry.snapshot, selections.current)
    follow = follow_session_tool(
        selected_reader(hosts.registry, hosts, hosts.clock), selections.current, hosts.registry.snapshot
    )
    words = (await show.body(include_quiet=True))["says"]
    assert "choice 1, red team" in str(words)
    assert "choice 2, red team" in str(words)
    question = await follow.body(which="waiting", name="red team")
    assert "choice 1" in str(question["says"])
    assert "choice 2" in str(question["says"])
    assert await follow.body(which="listed", name="red team") == question
    assert hosts.reads == []
    assert (await follow.body(which="listed", host="west", name="archive"))["text"] == "west asks about idle"
    hosts.report(EAST, 1, *(replace(WAIT, id=SessionId(f"row-{n}")) for n in range(20)))
    await show.body(include_quiet=True)
    many = await follow.body(which="waiting", host="east")
    assert len(str(many["says"]).split()) <= 20
    assert (await follow.body(which="listed", position=1)) == many
    assert (await follow.body(which="listed", position=2))["text"] == "east asks about row-0"


async def test_qualification_uses_the_freshness_in_the_question_and_numbers_in_the_answer() -> None:
    hosts = Hosts()
    hosts.report(
        EAST,
        0,
        replace(WAIT, cwd=Path("/alpha"), name=None),
        replace(WAIT, id=SessionId("b"), cwd=Path("/red team"), name=None),
    )
    hosts.report(WEST, 0, replace(WAIT, cwd=Path("/red_team"), name=None))
    selections = ConversationSelections(lambda: "desk", lambda _: asyncio.Future(), lambda heard: heard())
    show = session_overview_tool(hosts.registry.snapshot, selections.current)
    follow = follow_session_tool(
        selected_reader(hosts.registry, hosts, hosts.clock), selections.current, hosts.registry.snapshot
    )
    inventory = await show.body()
    question = await follow.body(which="listed", name="red team")
    for label in ("choice 2, red team", "choice 3, red team"):
        assert label in str(inventory["says"])
        assert label in str(question["says"])
    assert (await follow.body(which="listed", position=2))["text"] == "west asks about same"
    assert await follow.body(which="listed", name="red team") == question
    for name in ("choice 3, red team", "choice three, red team", "choice three"):
        assert (await follow.body(which="listed", name=name))["text"] == "west asks about same"
    assert (await follow.body(which="listed", name="choice 2, red team"))["text"] == "east asks about b"
    hosts.report(EAST, 1, WAIT, replace(WAIT, id=SessionId("b")))
    hosts.report(WEST, 1, WAIT)
    hosts.registry.lost(WEST, 2, dropped("offline"))
    await show.body()
    assert "says" in await follow.body(which="waiting", name="review")
    assert (await follow.body(which="last_seen_waiting", name="review"))["kind"] == "stale"


async def test_a_qualified_read_does_not_discard_an_overview_still_being_spoken() -> None:
    hosts = Hosts()
    hosts.report(EAST, 0, replace(WAIT, name="alpha"))
    hosts.report(WEST, 0, replace(WAIT, name="bravo"))
    spans = CallSpans()
    selections = ConversationSelections(
        lambda: spans.reply_address().destination, lambda _: asyncio.Future(), spans.on_selection
    )
    show = session_overview_tool(hosts.registry.snapshot, selections.current)
    read = selected_reader(hosts.registry, hosts, hosts.clock)
    explicit, follow = (
        session_detail_tool(read, selections.current),
        follow_session_tool(read, selections.current, hosts.registry.snapshot),
    )
    for call in ("overview", "detail"):
        spans.opened(call, root(hosts.clock), ReplyAddress("desk"))
    with spans.running("overview"):
        await show.body()
    with spans.running("detail"):
        await explicit.body(host=WEST, session_id="same")
    heard = spans.readback_receipt("overview")
    assert heard is not None
    heard.confirm()
    with spans.running("detail"):
        assert (await follow.body(which="selected"))["text"] == "west asks about same"
        assert (await follow.body(which="listed", position=1))["text"] == "east asks about same"


async def test_only_the_caller_who_heard_the_current_proposal_can_send_it_once() -> None:
    hosts = Hosts()
    hosts.report(WEST, 0, IDLE)
    spans = CallSpans()
    call = ClientCall("phone", "active")
    live: asyncio.Future[None] = asyncio.get_running_loop().create_future()
    selections = ConversationSelections(lambda: spans.reply_address().destination, lambda _: live, spans.on_selection)
    read = selected_reader(hosts.registry, hosts, hosts.clock)
    sent: asyncio.Future[None] = asyncio.get_running_loop().create_future()
    released: asyncio.Future[None] = asyncio.get_running_loop().create_future()
    writes: list[Operation] = []

    class Writer:
        async def act_at(
            self, host: HostName, session: SessionId, epoch: int, operation: Operation, membership: str
        ) -> Outcome:
            assert (host, session, epoch, membership) == (WEST, IDLE.id, 2, "host-member")
            writes.append(operation)
            sent.set_result(None)
            await released
            return Outcome("written", "The host wrote the prompt.")

    actions = DirectedActions(
        spans.reply_address,
        lambda _: live,
        selections.for_destination,
        spans.on_readback,
        hosts.registry,
        read,
        Writer(),
        hosts.clock,
    )
    propose, latest = directed_tools(actions)
    for invocation in ("old", "new", "confirmed", "late"):
        spans.opened(invocation, root(hosts.clock), ReplyAddress(call, "turn"))
    spans.opened("desk", root(hosts.clock), ReplyAddress("desk", "desk-turn"))
    with spans.running("old"):
        await session_detail_tool(read, selections.current).body(host=WEST, session_id=IDLE.id)
        assert "says" in await propose.body(action="escape")
    with spans.running("new"):
        assert "says" in await propose.body(action="prompt", text="new proposal")
    current, old = spans.readback_receipt("new"), spans.readback_receipt("old")
    assert current is not None
    assert old is not None
    current.confirm()
    offered = actions.offered(call)
    assert actions.answer(offered, "desk", "send it") is None
    old.confirm()
    refused = actions.answer(offered, call, "send it")
    assert refused is not None
    assert refused.outcome is not None
    assert refused.outcome.status == "unwritten"
    assert not writes
    with spans.running("confirmed"):
        assert "says" in await propose.body(action="prompt", text="one send")
        playback = spans.readback_receipt("confirmed")
        assert playback is not None
        assert actions.offered(call) is None
        physically_pressed = actions.capture_press(call)
        playback.confirm()
        physically_pressed(17)
        assert actions.offered_on_press(call, 17) is None
        actions.capture_press(call)(18)
        offered = actions.offered_on_press(call, 18)
        assert offered is not None
        assert offered is actions.offered(call)
        receipt = actions.answer(offered, call, "Send it.")
        assert receipt is not None
        assert actions.answer(offered, call, "send it") is receipt
        speaker: SpokenActions = actions
        applied = asyncio.ensure_future(speaker.apply(receipt))
        await sent
        assert (await latest.body())["status"] == "pending"
        repeated = asyncio.ensure_future(speaker.apply(receipt))
        released.set_result(None)
        assert await applied == await repeated == await speaker.apply(receipt)
        assert (await latest.body())["action_id"] == receipt.id
        assert len(writes) == 1
    with spans.running("desk"):
        assert "error" in await latest.body()
    with spans.running("late"):
        hosts.hold = asyncio.get_running_loop().create_future()
        reading = asyncio.ensure_future(propose.body(action="prompt", text="stale"))
        await hosts.reading
        assert actions.answer(None, call, "cancel") is None
        hosts.hold.set_result(None)
        assert "error" in await reading
        hosts.epochs[WEST] += 1
        hosts.report(WEST, 0, replace(IDLE, name="replacement"))
        assert "changed" in str((await propose.body(action="prompt", text="prior selection"))["error"])
        assert not actions.offered(call)
        await session_detail_tool(read, selections.current).body(host=WEST, session_id=IDLE.id)
        refreshed = await propose.body(action="prompt", text="new selection")
        assert "replacement" in str(refreshed["says"])
        live.set_result(None)
        assert "error" in await latest.body()


async def test_the_names_heard_outlive_a_change_in_activity_without_stealing_focus(tmp_path: Path) -> None:
    hosts = Hosts()
    home = Home(tmp_path)
    set_focus(home, SessionId("editor"))
    choices = ConversationSelections(lambda: "desk", lambda _: asyncio.Future(), lambda heard: heard())
    snapshot = hosts.registry.snapshot
    show = session_overview_tool(snapshot, choices.current)
    follow = follow_session_tool(selected_reader(hosts.registry, hosts, hosts.clock), choices.current, snapshot)
    sessions = new_sessions(clock=hosts.clock)
    events: list[Entry] = []
    player = Player(events.append)
    turn = brain_door(sessions, home, player, Refocus(sessions, home, events.append), lambda: None, Switches(player))
    served = served_tools(turn, [show, follow])

    async def inventory() -> str:
        answer = result_of(await served["session_overview"].tool.body(include_quiet=True))
        return str(answer["says"])

    async def by_name(name: str) -> Result:
        return result_of(await served["follow_session"].tool.body(which="listed", name=name))

    empty = await inventory()
    assert "new terminal" in empty
    assert "run Claude" in empty
    shop = HostSession(SessionId("shop"), Path("/work/Shop"), None, AtRest())
    billing = HostSession(SessionId("bill"), Path("/work/Billing"), "Shop", AtRest())
    hosts.report(EAST, 0, shop, billing)
    heard = await inventory()
    assert "Billing, Shop, idle" in heard
    assert "choice 2, Shop, idle" in heard
    hosts.report(EAST, 1, replace(shop, standing=WAIT.standing), billing)
    ask = await by_name("Shop")
    assert "Which session" in str(ask["says"])
    assert hosts.reads == []
    answer = await by_name("Choice two Shop.")
    assert answer["project"] == "Shop"
    assert answer["text"] == "east asks about shop"
    assert (await by_name("choice 2, Shop"))["text"] == "east asks about shop"
    assert (await by_name("billing shop"))["text"] == "east asks about bill"
    assert (await by_name("Billing"))["text"] == "east asks about bill"
    assert hosts.reads == [SessionRef(host=EAST, session_id=s.id) for s in (shop, shop, billing, billing)]
    assert focused(home) == SessionId("editor")
    assert not events


async def test_similar_work_names_need_a_choice_and_accept_transcribed_separators() -> None:
    hosts = Hosts()
    one = HostSession(SessionId("one"), Path("/work/Shop"), "unit-tests", AtRest())
    two = replace(one, id=SessionId("two"), name="integration_tests")
    hosts.report(EAST, 0, one, two)
    choices = ConversationSelections(lambda: "desk", lambda _: asyncio.Future(), lambda heard: heard())
    snapshot = hosts.registry.snapshot
    show = session_overview_tool(snapshot, choices.current)
    follow = follow_session_tool(selected_reader(hosts.registry, hosts, hosts.clock), choices.current, snapshot)
    _ = await show.body(include_quiet=True)
    for fragment in ("shop", "tests"):
        question = await follow.body(which="listed", name=fragment)
        assert "Which session" in str(question["says"])
        assert "Shop, integration tests" in str(question["says"])
    assert not hosts.reads
    assert (await follow.body(which="listed", name="Shop unit tests."))["text"] == "east asks about one"
    assert (await follow.body(which="listed", name="Shop unit-tests"))["text"] == "east asks about one"
    assert (await follow.body(which="listed", name="integration-tests"))["text"] == "east asks about two"


async def test_same_id_replacement_before_use_is_offered_again_and_a_rename_during_read_discards_the_answer() -> None:
    hosts = Hosts()
    shop = HostSession(SessionId("shop"), Path("/work/Shop"), "expenses", AtRest(), "0")
    hosts.report(EAST, 0, shop)
    choices = ConversationSelections(lambda: "desk", lambda _: asyncio.Future(), lambda heard: heard())
    snapshot = hosts.registry.snapshot
    show = session_overview_tool(snapshot, choices.current)
    follow = follow_session_tool(selected_reader(hosts.registry, hosts, hosts.clock), choices.current, snapshot)
    _ = await show.body(include_quiet=True)
    resumed = replace(shop, generation="host-member")
    hosts.report(EAST, 1, resumed)
    changed = await follow.body(which="listed", name="Shop")
    assert changed["kind"] == "absent"
    assert "Shop, expenses" in str(changed["says"])
    assert "text" not in changed
    assert not hosts.reads
    assert "error" in await follow.body(which="selected")
    hosts.hold = asyncio.get_running_loop().create_future()
    reading = asyncio.ensure_future(follow.body(which="listed", name="Shop expenses"))
    await hosts.reading
    hosts.report(EAST, 2, replace(resumed, name="returns"))
    hosts.hold.set_result(None)
    renamed = await reading
    assert "Shop, returns" in str(renamed["says"])
    assert "text" not in renamed
    assert "error" in await follow.body(which="selected")
    assert (await follow.body(which="listed", name="returns"))["text"] == "east asks about shop"
    hosts.report(EAST, 3)
    closed = await follow.body(which="selected")
    assert "No sessions are open" in str(closed["says"])
    assert len(hosts.reads) == 2


async def test_an_outdated_clarification_and_an_older_read_cannot_replace_the_latest_choice() -> None:
    hosts = Hosts()
    hosts.report(EAST, 0, WAIT)
    hosts.report(WEST, 0, WAIT)
    choices = ConversationSelections(lambda: "desk", lambda _: asyncio.Future(), lambda heard: heard())
    snapshot = hosts.registry.snapshot
    show = session_overview_tool(snapshot, choices.current)
    follow = follow_session_tool(selected_reader(hosts.registry, hosts, hosts.clock), choices.current, snapshot)
    _ = await show.body()
    assert "Which session" in str((await follow.body(which="listed", name="review"))["says"])
    hosts.report(EAST, 1, replace(WAIT, name="release"))
    refreshed = await follow.body(which="selected")
    assert "release" in str(refreshed["says"])
    assert hosts.reads == []
    gate = hosts.hold = asyncio.get_running_loop().create_future()
    old = asyncio.ensure_future(follow.body(which="listed", name="release"))
    await hosts.reading
    hosts.hold = None
    hosts.report(EAST, 2)
    assert (await follow.body(which="listed", name="review"))["text"] == "west asks about same"
    gate.set_result(None)
    assert (await old)["kind"] == "absent"
    assert (await follow.body(which="selected"))["text"] == "west asks about same"


async def test_an_interrupted_stale_answer_leaves_the_last_audible_list_in_place() -> None:
    hosts = Hosts()
    hosts.report(EAST, 0, replace(IDLE, name="store"))
    spans = CallSpans()
    choices = ConversationSelections(lambda: "desk", lambda _: asyncio.Future(), spans.on_selection)
    snapshot = hosts.registry.snapshot
    show = session_overview_tool(snapshot, choices.current)
    follow = follow_session_tool(selected_reader(hosts.registry, hosts, hosts.clock), choices.current, snapshot)

    async def play(turn: str) -> None:
        spans.opened(turn, root(hosts.clock), ReplyAddress("desk"))
        with spans.running(turn):
            _ = await show.body(include_quiet=True)
        receipt = spans.readback_receipt(turn)
        assert receipt is not None
        receipt.confirm()

    await play("initial")
    spans.opened("old", root(hosts.clock), ReplyAddress("desk"))
    with spans.running("old"):
        gate = hosts.hold = asyncio.get_running_loop().create_future()
        old = asyncio.ensure_future(follow.body(which="listed", name="store"))
        await hosts.reading
        hosts.report(EAST, 1, replace(IDLE, id=SessionId("new"), name="invoices"))
        await play("new")
        gate.set_result(None)
        assert (await old)["kind"] == "absent"
    spans.ended(["old"])
    with spans.running("new"):
        assert (await follow.body(which="listed", name="invoices"))["text"] == "east asks about new"


async def test_an_older_host_can_identify_a_restart_by_its_first_answer() -> None:
    hosts = Hosts()
    hosts.report(EAST, 0, IDLE)
    choices = ConversationSelections(lambda: "desk", lambda _: asyncio.Future(), lambda heard: heard())
    snapshot = hosts.registry.snapshot
    show = session_overview_tool(snapshot, choices.current)
    read = selected_reader(hosts.registry, hosts, hosts.clock)
    follow = follow_session_tool(read, choices.current, snapshot)
    _ = await show.body(include_quiet=True)
    assert (await follow.body(which="listed", name="review"))["text"] == "east asks about same"
    hosts.member = "second"
    changed = await follow.body(which="selected")
    assert changed["kind"] == "absent"
    assert "text" not in changed
    explicit = session_detail_tool(read, choices.current)
    assert (await explicit.body(host=EAST, session_id=IDLE.id))["text"] == "east asks about same"
    hosts.member = "third"
    assert (await follow.body(which="selected"))["kind"] == "absent"


async def test_repeating_a_name_after_visiting_another_project_keeps_the_first_answer_on_an_older_host() -> None:
    hosts = Hosts()
    hosts.report(EAST, 0, IDLE)
    hosts.report(WEST, 0, replace(IDLE, name="release"))
    choices = ConversationSelections(lambda: "desk", lambda _: asyncio.Future(), lambda heard: heard())
    snapshot = hosts.registry.snapshot
    show = session_overview_tool(snapshot, choices.current)
    follow = follow_session_tool(selected_reader(hosts.registry, hosts, hosts.clock), choices.current, snapshot)
    _ = await show.body(include_quiet=True)
    assert (await follow.body(which="listed", name="review"))["text"] == "east asks about same"
    assert (await follow.body(which="listed", name="release"))["text"] == "west asks about same"
    hosts.member = "restart"
    repeated = await follow.body(which="listed", name="review")
    assert repeated["kind"] == "absent"
    assert "text" not in repeated
    assert (await follow.body(which="listed", name="review"))["text"] == "east asks about same"
    hosts.member = "another restart"
    assert (await follow.body(which="listed", position=2))["kind"] == "absent"
