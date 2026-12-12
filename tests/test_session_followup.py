"""Drive the desk and remote follow-up tools against two hosts without opening a voice or network device."""

import asyncio
from dataclasses import replace
from pathlib import Path

from hands.brain.mcp import CallSpans
from hands.core.place import ClientCall
from hands.core.session import SessionId
from hands.core.standing import AtRest
from hands.sessions.focus import focused, set_focus
from hands.sessions.home import Home
from hands.sessions.hostdetail import Detail
from hands.sessions.hostlistener import HostOrder, HostReport
from hands.sessions.hostregistry import HostRegistry
from hands.sessions.hostreport import HostName, HostSession, HostSnapshot, StatusDialog, dropped
from hands.sessions.overview import SessionRef, selected_reader
from hands.sessions.wide import root
from hands.virtualclock import VirtualClock
from hands.voice.clips import ReplyAddress
from hands.voice.selection import ConversationSelections, follow_session_tool, session_overview_tool
from hands.voice.tool import said_back

EAST, WEST = HostName("east"), HostName("west")
WAIT = HostSession(SessionId("same"), Path("/src/site"), "review", StatusDialog("permission prompt"))
IDLE = replace(WAIT, standing=AtRest())


class Hosts:
    def __init__(self) -> None:
        self.clock = VirtualClock()
        self.registry = HostRegistry()
        self.epochs = {EAST: 1, WEST: 2}
        self.reads: list[SessionRef] = []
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
        return Detail("dialog", f"{host} asks about {session}")


async def test_follow_the_wait_then_reread_the_same_ref_as_the_overview_changes(tmp_path: Path) -> None:
    hosts = Hosts()
    hosts.report(EAST, 0, IDLE)
    hosts.report(WEST, 0, WAIT)
    home = Home(tmp_path)
    set_focus(home, SessionId("editor"))
    spans = CallSpans()
    spans.opened("desk", root(hosts.clock), ReplyAddress("desk"))
    selections = ConversationSelections(lambda: spans.reply_address().destination, lambda _: asyncio.Future())
    show = session_overview_tool(hosts.registry.snapshot, selections.current)
    follow = follow_session_tool(selected_reader(hosts.registry, hosts, hosts.clock), selections.current)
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
    selections = ConversationSelections(lambda: spans.reply_address().destination, lives.__getitem__)
    show = session_overview_tool(hosts.registry.snapshot, selections.current)
    follow = follow_session_tool(selected_reader(hosts.registry, hosts, hosts.clock), selections.current)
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
