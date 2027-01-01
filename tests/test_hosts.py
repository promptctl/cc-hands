"""A session host's sessions reach its hub: the wire both ends read, where a host's delivery stands, the hub's Listener
and each host's Reporter over in-process connections, the enrollment a host is admitted on, and what a host's agent
says of itself. Every party is in this process, on a VirtualClock: what carries their frames between two machines is
tests/test_hostlink.py's."""

import asyncio
import io
import json
import os
import stat
import sys
from collections.abc import AsyncGenerator, Awaitable, Callable, Coroutine, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal, Protocol, TypedDict, override

import pytest
from aiohttp import web
from aiohttp.test_utils import make_mocked_request
from conftest import FILED_AT, settled
from fakeparties import main_on_fakes
from fakeprocesses import Running, processes
from faketerminals import FakeFritters, FakeTerminals
from fixtures.sessionregistry import ReadsSessions, new_sessions
from hosthub import HUB, PERIOD, Heard, Hub
from spooled import Waiting

from hands.core.bearer import bearer
from hands.core.effects import Allow, Deny, HookReply
from hands.core.events import Joined as SessionJoined
from hands.core.events import Located, PermissionRequested
from hands.core.session import Membership, Permission, RequestId, SessionId
from hands.core.standing import AtRest, Delegating, NotReported, ShellRunning, UnknownStatus
from hands.core.status import UnknownReason
from hands.daemon import exits, indicator, joining, restart
from hands.daemon.hostrun import UNJOINED, Unstarted, host_here, resumed
from hands.daemon.restart import RESTART_SIGNAL
from hands.daemon.run import hosts_told, report_own, until_told
from hands.daemon.starting import CannotStart, Failing, QuitKey, SettingsEdited, Stop
from hands.sessions import audit, heartbeat, hostaction, spool
from hands.sessions.audit import Entry
from hands.sessions.channel import Ended, HostEnd, Incoming, InProcess
from hands.sessions.delivery import (
    STOOD_SECONDS,
    Admitted,
    Connecting,
    Delivery,
    HubRestarting,
    HubStopped,
    NoAnswer,
    NotAdmitted,
    Reached,
    Unreached,
    delivered,
    undelivered,
)
from hands.sessions.enrollment import (
    HUB_PORT,
    HubAddress,
    Joined,
    NotEnrolled,
    Token,
    UnreadEnrollment,
    enroll,
    enrolled,
    hub_address,
    hub_identity,
    join_code,
    own_host,
    parsed_join_code,
    read_joined,
    unenroll,
    write_joined,
)
from hands.sessions.files import place_new
from hands.sessions.hearing import Hearing
from hands.sessions.home import Home
from hands.sessions.hostdetail import MAX_READS, Detail, ReadRequest, request_from
from hands.sessions.hostlink import unadmitted
from hands.sessions.hostlistener import (
    ConnectionId,
    Enrolled,
    HostOrder,
    HostReport,
    Listener,
    Malformed,
    Unenrolled,
    Unread,
)
from hands.sessions.hostnaming import HostNames
from hands.sessions.hostregistry import Connected, Disconnected, HostRegistry, HostView, Observation
from hands.sessions.hostreport import (
    AtWork,
    CloseCode,
    Closed,
    Closing,
    HeldDialog,
    HostMessage,
    HostName,
    HostSession,
    HostSnapshot,
    SessionEnded,
    SessionUpdate,
    StatusDialog,
    UnknownStanding,
    WireStanding,
    closed_by,
    decoded,
    dropped,
    encoded,
    host_name,
)
from hands.sessions.membership import write_membership
from hands.sessions.names import Unnamed
from hands.sessions.overview import DetailHost, selected_reader, session_ref
from hands.sessions.payload import Payload, Rejected
from hands.sessions.processes import parse_pid
from hands.sessions.reader import Reader
from hands.sessions.registry import Sessions
from hands.sessions.reporter import RETRY_SECONDS, Delivering, Reported, Reporter, keep_reporting, listening
from hands.sessions.tail import Tails
from hands.sessions.transcript import TranscriptEnd
from hands.sessions.wide import Fact, WideEvent, begun, unit
from hands.tasks import cancel_and_wait
from hands.virtualclock import VirtualClock
from hands.voice.phonepage import detail_route
from hands.voice.selection import (
    ConversationSelections,
    follow_session_tool,
    session_detail_tool,
    session_overview_tool,
)

A = HostName("studio")
B = HostName("laptop")
AT = datetime(2026, 11, 29, 9, 0, tzinfo=UTC)
LATER = AT + timedelta(seconds=30)
# The hub the host agents of these tests report to, as their heartbeats name it.
JOINED_AT = str(HubAddress("hub.local", HUB_PORT))
FIRST = SessionId("0f1e2d3c-aaaa-bbbb-cccc-00000000000a")
SECOND = SessionId("0f1e2d3c-aaaa-bbbb-cccc-00000000000b")
# The id a host names a connection by, as Clock.uuid mints it.
CONNECTION = "0" * 32
TOOL_INPUT: dict[str, object] = {"command": "rm -r build"}
ASK: dict[str, object] = {"tool_name": "Bash", "tool_input": TOOL_INPUT, "permission_suggestions": []}


def session_id(n: int) -> SessionId:
    return SessionId(f"0f1e2d3c-aaaa-bbbb-cccc-{n:012d}")


# ---- the wire


EVERY_STANDING: tuple[WireStanding, ...] = (
    HeldDialog("permission", RequestId("r1")),
    HeldDialog("question", RequestId("r2")),
    HeldDialog("plan", RequestId("r3")),
    StatusDialog("permission prompt"),
    StatusDialog("input needed"),
    StatusDialog(UnknownReason("asleep at the wheel")),
    AtWork(),
    Delegating(2),
    ShellRunning(),
    AtRest(),
    NotReported(),
    UnknownStatus("napping"),
    UnknownStanding("dreaming"),
)


def test_what_a_host_sends_its_hub_reads_as_it_was_sent_whatever_each_session_stands_at() -> None:
    # Equality is the criterion: the two ends of one wire must agree, on every field of every session.
    sessions = tuple(
        HostSession(session_id(n), Path(f"/code/{n}"), None if n % 2 else f"session {n}", standing)
        for n, standing in enumerate(EVERY_STANDING)
    )
    for message in (HostSnapshot(sessions), HostSnapshot(()), *map(SessionUpdate, sessions), SessionEnded(FIRST)):
        assert decoded(encoded(message)) == message


def test_a_standing_a_newer_hands_reports_is_read_as_unknown_by_its_kind_and_its_session_kept() -> None:
    frame = json.dumps(
        {
            "kind": "update",
            "session": {
                "session_id": FIRST,
                "cwd": "/code/a",
                "name": None,
                "standing": {"kind": "at-a-whiteboard", "with": 3},
            },
        }
    )
    assert decoded(frame) == SessionUpdate(
        HostSession(FIRST, Path("/code/a"), None, UnknownStanding("at-a-whiteboard"))
    )


SESSION = {"session_id": FIRST, "cwd": "/code/a", "name": None, "standing": {"kind": "at-rest"}}


@pytest.mark.parametrize(
    "frame",
    [
        "not JSON",
        json.dumps({"kind": "rumour"}),
        json.dumps({"kind": "snapshot", "sessions": [SESSION, SESSION]}),
        json.dumps({"kind": "update", "session": {**SESSION, "cwd": ""}}),
        json.dumps({"kind": "update", "session": {**SESSION, "session_id": "not a session"}}),
        json.dumps(
            {
                "kind": "update",
                "session": {**SESSION, "standing": {"kind": "held-dialog", "asks": "permission", "request": ""}},
            }
        ),
        json.dumps(
            {
                "kind": "update",
                "session": {**SESSION, "standing": {"kind": "held-dialog", "asks": "a raise", "request": "r1"}},
            }
        ),
        json.dumps({"kind": "update", "session": {**SESSION, "standing": {"kind": "delegating", "agents": 0}}}),
        json.dumps({"kind": "update", "session": {**SESSION, "standing": {"kind": ""}}}),
        json.dumps({"kind": "ended"}),
    ],
    ids=[
        "not JSON",
        "an unknown kind",
        "a session twice",
        "no cwd",
        "a bad id",
        "a held dialog naming no request",
        "a held dialog asking for no answer",
        "delegating to no one",
        "a standing of no kind",
        "an end naming no session",
    ],
)
def test_a_frame_not_in_the_wires_shape_is_rejected_whole(frame: str) -> None:
    with pytest.raises(Rejected):
        _ = decoded(frame)


def test_a_closes_words_are_cut_to_what_one_close_frame_carries_on_a_character() -> None:
    cut = Closing(CloseCode.INTERNAL_ERROR, "é" * 100).reason
    assert len(cut.encode()) <= 123
    assert cut == "é" * 61


# ---- where delivery stands


@pytest.mark.parametrize(
    ("before", "seen", "after"),
    [
        (Connecting(), Admitted(), Reached(LATER, LATER)),
        # Reached, while what it ends began when the hub was first unreached.
        (Unreached("refused", AT), Admitted(), Reached(LATER, AT)),
        (HubStopped(AT), Admitted(), Reached(LATER, LATER)),
        (Connecting(), NoAnswer("nothing answered"), Unreached("nothing answered", LATER)),
        (Reached(AT, AT), NotAdmitted("refused"), Unreached("refused", LATER)),
        # Unreached since it first failed, saying why it failed last.
        (Unreached("refused", AT), NoAnswer("nothing answered"), Unreached("nothing answered", AT)),
        # A hub that said it stopped answers nothing until it starts again, and is still taken to be off.
        (HubStopped(AT), NoAnswer("nothing answered"), HubStopped(AT)),
        (HubStopped(AT), NotAdmitted("refused"), Unreached("refused", LATER)),
        # A hub that said it is starting again answers nothing while it starts, for as long as a start takes at most.
        (
            HubRestarting(LATER - timedelta(seconds=29)),
            NoAnswer("nothing answered"),
            HubRestarting(LATER - timedelta(seconds=29)),
        ),
        (
            HubRestarting(AT),
            NoAnswer("nothing answered"),
            Unreached("the hub said it was starting again, and has not for 30s: nothing answered", AT),
        ),
        (HubRestarting(AT), Admitted(), Reached(LATER, LATER)),
        (HubRestarting(AT), NotAdmitted("refused"), Unreached("refused", LATER)),
        (Reached(AT, AT), Closed(CloseCode.STOPPED, "the hub stopped"), HubStopped(LATER)),
        (Reached(AT, AT), Closed(CloseCode.RESTARTING, "the hub is starting again"), HubRestarting(LATER)),
        (Reached(AT, AT), Closed(CloseCode.REFUSED, "no key"), Unreached("the hub refused to start: no key", LATER)),
        (
            Reached(AT, AT),
            Closed(CloseCode.UNENROLLED, "removed"),
            Unreached("the hub ended this host's connection: removed", LATER),
        ),
        (
            Reached(AT, AT),
            Closed(CloseCode.REPLACED, "replaced"),
            Unreached(
                "another connection as this host replaced this one, as a second machine joined with its code would: replaced",
                LATER,
            ),
        ),
        (
            Reached(AT, AT),
            Closed(CloseCode.INVALID_FRAME_PAYLOAD_DATA, "no cwd"),
            Unreached("the hub could not read what this host sent: no cwd", LATER),
        ),
        (
            Reached(AT, AT),
            Closed(CloseCode.UNSUPPORTED_DATA, "a hub sends this host nothing to read"),
            Unreached("a hub sends this host nothing to read", LATER),
        ),
        (
            Reached(AT, AT),
            Closed(CloseCode.INTERNAL_ERROR, "RuntimeError: boom"),
            Unreached("the hub failed: RuntimeError: boom", LATER),
        ),
        (
            Reached(AT, AT),
            Closed(CloseCode.GOING_AWAY, "shutting down"),
            Unreached("the hub went away: shutting down", LATER),
        ),
        # [LAW:no-silent-failure] a close of a newer hands is said by its number, and never taken for one this hands knows.
        (
            Reached(AT, AT),
            Closed(4999, "a newer close"),
            Unreached(
                "the hub closed this host's connection with a code this hands does not know (4999): a newer close",
                LATER,
            ),
        ),
        # A connection that stood, and dropped, is made again: only an attempt that fails says the hub is unreached.
        (
            Reached(LATER - timedelta(seconds=STOOD_SECONDS), LATER - timedelta(seconds=STOOD_SECONDS)),
            dropped("the network went away"),
            Connecting(),
        ),
        # [LAW:no-silent-failure] one that drops sooner never delivered, and is an attempt that failed.
        (
            Reached(LATER - timedelta(seconds=19), LATER - timedelta(seconds=19)),
            dropped("the network went away"),
            Unreached(
                "the connection the hub admitted dropped before it stood 20s: the network went away",
                LATER - timedelta(seconds=19),
            ),
        ),
        # One admitted as the hub was unreached, which drops as soon, ends nothing: the hub is unreached since it first was,
        # however many connections it admits and drops.
        (
            Reached(LATER - timedelta(seconds=19), AT),
            dropped("the network went away"),
            Unreached("the connection the hub admitted dropped before it stood 20s: the network went away", AT),
        ),
    ],
)
def test_delivery_moves_on_each_attempt_and_each_connections_end(
    before: Delivery, seen: Admitted | NotAdmitted | NoAnswer | Closed, after: Delivery
) -> None:
    assert delivered(before, seen, LATER) == after


def test_only_a_hub_unreached_leaves_a_hook_undelivered() -> None:
    each = (Connecting(), Reached(AT, AT), HubStopped(AT), HubRestarting(AT), Unreached("refused", AT))
    assert [undelivered(delivery) for delivery in each] == [None, None, None, None, "refused"]


# ---- the parties


@dataclass
class Peer:
    """A host's session parts as its agent composes them (hands.daemon.hostrun), with no spool read: each hook is handed
    to `hearing` as the spool's reader hands it on, and its event recorded in `recorded`."""

    home: Home
    sessions: Sessions
    hearing: Hearing
    reader: ReadsSessions
    recorded: list[Entry]
    reporter: Reporter
    delivering: Delivering
    # Set by the registry as it changes, as the Reporter is woken by it.
    changed: asyncio.Event
    names: HostNames | None = None

    async def stands(self, session: SessionId, holds: Callable[[WireStanding], bool]) -> WireStanding:
        """How `session` stands once `holds` of it, as the registry changes: one that never does is ended by the suite's
        timeout."""
        while not holds(standing := self.reporter.standing()[session].standing):
            self.changed.clear()
            await self.changed.wait()
        return standing

    def joined(self, session: SessionId, n: int) -> Membership:
        """A session whose file is kept, as it is before the session's first hook is applied."""
        membership = Membership(
            session, pid=4000 + n, cwd=Path(f"/code/{n}"), transcript=self.home.root / f"{session}.jsonl"
        )
        write_membership(self.home, membership, FILED_AT)
        return membership

    async def hooked(self, membership: Membership, event: str, **fields: object) -> Fact | None:
        """Hand the host a hook of the session, and return why its event says it went no further: None for nowhere."""
        await self._heard(membership, event, None, fields)
        [*_, taken] = [entry for entry in self.recorded if isinstance(entry, WideEvent) and entry.event == "hook"]
        return taken.facts.get("undelivered")

    async def asked(self, membership: Membership, **fields: object) -> Waiting:
        """Hand the host a PermissionRequest of the session, its hook waiting on a FIFO as the script waits."""
        waiting = Waiting.made(self.home, membership.id)
        await self._heard(membership, "PermissionRequest", waiting.reply, fields)
        return waiting

    async def _heard(
        self, membership: Membership, event: str, reply: Path | None, fields: Mapping[str, object]
    ) -> None:
        body = {
            "session_id": membership.id,
            "transcript_path": str(membership.transcript),
            "cwd": str(membership.cwd),
            "hook_event_name": event,
            **fields,
        }
        marker = self.home.spool / f".{membership.id}.{membership.pid}.naming"
        incarnation = marker.read_text().strip() if marker.is_file() else None
        end = None
        if event == "Stop" and membership.transcript.is_file():
            stat = membership.transcript.stat()
            end = TranscriptEnd(f"{stat.st_dev}:{stat.st_ino}", stat.st_size)
        await self.hearing.live(spool.Heard(parse_pid(membership.pid), None, reply, None, Payload(body), incarnation, end), FILED_AT)

    async def started(self, session: SessionId, n: int) -> Membership:
        membership = self.joined(session, n)
        _ = await self.hooked(membership, "SessionStart", source="startup")
        return membership


# Where a host's delivery starts: trying to reach the hub.
CONNECTING = Connecting()


def peer(root: Path, clock: VirtualClock, delivery: Delivery = CONNECTING, *, naming: bool = False) -> Peer:
    root.mkdir(parents=True)
    home = Home(root)
    changed = asyncio.Event()
    recorded: list[Entry] = []
    names = HostNames(home.spool, clock, lambda sid: sessions.live_session(sid),
                      lambda: sessions.live_members(), changed.set, recorded.append) if naming else None
    sessions: Sessions = new_sessions(
        clock=clock, changed=changed.set, names=names or Unnamed(), story_sink=lambda _story: None, heard_sink=lambda _heard: None
    )
    delivering = Delivering(clock, delivery)
    reader = Reader(sessions, Tails(sessions), sessions.apply)
    hearing = Hearing(
        processes(*(Running(4000 + n) for n in range(1, 10))),
        home,
        sessions,
        names or Unnamed(),
        recorded.append,
        reader,
        lambda: undelivered(delivering.now),
    )
    return Peer(home, sessions, hearing, reader, recorded, Reporter(sessions, changed, clock, PERIOD, names=names), delivering, changed, names)


@asynccontextmanager
async def running(hub: Hub, *started: Awaitable[object]) -> AsyncGenerator[None]:
    """Each of `started` running for as long as the block, then cancelled with every connection the hub serves."""
    tasks = [asyncio.ensure_future(each) for each in started]
    try:
        yield
    finally:
        await cancel_and_wait(*tasks, *hub.serving)


def reporting(hub: Hub, host: Peer, name: HostName, token: str) -> Coroutine[object, object, None]:
    return keep_reporting(hub.connect(name, token), host.reporter, host.delivering, hub.clock, lambda _: None)


# ---- what reaches the hub


async def test_a_naming_decision_returns_only_to_the_host_that_reported_the_finished_turn(tmp_path: Path) -> None:
    clock = VirtualClock()
    hub = Hub(tmp_path / "hub", clock, naming=True)
    a, b = peer(tmp_path / "a", clock, naming=True), peer(tmp_path / "b", clock, naming=True)
    first = await a.started(FIRST, 1)
    second = await b.started(FIRST, 1)
    for host, member in ((a, first), (b, second)):
        host.home.spool.mkdir(exist_ok=True)
        _ = (host.home.spool / f".{member.id}.{member.pid}.naming").write_text("aBcDeFgH")
        _ = member.transcript.write_text("")
    contexts: list[str] = []

    async def name(context: str) -> str:
        contexts.append(context)
        return "Invoice reconciliation"

    hub.listener.name = name
    async with running(hub, reporting(hub, a, A, hub.enroll(A)), reporting(hub, b, B, hub.enroll(B))):
        await hub.heard.until(lambda: FIRST in hub.heard.standing(A) and FIRST in hub.heard.standing(B))
        _ = await a.hooked(first, "Stop", last_assistant_message="Reconciled the invoice", stop_hook_active=False, prompt_id="invoice-turn", permission_mode="default")
        await hub.heard.until(lambda: hub.heard.standing(A)[FIRST].name == "Invoice reconciliation")
        assert len(contexts) == 1 and "Reconciled the invoice" in contexts[0]
        assert hub.heard.standing(B)[FIRST].name is None
        assert len(list(a.home.spool.glob("*.title"))) == 1 and not list(b.home.spool.glob("*.title"))
        # An already staged offer cannot name a replacement that reused the id, PID and original empty title.
        _ = await a.hooked(first, "SessionStart", source="resume")
        assert a.reporter.standing()[FIRST].name is None


async def test_old_end_leaves_resumed_membership_and_reporting_intact(tmp_path: Path) -> None:
    clock = VirtualClock()
    host = peer(tmp_path / "host", clock, naming=True)
    member = await host.started(FIRST, 1)
    host.home.spool.mkdir(exist_ok=True)
    marker = host.home.spool / f".{member.id}.{member.pid}.naming"
    _ = marker.write_text("newToken")
    _ = await host.hooked(member, "SessionStart", source="resume")
    old_end = spool.Heard(parse_pid(member.pid), None, None, None, Payload({
        "session_id": FIRST, "transcript_path": str(member.transcript), "cwd": str(member.cwd),
        "hook_event_name": "SessionEnd", "reason": "exit",
    }), "oldToken")
    with unit("spool.caught_up", host.recorded.append, begun(clock), ("records",)):
        host.hearing.past(old_end, FILED_AT)
    assert host.home.membership(FIRST).is_file()
    await host.hearing.live(old_end, FILED_AT)
    assert host.home.membership(FIRST).is_file() and FIRST in host.reporter.standing()
    _ = await host.hooked(member, "SessionEnd", reason="exit")
    assert not host.home.membership(FIRST).exists() and FIRST not in host.reporter.standing()


async def test_naming_and_reporting_agree_after_transcript_replacement(tmp_path: Path) -> None:
    clock = VirtualClock()
    hub = Hub(tmp_path / "hub", clock, naming=True)
    host = peer(tmp_path / "host", clock, naming=True)
    member = await host.started(FIRST, 1)
    host.home.spool.mkdir(exist_ok=True)
    _ = (host.home.spool / f".{FIRST}.{member.pid}.naming").write_text("aBcDeFgH")
    _ = member.transcript.write_text("")
    contexts: list[str] = []

    async def name(context: str) -> str:
        contexts.append(context)
        return "First name" if len(contexts) == 1 else "Replacement name"

    hub.listener.name = name
    async with running(hub, reporting(hub, host, A, hub.enroll(A))):
        await hub.heard.until(lambda: FIRST in hub.heard.standing(A))
        _ = await host.hooked(member, "Stop", last_assistant_message="First", stop_hook_active=False,
                              prompt_id="first", permission_mode="default")
        await hub.heard.until(lambda: hub.heard.standing(A)[FIRST].name == "First name")
        replacement = tmp_path / "replacement.jsonl"
        _ = replacement.write_text("")
        _ = replacement.replace(member.transcript)
        await host.reader.read()
        assert host.reporter.standing()[FIRST].name is None
        _ = await host.hooked(member, "Stop", last_assistant_message="Replacement", stop_hook_active=False,
                              prompt_id="replacement", permission_mode="default")
        await hub.heard.until(lambda: hub.heard.standing(A)[FIRST].name == "Replacement name")
        assert "It has no name yet." in contexts[1]


async def test_late_naming_decisions_respect_rename_replacement_and_disconnect(tmp_path: Path) -> None:
    for change in ("rename", "replace", "disconnect", "unwritable"):
        clock = VirtualClock()
        hub = Hub(tmp_path / change / "hub", clock, naming=True)
        host = peer(tmp_path / change / "host", clock, naming=True)
        member = await host.started(FIRST, 1)
        host.home.spool.mkdir(exist_ok=True)
        marker = host.home.spool / f".{member.id}.{member.pid}.naming"
        _ = marker.write_text("aBcDeFgH")
        _ = member.transcript.write_text("")
        loop = asyncio.get_running_loop()
        asked: asyncio.Future[None] = loop.create_future()
        reply: asyncio.Future[str] = loop.create_future()
        judged: asyncio.Future[None] = loop.create_future()

        async def name(_context: str) -> str:
            asked.set_result(None)
            return await reply

        def recorded(entry: Entry) -> None:
            host.recorded.append(entry)
            if isinstance(entry, WideEvent) and entry.event == "name.judged" and not judged.done():
                judged.set_result(None)

        hub.listener.name = name
        assert host.names is not None
        host.names.record = recorded
        async with running(hub, reporting(hub, host, A, hub.enroll(A))):
            await hub.heard.until(lambda: FIRST in hub.heard.standing(A))
            _ = await host.hooked(member, "Stop", last_assistant_message="Closing", stop_hook_active=False,
                                  prompt_id="turn", permission_mode="default")
            await asked
            if change == "disconnect":
                hub.channels[A][-1].drop("gone")
                await hub.heard.until(lambda: bool(hub.heard.losses))
            else:
                if change == "rename":
                    _ = member.transcript.write_text('{"type":"custom-title","customTitle":"mine"}\n')
                elif change == "unwritable":
                    (host.home.spool / f"{member.id}.{member.pid}.aBcDeFgH.title").mkdir()
                else:
                    _ = marker.write_text("newToken")
                    _ = await host.hooked(member, "SessionStart", source="resume")
                reply.set_result("Old suggestion")
                await judged
                assert FIRST in hub.heard.standing(A) and not hub.heard.losses
        assert not any(path.is_file() for path in host.home.spool.glob("*.title"))
        assert host.reporter.standing()[FIRST].name != "Old suggestion"


async def test_an_older_hub_keeps_receiving_reported_sessions_without_any_naming_requests(tmp_path: Path) -> None:
    clock = VirtualClock()
    hub = Hub(tmp_path / "hub", clock)
    host = peer(tmp_path / "host", clock, naming=True)
    member = await host.started(FIRST, 1)
    host.home.spool.mkdir(exist_ok=True)
    _ = (host.home.spool / f".{FIRST}.{member.pid}.naming").write_text("aBcDeFgH")
    _ = member.transcript.write_text("")
    async with running(hub, reporting(hub, host, A, hub.enroll(A))):
        await hub.heard.until(lambda: FIRST in hub.heard.standing(A))
        _ = await host.hooked(member, "Stop", last_assistant_message="Finished", stop_hook_active=False,
                              prompt_id="turn", permission_mode="default")
        assert host.names is not None and host.names.scope is None and not host.names.turns
        _ = await host.started(SECOND, 2)
        await hub.heard.until(lambda: SECOND in hub.heard.standing(A))
        assert not list(host.home.spool.glob("*.title"))


async def test_a_queued_stop_cannot_adopt_a_user_rename_as_its_original_baseline(tmp_path: Path) -> None:
    clock = VirtualClock()
    hub = Hub(tmp_path / "hub", clock, naming=True)
    host = peer(tmp_path / "host", clock, naming=True)
    first = await host.started(FIRST, 1)
    second = await host.started(SECOND, 2)
    host.home.spool.mkdir(exist_ok=True)
    for member in (first, second):
        _ = (host.home.spool / f".{member.id}.{member.pid}.naming").write_text("aBcDeFgH")
        _ = member.transcript.write_text("")
    asked: asyncio.Future[None] = asyncio.get_running_loop().create_future()
    resume: asyncio.Future[str] = asyncio.get_running_loop().create_future()
    finished: asyncio.Future[None] = asyncio.get_running_loop().create_future()
    contexts: list[str] = []

    async def name(context: str) -> str:
        contexts.append(context)
        if len(contexts) == 1:
            asked.set_result(None)
            return await resume
        return "Stale suggestion"

    def record(entry: Entry) -> None:
        host.recorded.append(entry)
        if isinstance(entry, WideEvent) and entry.event == "name.judged" and entry.facts.get("session") == SECOND:
            finished.set_result(None)

    assert host.names is not None
    host.names.record = record
    hub.listener.name = name
    async with running(hub, reporting(hub, host, A, hub.enroll(A))):
        await hub.heard.until(lambda: SECOND in hub.heard.standing(A))
        for member, prompt in ((first, "first"), (second, "second")):
            _ = await host.hooked(member, "Stop", last_assistant_message=prompt, stop_hook_active=False,
                                  prompt_id=prompt, permission_mode="default")
            if member == first:
                await asked
        _ = second.transcript.write_text('{"type":"custom-title","customTitle":"User chose this"}\n')
        resume.set_result("First work")
        await finished
        assert "User chose this" not in contexts[-1]
        await host.reader.read()
        assert host.reporter.standing()[SECOND].name == "User chose this"
        assert not list(host.home.spool.glob(f"{SECOND}.*.title"))


async def test_each_hosts_sessions_reach_the_hub_as_that_hosts_the_hubs_own_among_them(tmp_path: Path) -> None:
    clock = VirtualClock()
    hub = Hub(tmp_path / "hub", clock)
    a, b, own = peer(tmp_path / "a", clock), peer(tmp_path / "b", clock), peer(tmp_path / "own", clock)
    # Each started before its host connects: the first snapshot holds it.
    await a.started(FIRST, 1)
    await b.started(SECOND, 2)
    await own.started(FIRST, 1)
    async with running(
        hub,
        reporting(hub, a, A, hub.enroll(A)),
        reporting(hub, b, B, hub.enroll(B)),
        report_own(hub.listener, own.reporter),
    ):
        await hub.heard.until(
            lambda: all(
                hub.heard.standing(name) == host.reporter.standing() != {}
                for name, host in ((A, a), (B, b), (HUB, own))
            )
        )
        assert [(name, list(hub.heard.standing(name))) for name in (A, B, HUB)] == [
            (A, [FIRST]),
            (B, [SECOND]),
            (HUB, [FIRST]),
        ]
        assert hub.heard.standing(A)[FIRST].cwd == Path("/code/1")
        # One epoch for each connection, the hub's own among them, and each one's snapshot first.
        orders = [order for name in (A, B, HUB) for order in hub.heard.orders(name)]
        assert sorted(order.epoch for order in orders) == [1, 2, 3]
        assert {order.n for order in orders} == {0}
        assert all(isinstance(report.message, HostSnapshot) for report in hub.heard.reports)
        assert (a.delivering.now, b.delivering.now) == (
            Reached(clock.wall(), clock.wall()),
            Reached(clock.wall(), clock.wall()),
        )


async def test_phone_and_voice_read_the_selected_hosts_session_with_the_same_id_and_project(tmp_path: Path) -> None:
    clock = VirtualClock()
    hub = Hub(tmp_path / "hub", clock)
    studio, desk = peer(tmp_path / "studio", clock), peer(tmp_path / "desk", clock)
    remote = studio.joined(FIRST, 1)
    local = desk.joined(FIRST, 1)
    studio.sessions.hear(SessionJoined(remote, "startup"))
    desk.sessions.hear(SessionJoined(local, "startup"))
    assert remote.id == local.id and remote.cwd == local.cwd
    for member, words in ((remote, "Studio built the index."), (local, "Desk is compiling.")):
        record = {"type": "assistant", "uuid": "r1", "message": {"content": [{"type": "text", "text": words}]}}
        _ = member.transcript.write_text(json.dumps(record, separators=(",", ":")) + "\n")
    read = selected_reader(hub.heard.registry, hub.listener, clock)
    voice = session_detail_tool(read)
    page = web.Application()
    routes = page.add_routes([detail_route(clock, read, "key", hub.entries.append)])
    route = next(route for route in routes if route.method == "GET")
    async with running(hub, report_own(hub.listener, desk.reporter), reporting(hub, studio, A, hub.enroll(A))):
        await hub.heard.until(lambda: all(FIRST in hub.heard.standing(name) for name in (A, HUB)))
        studio_result, desk_result = await asyncio.gather(
            voice.body(host=A, session_id=FIRST), voice.body(host=HUB, session_id=FIRST)
        )
        assert (studio_result["text"], desk_result["text"]) == ("Studio built the index.", "Desk is compiling.")
        assert studio_result["observed_at"] == studio_result["read_at"] == clock.wall().isoformat()
        _ = studio.sessions.hold(
            PermissionRequested(FIRST, at=0.0, request=RequestId("a"), on=Permission("Bash", TOOL_INPUT), mode=None)
        )
        await hub.heard.until(lambda: isinstance(hub.heard.standing(A)[FIRST].standing, HeldDialog))
        selected = await voice.body(host=A, session_id=FIRST)
        assert selected["kind"] == "dialog"
        assert "rm -r build" in str(selected["text"])
        assert selected["permission_request"] == "a"
        assert selected["host_epoch"] == hub.heard.orders(A)[-1].epoch
        assert "permission_request" not in desk_result
        for auth, status in (("", 401), ("Bearer key", 200)):
            req = make_mocked_request(
                "GET", f"/sessions/detail?host={A}&session_id={FIRST}", headers={"Authorization": auth}, app=page
            )
            response = await route.handler(req)
            assert isinstance(response, web.Response) and response.status == status
            if status == 200:
                assert json.loads(response.text or "") == selected
        malformed = make_mocked_request(
            "GET", "/sessions/detail?host=%2F", headers={"Authorization": "Bearer key"}, app=page
        )
        assert (await route.handler(malformed)).status == 400
        events = [event for event in hub.entries if isinstance(event, WideEvent) and event.event == "sessions.detail"]
        assert events[-1].error and events[-2].facts["outcome"] == "dialog"
        assert (events[-2].facts["host"], events[-2].facts["session"]) == (A, FIRST)
        hub.channels[A][0].drop("network down")
        await hub.heard.until(lambda: bool(hub.heard.losses))
        stale = await read(session_ref(A, FIRST))
        assert stale["kind"] == "stale" and stale["observed_at"] == clock.wall().isoformat()
        assert unenroll(hub.home, A)
        assert (await read(session_ref(A, FIRST)))["kind"] == "absent"


async def test_a_directed_permission_answers_only_the_observed_request_on_its_own_host(tmp_path: Path) -> None:
    clock = VirtualClock()
    hub = Hub(tmp_path / "hub", clock)
    route: hostaction.DirectsActions = hub.listener
    desk, studio = peer(tmp_path / "desk", clock), peer(tmp_path / "studio", clock)
    request = RequestId("same-hook-id")

    def hold(host: Peer, request: RequestId) -> asyncio.Future[HookReply]:
        return host.sessions.hold(PermissionRequested(FIRST, 0.0, request, Permission("Bash", TOOL_INPUT), None))

    for host in (desk, studio):
        await host.started(FIRST, 1)
    local, remote = hold(desk, request), hold(studio, request)
    own: Coroutine[object, object, None] = report_own(hub.listener, desk.reporter, clock.uuid())
    async with running(hub, own, reporting(hub, studio, A, hub.enroll(A))):
        await hub.heard.until(lambda: all(FIRST in hub.heard.standing(name) for name in (HUB, A)))
        epoch = hub.heard.orders(A)[0].epoch
        decision = Deny("Leave this build in place.")
        operation = hostaction.AnswerPermission(request, decision)
        selected = await selected_reader(hub.heard.registry, hub.listener, clock)(session_ref(A, FIRST))
        member = selected["host_membership"]
        assert isinstance(member, str)
        assert (await route.act_at(A, FIRST, epoch, operation, member)).status == "answered"
        assert await remote == decision
        assert not local.done()
        replacement = hold(studio, RequestId("new-hook"))
        assert (await route.act_at(A, FIRST, epoch, operation, member)).status == "unwritten"
        assert not replacement.done()
        assert not local.done()
        assert unenroll(hub.home, A)
        new = hostaction.AnswerPermission(RequestId("new-hook"), Allow())
        assert (await route.act_at(A, FIRST, epoch, new, member)).status == "unwritten"
        assert not replacement.done()


async def test_a_restart_with_the_same_session_id_pid_and_hook_id_cannot_receive_an_earlier_answer(
    tmp_path: Path,
) -> None:
    clock = VirtualClock()
    hub = Hub(tmp_path / "hub", clock)
    studio = peer(tmp_path / "studio", clock)
    member = studio.joined(FIRST, 1)
    await studio.sessions.apply(SessionJoined(member, "startup"))
    request = RequestId("same hook")
    wait = PermissionRequested(FIRST, 0.0, request, Permission("Bash", TOOL_INPUT), None)
    first = studio.sessions.hold(wait)
    route: hostaction.DirectsActions = hub.listener
    read = selected_reader(hub.heard.registry, hub.listener, clock)
    async with running(hub, reporting(hub, studio, A, hub.enroll(A))):
        await hub.heard.until(lambda: FIRST in hub.heard.standing(A))
        shown = await read(session_ref(A, FIRST))
        original = shown["host_membership"]
        assert isinstance(original, str)
        await studio.sessions.apply(Located(replace(member)))
        assert (await read(session_ref(A, FIRST)))["host_membership"] == original
        await studio.sessions.apply(SessionJoined(replace(member), "resume"))
        assert first.done()
        replacement = studio.sessions.hold(wait)
        operation = hostaction.AnswerPermission(request, Allow())
        epoch = hub.heard.orders(A)[0].epoch
        assert (await route.act_at(A, FIRST, epoch, operation, original)).status == "unwritten"
        assert not replacement.done()
        current = (await read(session_ref(A, FIRST)))["host_membership"]
        assert isinstance(current, str)
        assert current != original
        assert (await route.act_at(A, FIRST, epoch, operation, current)).status == "answered"
        assert await replacement == Allow()


async def test_duplicate_and_expired_receipts_never_repeat_the_host_action() -> None:
    started: list[int] = []
    release = asyncio.Event()

    async def write(action: hostaction.Action) -> hostaction.Outcome:
        started.append(action.number)
        await release.wait()
        return hostaction.Outcome("written", "The host wrote Escape.")

    perform: Callable[[hostaction.Action], Coroutine[object, object, hostaction.Outcome]] = write
    owner = hostaction.ReceivedActions(CONNECTION, perform)
    first = hostaction.Action(CONNECTION, 1, FIRST, hostaction.PressEscape(), "member")
    async with asyncio.TaskGroup() as group:
        pending = owner.receive(first, group)
        assert owner.receive(first, group) is pending
        assert (await owner.receive(replace(first, session=SECOND), group)).status == "unwritten"
        release.set()
        assert (await pending).status == "written"
        assert owner.receive(first, group) is pending
        for n in range(2, hostaction.MAX_ACTIONS + 2):
            assert (await owner.receive(replace(first, number=n), group)).status == "written"
        assert (await owner.receive(first, group)).status == "possibly_written"
        assert (await owner.receive(replace(first, connection="old"), group)).status == "possibly_written"
        assert started == list(range(1, hostaction.MAX_ACTIONS + 2))


async def test_a_missing_action_receipt_is_uncertain_and_never_replayed_on_reconnect(tmp_path: Path) -> None:
    clock = VirtualClock()
    hub = Hub(tmp_path / "hub", clock)
    route: hostaction.DirectsActions = hub.listener
    token = hub.enroll(A)
    channel = InProcess(action_scope=CONNECTION)
    admitted = hub.listener.admits(A, bearer(token), CONNECTION)
    assert isinstance(admitted, Enrolled)
    requests: asyncio.Queue[str] = asyncio.Queue()
    operation = hostaction.PressEscape()
    member = "original"
    incoming: Incoming[str] = requests
    host: HostEnd = channel.host

    def serve(link: InProcess) -> Coroutine[object, object, None]:
        return hub.listener.serve(admitted, link.hub)

    async with running(hub, serve(channel), host.ended(requests.put_nowait)):
        await channel.host.send(encoded(HostSnapshot(())))
        await hub.heard.until(lambda: len(hub.heard.reports) == 1)
        epoch = hub.heard.orders(A)[0].epoch
        issued: Awaitable[hostaction.Outcome] = route.act_at(A, FIRST, epoch, operation, member)
        pending = asyncio.ensure_future(issued)
        dispatched = hostaction.Action.parse(Payload.parse((await incoming.get()).encode()))
        assert (dispatched.session, dispatched.connection, dispatched.operation) == (FIRST, CONNECTION, operation)
        channel.drop("lost after receiving the key")
        assert (await pending).status == "possibly_written"
        replacement = InProcess()
        async with running(hub, serve(replacement)):
            await replacement.host.send(encoded(HostSnapshot(())))
            await hub.heard.until(lambda: len(hub.heard.reports) == 2)
            assert (await route.act_at(A, FIRST, epoch, operation, member)).status == "unwritten"
            legacy_epoch = hub.heard.orders(A)[-1].epoch
            assert (await route.act_at(A, FIRST, legacy_epoch, operation, member)).status == "unwritten"


class DeliveredReport:
    """Deliver the real frame to the hub, then hold the return from its host's send."""

    def __init__(self, host: HostEnd, hold: Callable[[HostMessage], bool]) -> None:
        self._host = host
        self._hold = hold
        self.delivered: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        self.release: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        self._requests: asyncio.Queue[ReadRequest] = asyncio.Queue()
        self.requests: Incoming[ReadRequest] = self._requests

    async def send(self, frame: str) -> None:
        await self._host.send(frame)
        if self.delivered.done() or Payload.parse(frame.encode()).text("kind") == "detail":
            return
        if self._hold(decoded(frame)):
            self.delivered.set_result(None)
            await self.release

    async def ended(self, heard: Callable[[str], str | None] | None = None, /) -> Closed:
        if heard is None:
            return await self._host.ended()

        def accepted(frame: str) -> str | None:
            reply = heard(frame)
            self._requests.put_nowait(request_from(frame))
            return reply

        return await self._host.ended(accepted)

    async def close(self, closing: Closing) -> None:
        await self._host.close(closing)


class Reports(Protocol):
    def report(self, channel: HostEnd) -> Awaitable[Reported]: ...


@pytest.mark.parametrize("in_snapshot", [True, False], ids=["snapshot", "delta"])
async def test_first_detail_reads_the_report_already_delivered_to_the_hub(tmp_path: Path, in_snapshot: bool) -> None:
    clock = VirtualClock()
    hub = Hub(tmp_path / "hub", clock)
    peer_on_link = peer(tmp_path / "host", clock)
    await peer_on_link.started(FIRST, 1)
    if in_snapshot:
        await peer_on_link.started(SECOND, 2)
    host = await hub.connect(A, hub.enroll(A))(CONNECTION)
    assert not isinstance(host, (NoAnswer, NotAdmitted))

    def held(report: HostMessage) -> bool:
        if in_snapshot:
            return isinstance(report, HostSnapshot)
        return isinstance(report, SessionUpdate) and report.session.id == SECOND

    gated = DeliveredReport(host, held)
    read_at: DetailHost = hub.listener
    reports: Reports = peer_on_link.reporter
    async with running(hub, reports.report(gated)):
        try:
            if not in_snapshot:
                await hub.heard.until(lambda: FIRST in hub.heard.standing(A))
                await peer_on_link.started(SECOND, 2)
            await gated.delivered
            await hub.heard.until(lambda: SECOND in hub.heard.standing(A))
            epoch = hub.heard.orders(A)[-1].epoch
            detail = asyncio.ensure_future(read_at.read_at(A, SECOND, epoch))
            noticed = await gated.requests.get()
            assert noticed.session == SECOND
            # The request has entered the host's listener and its detail worker can run while the send is still held.
            await settled()
            assert not detail.done()
            if not in_snapshot:
                unaffected = await read_at.read_at(A, FIRST, epoch)
                assert isinstance(unaffected, Detail) and unaffected.kind == "standing"
                assert not detail.done()
        finally:
            gated.release.set_result(None)
        first = await detail
        assert isinstance(first, Detail) and first.kind == "standing"
        assert first.membership == hub.heard.standing(A)[SECOND].generation

        ended = peer_on_link.sessions.membership(SECOND)
        assert ended is not None
        await peer_on_link.hooked(ended, "SessionEnd", reason="exit")
        await hub.heard.until(lambda: SECOND not in hub.heard.standing(A))
        gone = await read_at.read_at(A, SECOND, epoch)
        assert isinstance(gone, Detail) and gone.kind == "gone"


async def test_a_link_lost_sending_a_rename_before_a_detail_answer_ends_normally() -> None:
    channel = InProcess()

    async def refresh(session: SessionId) -> Detail:
        updated = HostSession(session, Path("/work/Shop"), "cart", AtRest())
        channel.drop("lost during rename")
        await channel.host.send(encoded(SessionUpdate(updated)))
        return Detail("gone", "The name changed.")

    resolve: Callable[[SessionId], Awaitable[Detail]] = refresh
    await channel.hub.request(ReadRequest("1" * 32, FIRST).frame())
    closed = await listening(channel.host, resolve)
    assert closed == dropped("lost during rename")


async def test_a_retry_while_timed_out_reads_still_run_leaves_the_host_reporting(tmp_path: Path) -> None:
    clock = VirtualClock()
    hub = Hub(tmp_path / "hub", clock)
    host = await hub.connect(A, hub.enroll(A))(CONNECTION)
    assert not isinstance(host, (NoAnswer, NotAdmitted))
    entered, finished, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
    started = completed = 0

    async def slow(session: SessionId) -> Detail:
        nonlocal started, completed
        assert session == FIRST
        started += 1
        if started == MAX_READS:
            entered.set()
        await release.wait()
        completed += 1
        if completed == MAX_READS:
            finished.set()
        return Detail("update", "ready")

    read = selected_reader(hub.heard.registry, hub.listener, clock)
    ref = session_ref(A, FIRST)
    reported = HostSession(FIRST, Path("/code/shared"), None, AtRest())
    resolve: Callable[[SessionId], Awaitable[Detail]] = slow
    async with running(hub, listening(host, resolve)):
        await host.send(encoded(HostSnapshot((reported,))))
        await hub.heard.until(lambda: FIRST in hub.heard.standing(A))
        pending = [asyncio.ensure_future(read(ref)) for _ in range(MAX_READS)]
        await entered.wait()
        clock.advance(11)
        assert all("in time" in str(result["text"]) for result in await asyncio.gather(*pending))
        busy = await read(ref)
        assert busy["kind"] == "unavailable" and "earlier detail reads" in str(busy["text"])
        await host.send(encoded(SessionUpdate(replace(reported, name="still reporting"))))
        await hub.heard.until(lambda: hub.heard.standing(A)[FIRST].name == "still reporting")
        release.set()
        await finished.wait()
        assert (await read(ref))["text"] == "ready"
        assert len(hub.channels[A]) == 1


async def test_replaced_and_revoked_connections_cannot_supply_an_inflight_detail(tmp_path: Path) -> None:
    clock = VirtualClock()
    hub = Hub(tmp_path / "hub", clock)
    token = hub.enroll(A)
    read = selected_reader(hub.heard.registry, hub.listener, clock)
    ref = session_ref(A, FIRST)
    reported = HostSession(FIRST, Path("/code/shared"), None, AtRest())
    link = InProcess()
    admitted = hub.listener.admits(A, bearer(token), CONNECTION)
    assert isinstance(admitted, Enrolled)
    requests: asyncio.Queue[str] = asyncio.Queue()
    incoming: Incoming[str] = requests

    def receive(host: HostEnd) -> Awaitable[Closed]:
        return host.ended(requests.put_nowait)

    def serve(channel: InProcess) -> Coroutine[object, object, None]:
        return hub.listener.serve(admitted, channel.hub)

    async with running(hub, serve(link), receive(link.host)):
        await link.host.send(encoded(HostSnapshot((reported,))))
        await hub.heard.until(lambda: FIRST in hub.heard.standing(A))
        first = asyncio.ensure_future(read(ref))
        original = request_from(await incoming.get())
        replacement = InProcess(detail_supported=False)
        async with running(hub, serve(replacement)):
            await replacement.host.send(encoded(HostSnapshot((reported,))))
            await hub.heard.until(lambda: len(hub.heard.reports) == 2)
            assert (await first)["kind"] == "unavailable"
            assert "version" in str((await read(ref))["text"])
            with pytest.raises(Ended):
                await link.host.send(original.answer(Detail("update", "old reply")))
        new = InProcess()
        async with running(hub, serve(new), receive(new.host)):
            await new.host.send(encoded(HostSnapshot((reported,))))
            await hub.heard.until(lambda: len(hub.heard.reports) == 3)
            late = asyncio.ensure_future(read(ref))
            old = request_from(await incoming.get())
            clock.advance(11)
            assert "in time" in str((await late)["text"])
            retry = asyncio.ensure_future(read(ref))
            current = request_from(await incoming.get())
            assert old.id != current.id
            await new.host.send(old.answer(Detail("update", "timed out")))
            assert unenroll(hub.home, A)
            await new.host.send(current.answer(Detail("update", "withdrawn")))
            result = await retry
            assert result["kind"] == "absent" and "withdrawn" not in str(result)


async def test_a_hook_held_at_a_dialog_reaches_the_hub_as_held_and_answering_it_at_the_keyboard_lets_it_go(
    tmp_path: Path,
) -> None:
    clock = VirtualClock()
    hub = Hub(tmp_path / "hub", clock)
    a = peer(tmp_path / "a", clock)
    membership = await a.started(FIRST, 1)
    async with running(hub, reporting(hub, a, A, hub.enroll(A))):
        await hub.heard.until(lambda: FIRST in hub.heard.standing(A))
        asking = await a.asked(membership, **ASK)
        await hub.heard.until(lambda: isinstance(hub.heard.standing(A)[FIRST].standing, HeldDialog))
        held = hub.heard.standing(A)[FIRST].standing
        assert isinstance(held, HeldDialog)
        assert held.asks == "permission"
        # The request an answer from the hub would name is the one the host holds.
        assert held == a.reporter.standing()[FIRST].standing
        # Answered at the dialog: the tool it asked to run ran.
        ran = await a.hooked(membership, "PostToolUse", tool_name="Bash", tool_input=TOOL_INPUT, tool_response={})
        assert ran is None
        # Let go with nothing printed: the answer given at the dialog stands.
        assert await asking.printed() == ""
        await hub.heard.until(lambda: not isinstance(hub.heard.standing(A)[FIRST].standing, HeldDialog))
        assert hub.heard.standing(A) == a.reporter.standing()


async def test_a_reader_observes_a_rename_and_wakes_the_reporter(tmp_path: Path) -> None:
    clock = VirtualClock()
    hub = Hub(tmp_path / "hub", clock)
    a = peer(tmp_path / "a", clock)
    membership = await a.started(FIRST, 1)
    async with running(hub, reporting(hub, a, A, hub.enroll(A))):
        await hub.heard.until(lambda: FIRST in hub.heard.standing(A))
        before = hub.heard.standing(A)[FIRST]
        # A /rename has no hook. The Reader observes the title on its next pass.
        # Written compact, as Claude Code writes its records: a title is found by its bytes before it is parsed.
        _ = membership.transcript.write_text(
            json.dumps(
                {"type": "custom-title", "customTitle": "fix the build", "sessionId": FIRST}, separators=(",", ":")
            )
            + "\n"
        )
        await a.reader.read()
        await hub.heard.until(lambda: hub.heard.standing(A)[FIRST].name is not None)
        assert clock.now() == 0
        assert hub.heard.standing(A)[FIRST] == replace(before, name="fix the build")
        assert isinstance(hub.heard.reports[-1].message, SessionUpdate)


async def test_a_session_that_ends_on_its_host_ends_at_the_hub(tmp_path: Path) -> None:
    clock = VirtualClock()
    hub = Hub(tmp_path / "hub", clock)
    a = peer(tmp_path / "a", clock)
    membership = await a.started(FIRST, 1)
    async with running(hub, reporting(hub, a, A, hub.enroll(A))):
        await hub.heard.until(lambda: FIRST in hub.heard.standing(A))
        await a.hooked(membership, "SessionEnd", reason="exit")
        await hub.heard.until(lambda: FIRST not in hub.heard.standing(A))
        assert hub.heard.reports[-1].message == SessionEnded(FIRST)


async def test_a_dropped_connection_is_made_again_a_retry_later_and_starts_from_a_snapshot_of_then(
    tmp_path: Path,
) -> None:
    clock = VirtualClock()
    hub = Hub(tmp_path / "hub", clock)
    a = peer(tmp_path / "a", clock)
    await a.started(FIRST, 1)
    async with running(hub, reporting(hub, a, A, hub.enroll(A))):
        await hub.heard.until(lambda: FIRST in hub.heard.standing(A))
        # A connection that stood before it dropped, as one that delivered does.
        clock.advance(STOOD_SECONDS)
        hub.channels[A][0].drop("the network went away")
        await a.started(SECOND, 2)
        await clock.sleeping(clock.at + RETRY_SECONDS)
        # Still connecting as it waits: a drop says nothing of the hub until an attempt fails.
        assert (a.delivering.now, len(hub.channels[A])) == (Connecting(), 1)
        clock.advance(RETRY_SECONDS)
        await hub.heard.until(lambda: len(hub.channels[A]) == 2 and SECOND in hub.heard.standing(A))
        # Lost on its epoch; the next connection's reports are of a later one, its snapshot first.
        assert hub.heard.losses == [(A, 1, dropped("the network went away"))]
        later = [report for report in hub.heard.reports if report.order.epoch == 2]
        assert later[0].order == HostOrder(2, 0)
        assert isinstance(later[0].message, HostSnapshot)
        assert hub.heard.standing(A) == a.reporter.standing()
        assert a.delivering.now == Reached(clock.wall(), clock.wall())


@dataclass
class Stalling:
    """A host's end that sends its first frame and stalls on every one after, until it is dropped: a connection whose far
    end stopped reading."""

    sent: list[str] = field(default_factory=list[str])
    opened: asyncio.Event = field(default_factory=asyncio.Event)
    stalled: asyncio.Event = field(default_factory=asyncio.Event)
    _ended: asyncio.Future[Closed] = field(default_factory=lambda: asyncio.get_running_loop().create_future())

    async def send(self, frame: str) -> None:
        if self.sent:
            self.stalled.set()
            raise Ended(await asyncio.shield(self._ended))
        self.sent.append(frame)
        self.opened.set()

    async def ended(self, _heard: Callable[[str], str | None] | None = None, /) -> Closed:
        return await asyncio.shield(self._ended)

    async def close(self, closing: Closing) -> None:
        if not self._ended.done():
            self._ended.set_result(closed_by(closing))

    def drop(self) -> None:
        self._ended.set_result(dropped("stalled"))


async def test_a_connection_that_ends_while_a_change_is_unsent_says_how_far_behind_it_left_the_hub(
    tmp_path: Path,
) -> None:
    clock = VirtualClock()
    a = peer(tmp_path / "a", clock)
    await a.started(FIRST, 1)
    channel = Stalling()
    reporting = asyncio.ensure_future(a.reporter.report(channel))
    try:
        await channel.opened.wait()
        # [LAW:no-ambient-temporal-coupling] the end comes while the update is being sent, forced by the stall.
        await a.started(SECOND, 2)
        await channel.stalled.wait()
        channel.drop()
        reported = await reporting
    finally:
        await cancel_and_wait(reporting)
    assert decoded(channel.sent[0]) == HostSnapshot((a.reporter.standing()[FIRST],))
    assert (reported.closed, reported.behind) == (dropped("stalled"), 1)


# What a hub answers one attempt with: nothing, a refusal, or a connection it admits and ends at once, replaced by
# another machine's under the same name or as it stops, or that drops as it is made.
Answer = Literal["nothing", "refused", "replaced", "dropped", "stopped"]


@dataclass
class Scripted:
    """A hub that answers each attempt as `answers` says, in order."""

    answers: list[Answer]

    async def __call__(self, _connection: str) -> HostEnd | NotAdmitted | NoAnswer:
        match self.answers.pop(0):
            case "nothing":
                return NoAnswer("nothing answered")
            case "refused":
                return NotAdmitted("the hub refused studio")
            case "replaced":
                return await ended_at_once(
                    Closing(CloseCode.REPLACED, "a later connection from this host replaced this one")
                )
            case "dropped":
                channel = InProcess()
                channel.drop("the network went away")
                return channel.host
            case "stopped":
                return await ended_at_once(Closing(CloseCode.STOPPED, "the hub stopped"))


async def ended_at_once(closing: Closing) -> HostEnd:
    """A host's end of a connection its hub ended as it admitted it."""
    channel = InProcess()
    await channel.hub.close(closing)
    return channel.host


async def test_attempts_that_fail_wait_twice_as_long_each_to_a_bound_and_only_one_the_hub_ended_well_waits_the_least_again(
    tmp_path: Path,
) -> None:
    clock = VirtualClock(AT)
    a = peer(tmp_path / "a", clock)
    # A connection replaced or dropped as it opens is a failure, backed off as one: two machines joined as one host, or
    # a path that drops each connection, reach the hub less and less often, rather than at once forever.
    answers: list[Answer] = [
        "nothing",
        "nothing",
        "nothing",
        "refused",
        "refused",
        "refused",
        "replaced",
        "dropped",
        "stopped",
        "nothing",
    ]
    hub = Scripted(answers)
    entries: list[Entry] = []
    reporting = asyncio.ensure_future(keep_reporting(hub, a.reporter, a.delivering, clock, entries.append))
    try:
        # [LAW:dataflow-not-control-flow] every attempt is followed by its wait, an admitted one's among them.
        for wait in (1.0, 2.0, 4.0, 8.0, 16.0, 30.0, 30.0, 30.0, 1.0):
            await clock.sleeping(clock.at + wait)
            clock.advance(wait)
        await clock.sleeping(clock.at + 2.0)
    finally:
        await cancel_and_wait(reporting)
    assert hub.answers == []
    # [LAW:nothing-unseen] each attempt is an event, failed as the hub stops being reached and again as why changes alone.
    attempts = [each for each in events(entries) if each.event == "host.connection"]
    replaced = "another connection as this host replaced this one, as a second machine joined with its code would: a later connection from this host replaced this one"
    dropped_early = "the connection the hub admitted dropped before it stood 20s: the network went away"
    assert [each.error for each in attempts] == [
        "nothing answered",
        None,
        None,
        "the hub refused studio",
        None,
        None,
        replaced,
        dropped_early,
        None,
        None,
    ]


@dataclass
class Breaking(HostEnd):
    """A host's end whose every send raises: a fault in the host's own agent, which the hub is told of as it closes."""

    closed: list[Closed] = field(default_factory=list[Closed])
    _ended: asyncio.Future[Closed] = field(default_factory=lambda: asyncio.get_running_loop().create_future())

    @override
    async def send(self, frame: str) -> None:
        raise RuntimeError("boom")

    @override
    async def ended(self, _heard: Callable[[str], str | None] | None = None, /) -> Closed:
        return await asyncio.shield(self._ended)

    @override
    async def close(self, closing: Closing) -> None:
        self.closed.append(closed_by(closing))


async def test_a_host_agent_that_stops_or_fails_tells_its_hub_which_as_it_ends(tmp_path: Path) -> None:
    clock = VirtualClock()
    hub = Hub(tmp_path / "hub", clock)
    a = peer(tmp_path / "a", clock)
    agent = asyncio.ensure_future(reporting(hub, a, A, hub.enroll(A)))
    try:
        await hub.heard.until(lambda: hub.heard.reports != [])
    finally:
        await cancel_and_wait(agent)
    await hub.heard.until(lambda: hub.heard.losses != [])
    await cancel_and_wait(*hub.serving)
    assert hub.heard.losses == [(A, 1, Closed(CloseCode.GOING_AWAY, "the host's agent stopped"))]
    breaking = Breaking()

    async def connect(_connection: str) -> Breaking:
        return breaking

    with pytest.raises(RuntimeError, match="boom"):
        await keep_reporting(connect, a.reporter, a.delivering, clock, lambda _: None)
    assert breaking.closed == [Closed(CloseCode.INTERNAL_ERROR, "the host's agent failed: RuntimeError: boom")]


# ---- who is admitted


async def test_a_host_the_hub_does_not_hold_or_holds_on_another_token_is_refused_before_any_frame(
    tmp_path: Path,
) -> None:
    clock = VirtualClock(AT)
    hub = Hub(tmp_path / "hub", clock)
    _ = hub.enroll(A)
    stranger, impostor = peer(tmp_path / "c", clock), peer(tmp_path / "a", clock)
    membership = await stranger.started(FIRST, 1)
    async with running(
        hub, reporting(hub, stranger, HostName("cellar"), "made up"), reporting(hub, impostor, A, "not its token")
    ):
        await clock.sleeping(1.0, count=2)
        assert (hub.heard.reports, dict(hub.channels)) == ([], {})
        assert (stranger.delivering.now, impostor.delivering.now) == (
            Unreached("the hub refused cellar", AT),
            Unreached("the hub refused studio", AT),
        )
        # [LAW:no-silent-failure] what the host hears and cannot pass on, its hook's event says.
        refused = await stranger.hooked(
            membership, "PostToolUse", tool_name="Bash", tool_input={"command": "ls"}, tool_response={}
        )
        assert refused == "the hub refused cellar"


def test_the_hubs_own_name_is_never_admitted_whatever_its_store_holds(tmp_path: Path) -> None:
    hub_home = Home(tmp_path)
    with pytest.raises(Rejected, match="this hub's own name"):
        _ = enroll(VirtualClock(), hub_home, HUB, HUB)
    hub_home.hosts.mkdir()
    _ = (hub_home.hosts / "hub.token").write_text("planted")
    listener = Listener(HUB, enrolled(hub_home), Heard(), VirtualClock(), lambda _: None)
    assert isinstance(listener.admits(HUB, bearer("planted"), CONNECTION), Unenrolled)


def test_each_refusal_says_whose_fault_it_is_on_an_event_of_its_own_which_never_carries_the_token(
    tmp_path: Path,
) -> None:
    hub_home = Home(tmp_path)
    token = enroll(VirtualClock(), hub_home, A, HUB)
    entries: list[Entry] = []
    listener = Listener(HUB, enrolled(hub_home), Heard(), VirtualClock(), entries.append)
    asked = [
        ("two words", bearer(token), CONNECTION),
        (A, bearer(token), "unnamed"),
        (B, bearer(token), CONNECTION),
        (A, "", CONNECTION),
        (A, bearer("not its token"), CONNECTION),
    ]
    assert [type(listener.admits(*each)) for each in asked] == [
        Malformed,
        Malformed,
        Unenrolled,
        Unenrolled,
        Unenrolled,
    ]
    with pytest.raises(Rejected) as unnamed:
        _ = host_name("two words")
    assert [event.facts["refused"] for event in events(entries)] == [
        str(unnamed.value),
        "a host names each connection in Hands-Connection, by 32 lowercase hex digits",
        "no host is enrolled at this hub as laptop",
        "the request carries no Authorization",
        "studio is enrolled at this hub on another token",
    ]
    assert all(token not in str(event.facts) for event in events(entries))
    # A store the hub cannot read is the hub's fault, said as its own, and never taken for a host it does not hold.
    _ = (hub_home.hosts / "studio.token").write_bytes(b"\xff")
    assert isinstance(listener.admits(A, bearer(token), CONNECTION), Unread)
    # An admission is no event of its own: the connection it opens is one.
    _ = (hub_home.hosts / "studio.token").write_text(token)
    assert (listener.admits(A, bearer(token), CONNECTION), len(events(entries))) == (
        Enrolled(A, token, ConnectionId(CONNECTION)),
        6,
    )


def events(entries: list[Entry]) -> list[WideEvent]:
    return [each for each in entries if isinstance(each, WideEvent)]


async def test_a_host_unenrolled_while_connected_and_quiet_is_closed_within_a_period_and_refused_again(
    tmp_path: Path,
) -> None:
    clock = VirtualClock()
    hub = Hub(tmp_path / "hub", clock)
    a = peer(tmp_path / "a", clock)
    async with running(hub, reporting(hub, a, A, hub.enroll(A)), hub.checking_enrollments()):
        await hub.heard.until(lambda: hub.heard.orders(A) == [HostOrder(1, 0)])
        assert unenroll(hub.home, A)
        await clock.sleeping(PERIOD)
        clock.advance(PERIOD)
        await hub.heard.until(lambda: hub.heard.losses != [])
        [(host, epoch, closed)] = hub.heard.losses
        assert (host, epoch, closed.code) == (A, 1, CloseCode.UNENROLLED)
        # Its next attempt, a retry later, is refused at the door.
        await clock.sleeping(clock.at + 1.0)
        clock.advance(1.0)
        await clock.sleeping(clock.at + 2.0)
        assert len(hub.channels[A]) == 1
        # Unreached since its connection was closed, saying why its last attempt failed.
        assert a.delivering.now == Unreached("the hub refused studio", clock.wall() - timedelta(seconds=1))


@pytest.mark.parametrize("offline", [False, True], ids=["connected", "disconnected"])
async def test_unenrolling_a_host_withdraws_its_sessions_and_refuses_its_old_connection(
    tmp_path: Path,
    offline: bool,
) -> None:
    clock = VirtualClock()
    hub = Hub(tmp_path / "hub", clock)
    a = peer(tmp_path / "a", clock)
    await a.started(FIRST, 1)
    old_token = hub.enroll(A)
    async with running(hub, reporting(hub, a, A, old_token), hub.checking_enrollments()):
        await hub.heard.until(lambda: FIRST in hub.heard.standing(A))
        if offline:
            hub.channels[A][0].drop("offline")
            await hub.heard.until(lambda: bool(hub.heard.losses))
            assert FIRST in hub.heard.standing(A)
        assert unenroll(hub.home, A)
        await clock.sleeping(PERIOD)
        clock.advance(PERIOD)
        await hub.heard.until(lambda: not hub.heard.registry.snapshot() and bool(hub.heard.losses))
        [(host, epoch, closed)] = hub.heard.losses
        assert (host, epoch) == (A, 1)
        assert closed == (
            dropped("offline")
            if offline
            else Closed(CloseCode.UNENROLLED, "this host's enrollment was removed or made again")
        )
        # The old credential cannot return, even after a new machine takes the same label.
        new_token = hub.enroll(A)
        assert isinstance(hub.listener.admits(A, bearer(old_token), CONNECTION), Unenrolled)
        new = peer(tmp_path / "new", clock)
        async with running(hub, reporting(hub, new, A, new_token)):
            await hub.heard.until(lambda: len(hub.heard.orders(A)) == 2)
            [view] = hub.heard.registry.snapshot()
            assert view.sessions == ()
            assert isinstance(view.connection, Connected)


async def test_a_host_whose_enrollment_the_hub_cannot_read_is_closed_as_the_hubs_failure_saying_why(
    tmp_path: Path,
) -> None:
    clock = VirtualClock()
    hub = Hub(tmp_path / "hub", clock)
    a = peer(tmp_path / "a", clock)
    async with running(hub, reporting(hub, a, A, hub.enroll(A)), hub.checking_enrollments()):
        await hub.heard.until(lambda: hub.heard.orders(A) == [HostOrder(1, 0)])
        _ = (hub.home.hosts / "studio.token").write_bytes(b"\xff")
        await clock.sleeping(PERIOD)
        clock.advance(PERIOD)
        await hub.heard.until(lambda: hub.heard.losses != [])
        [(_, _, closed)] = hub.heard.losses
        assert closed.code == CloseCode.INTERNAL_ERROR
        assert closed.reason.startswith("the hub cannot read this host's enrollment: ")
        # [LAW:nothing-unseen] the hub's own fault, found by the sweep, fails the connection's event as one found at its door does.
        assert [(each.outcome, each.error) for each in events(hub.entries) if each.event == "host.connection"] == [
            ("failed", closed.reason)
        ]
        await clock.sleeping(clock.at + RETRY_SECONDS)
        assert a.delivering.now == Unreached(f"the hub failed: {closed.reason}", clock.wall())


async def test_a_frame_the_hub_cannot_read_closes_its_connection_and_what_came_validly_before_it_stands() -> None:
    snapshot = HostSnapshot((HostSession(FIRST, Path("/code/a"), None, AtRest()),))
    update = SessionUpdate(HostSession(FIRST, Path("/code/a"), "named", AtWork()))
    for bad in (
        "not JSON",
        json.dumps({"kind": "rumour"}),
        json.dumps({"kind": "update", "session": {**SESSION, "cwd": ""}}),
    ):
        heard = Heard()
        entries: list[Entry] = []
        listener = Listener(HUB, lambda _: TOKEN, heard, VirtualClock(), entries.append)
        channel = InProcess()
        for frame in (encoded(snapshot), encoded(update), bad, encoded(SessionEnded(FIRST))):
            await channel.host.send(frame)
        await listener.serve(enrolled_as(CONNECTION), channel.hub)
        closed = await channel.host.ended()
        assert closed.code == CloseCode.INVALID_FRAME_PAYLOAD_DATA
        assert [report.message for report in heard.reports] == [snapshot, update]
        assert heard.losses == [(A, 1, closed)]
        assert [(each.outcome, each.error) for each in events(entries) if each.event == "host.connection"] == [
            ("failed", closed.reason)
        ]


TOKEN = Token("token")


def enrolled_as(connection: str) -> Enrolled:
    """Studio admitted on TOKEN, its connection named `connection`."""
    return Enrolled(A, TOKEN, ConnectionId(connection))


@dataclass
class Frames:
    """A hub's end that receives `frames`, then waits until it is closed: a host that sent them and nothing after."""

    frames: list[str | bytes]
    closed: asyncio.Future[Closed] = field(default_factory=lambda: asyncio.get_running_loop().create_future())

    async def receive(self) -> str | bytes | Closed:
        return self.frames.pop(0) if self.frames else await asyncio.shield(self.closed)

    async def close(self, closing: Closing) -> None:
        self.closed.set_result(closed_by(closing))


@pytest.mark.parametrize(
    "first",
    [encoded(SessionEnded(FIRST)), encoded(HostSnapshot(())).encode()],
    ids=["an end before any snapshot", "a binary frame"],
)
async def test_a_connection_whose_first_frame_is_no_snapshot_in_text_is_closed_unread(first: str | bytes) -> None:
    heard = Heard()
    listener = Listener(HUB, lambda _: TOKEN, heard, VirtualClock(), lambda _: None)
    channel = Frames([first, encoded(HostSnapshot(()))])
    await listener.serve(enrolled_as(CONNECTION), channel)
    assert (channel.closed.result().code, heard.reports) == (CloseCode.INVALID_FRAME_PAYLOAD_DATA, [])


async def test_a_later_connection_from_a_host_replaces_its_earlier_one() -> None:
    heard = Heard()
    listener = Listener(HUB, lambda _: TOKEN, heard, VirtualClock(), lambda _: None)
    earlier, later = InProcess(), InProcess()
    serving = [asyncio.ensure_future(listener.serve(enrolled_as("1" * 32), earlier.hub))]
    try:
        await earlier.host.send(encoded(HostSnapshot(())))
        await heard.until(lambda: len(heard.reports) == 1)
        serving.append(asyncio.ensure_future(listener.serve(enrolled_as("2" * 32), later.hub)))
        await serving[0]
        await later.host.close(Closing(CloseCode.GOING_AWAY, "the host's agent stopped"))
        await serving[1]
    finally:
        await cancel_and_wait(*serving)
    assert heard.losses == [
        (A, 1, Closed(CloseCode.REPLACED, "a later connection from this host replaced this one")),
        (A, 2, Closed(CloseCode.GOING_AWAY, "the host's agent stopped")),
    ]


async def test_a_connection_whose_reading_is_cancelled_is_lost_still_as_one_the_hub_stopped_reading() -> None:
    heard = Heard()
    listener = Listener(HUB, lambda _: TOKEN, heard, VirtualClock(), lambda _: None)
    channel = InProcess()
    serving = asyncio.ensure_future(listener.serve(enrolled_as(CONNECTION), channel.hub))
    await channel.host.send(encoded(HostSnapshot(())))
    await heard.until(lambda: heard.reports != [])
    await cancel_and_wait(serving)
    assert heard.losses == [(A, 1, dropped("the hub stopped reading this connection"))]


async def test_a_connection_served_after_the_hub_ended_is_closed_as_every_other_was() -> None:
    heard = Heard()
    listener = Listener(HUB, lambda _: TOKEN, heard, VirtualClock(), lambda _: None)
    await listener.close_all(Closing(CloseCode.STOPPED, "the hub stopped"))
    channel = InProcess()
    await listener.serve(enrolled_as(CONNECTION), channel.hub)
    assert (await channel.host.ended(), heard.losses) == (
        Closed(CloseCode.STOPPED, "the hub stopped"),
        [(A, 1, Closed(CloseCode.STOPPED, "the hub stopped"))],
    )


@dataclass
class Faulty(Heard):
    """HostReports that raises on every report it is handed: a fault of the hub's own, past the Listener."""

    @override
    def reported(self, report: HostReport) -> None:
        raise RuntimeError("boom")


async def test_a_hub_whose_own_reading_of_a_connection_fails_tells_its_host_so_and_raises_on() -> None:
    reports = Faulty()
    entries: list[Entry] = []
    listener = Listener(HUB, lambda _: TOKEN, reports, VirtualClock(), entries.append)
    channel = InProcess()
    await channel.host.send(encoded(HostSnapshot(())))
    with pytest.raises(RuntimeError, match="boom"):
        await listener.serve(enrolled_as(CONNECTION), channel.hub)
    # [LAW:no-silent-failure] the host hears that the hub failed, never a drop it would make again at once.
    closed = Closed(CloseCode.INTERNAL_ERROR, "RuntimeError: boom")
    assert (await channel.host.ended(), reports.losses) == (closed, [(A, 1, closed)])
    assert [(each.outcome, each.error) for each in events(entries) if each.event == "host.connection"] == [
        ("failed", "RuntimeError: boom")
    ]


# ---- how the hub ends


@pytest.mark.parametrize(
    ("cause", "raised", "closed"),
    [
        (QuitKey(), None, Closed(CloseCode.STOPPED, "the hub stopped")),
        (SettingsEdited(), None, Closed(CloseCode.RESTARTING, "the hub is starting again")),
        (None, CannotStart("no key"), Closed(CloseCode.REFUSED, "no key")),
        (Failing("the hosts' admission", CannotStart("no key")), None, Closed(CloseCode.REFUSED, "no key")),
        (None, RuntimeError("boom"), Closed(CloseCode.INTERNAL_ERROR, "RuntimeError: boom")),
        (
            Failing("the hosts' admission", RuntimeError("boom")),
            None,
            Closed(CloseCode.INTERNAL_ERROR, "RuntimeError: boom"),
        ),
    ],
    ids=["told to stop", "told to start again", "refused to start", "a task refused", "raised", "a task failed"],
)
async def test_each_host_is_told_as_the_hub_ends_whether_it_stopped_starts_again_refused_to_start_or_failed(
    cause: QuitKey | SettingsEdited | Failing | None, raised: BaseException | None, closed: Closed
) -> None:
    heard = Heard()
    listener = Listener(HUB, lambda _: NotEnrolled(), heard, VirtualClock(), lambda _: None)
    channel = InProcess()
    serving = asyncio.ensure_future(listener.serve_own(channel.hub))
    await channel.host.send(encoded(HostSnapshot(())))
    await heard.until(lambda: heard.reports != [])
    stop = Stop()
    if cause is not None:
        stop.tell(cause)
    try:
        assert await hosts_told(listener, stop, None if raised is None else type(raised), raised, None) is False
        assert await channel.host.ended() == closed
    finally:
        await cancel_and_wait(serving)


async def test_a_host_told_its_hub_stopped_or_starts_again_is_silent_and_one_told_it_refused_to_start_is_not(
    tmp_path: Path,
) -> None:
    for code, reason, delivery in (
        (CloseCode.STOPPED, "the hub stopped", HubStopped),
        (CloseCode.RESTARTING, "the hub is starting again", HubRestarting),
        (CloseCode.REFUSED, "no key", Unreached),
    ):
        await closed_on(tmp_path / code.name, Closing(code, reason), delivery)


async def closed_on(root: Path, closing: Closing, delivery: type[HubStopped | HubRestarting | Unreached]) -> None:
    """A host whose hub closes on it with `closing` holds its delivery as `delivery`, and its hooks' events say nothing
    went undelivered unless the hub refused it."""
    clock = VirtualClock()
    hub = Hub(root / "hub", clock)
    a = peer(root / "a", clock)
    membership = await a.started(FIRST, 1)
    async with running(hub, reporting(hub, a, A, hub.enroll(A))):
        await hub.heard.until(lambda: hub.heard.orders(A) != [])
        # Gone as it closes: the attempt made after is answered by nothing.
        hub.up = False
        await hub.listener.close_all(closing)
        await clock.sleeping(clock.at + RETRY_SECONDS)
        assert isinstance(a.delivering.now, delivery)
        answered = await a.hooked(
            membership, "PostToolUse", tool_name="Bash", tool_input={"command": "ls"}, tool_response={}
        )
        assert (answered is not None) == (delivery is Unreached)


async def test_a_permission_decided_while_the_hub_is_unreached_is_still_answered_as_decided(tmp_path: Path) -> None:
    a = peer(tmp_path / "a", VirtualClock(), Unreached("nothing answered", AT))
    membership = await a.started(FIRST, 1)
    asking = await a.asked(membership, **ASK)
    held = await a.stands(FIRST, lambda standing: isinstance(standing, HeldDialog))
    assert isinstance(held, HeldDialog)
    _ = a.sessions.answer(held.request, Allow())
    assert json.loads(await asking.printed())["hookSpecificOutput"]["decision"] == {"behavior": "allow"}


def test_a_host_refused_before_the_upgrade_reads_the_refusal_by_its_status_alone() -> None:
    address = HubAddress("hub.local", HUB_PORT)
    assert {status: unadmitted(address, status).why for status in (400, 401, 418)} == {
        400: "the hub at hub.local:47617 could not read this host's request to connect: the two run versions of hands that connect differently",
        401: (
            "the hub at hub.local:47617 admits no host by this name on this host's token: the host was unenrolled there or enrolled again, which"
            " `hands enroll` there and `hands join` here mend, or the hub cannot read its enrollment, as its own events say"
        ),
        418: "the hub at hub.local:47617 refused this host with a status this hands does not know (418)",
    }


async def test_the_hubs_own_reporting_ended_before_the_run_was_told_to_stop_is_raised_so_the_run_stops(
    tmp_path: Path,
) -> None:
    clock = VirtualClock()
    hub = Hub(tmp_path / "hub", clock)
    own = peer(tmp_path / "own", clock)
    await own.started(FIRST, 1)
    reporting = asyncio.ensure_future(
        until_told(report_own(hub.listener, own.reporter), Stop(), "the hub's own host's reports")
    )
    try:
        await hub.heard.until(lambda: hub.heard.reports != [])
        # Ended by the hub's side alone, as a frame it could not read would end it, with nothing told to stop.
        await hub.listener.close_all(Closing(CloseCode.INVALID_FRAME_PAYLOAD_DATA, "unreadable"))
        with pytest.raises(RuntimeError, match="the hub's own host's reports ended without being told to stop"):
            await reporting
    finally:
        await cancel_and_wait(reporting)


# ---- enrollment


def test_a_host_enrolled_joins_with_the_code_its_hub_prints_and_holds_its_token_where_only_its_user_reads_it(
    tmp_path: Path,
) -> None:
    clock = VirtualClock()
    hub, host = Home(tmp_path / "hub"), Home(tmp_path / "host")
    token = enroll(clock, hub, A, HUB)
    identity = hub_identity(clock, hub)
    joined = Joined(hub_address("hub.local"), A, token, identity.certificate)
    write_joined(host, parsed_join_code(join_code(joined).encode()))
    assert read_joined(host) == joined
    assert joined.address == HubAddress("hub.local", HUB_PORT)
    assert (enrolled(hub)(A), enrolled(hub)(B)) == (token, NotEnrolled())
    # The token admits the host, the identity holds the hub's key, and hub.json carries the token: each the user's alone.
    assert {stat.S_IMODE(path.stat().st_mode) for path in (hub.hosts / "studio.token", identity.path, host.hub)} == {
        0o600
    }
    # Made once: every host joined trusts that one.
    assert hub_identity(clock, hub) == identity
    assert identity.certificate == joined.certificate


def test_a_host_is_enrolled_once_until_it_is_unenrolled(tmp_path: Path) -> None:
    clock = VirtualClock()
    hub = Home(tmp_path)
    first = enroll(clock, hub, A, HUB)
    with pytest.raises(Rejected, match="enrolled already"):
        _ = enroll(clock, hub, A, HUB)
    assert enrolled(hub)(A) == first
    assert unenroll(hub, A)
    assert not unenroll(hub, A)
    assert enrolled(hub)(A) == NotEnrolled()
    assert enroll(clock, hub, A, HUB) != first


@pytest.mark.parametrize(
    ("held", "why"),
    [(b"\xff\xfe", "'utf-8' codec can't decode"), (b" \n", "holds no token")],
    ids=["not UTF-8", "blank"],
)
def test_an_enrollment_the_hub_cannot_read_is_unread_saying_why_and_never_taken_for_a_host_it_does_not_hold(
    tmp_path: Path, held: bytes, why: str
) -> None:
    hub = Home(tmp_path)
    _ = enroll(VirtualClock(), hub, A, HUB)
    _ = (hub.hosts / "studio.token").write_bytes(held)
    enrollment = enrolled(hub)(A)
    assert isinstance(enrollment, UnreadEnrollment)
    assert str(hub.hosts / "studio.token") in enrollment.why
    assert why in enrollment.why


def test_an_enrollment_that_is_no_file_is_unread(tmp_path: Path) -> None:
    hub = Home(tmp_path)
    (hub.hosts / "studio.token").mkdir(parents=True)
    assert isinstance(enrolled(hub)(A), UnreadEnrollment)


def test_a_hub_whose_identity_does_not_parse_or_holds_another_key_enrolls_no_host_and_places_no_token(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    clock = VirtualClock()
    hub = Home(tmp_path / "hub")
    path = hub_identity(clock, hub).path
    key = path.read_text().partition("-----END CERTIFICATE-----\n")[2]
    stranger = hub_identity(clock, Home(tmp_path / "stranger")).certificate
    for held, why in (
        ("not a certificate", "holds no certificate and key"),
        (stranger + key, "holds a key that is not its certificate's"),
    ):
        _ = path.write_text(held)
        with pytest.raises(Rejected, match=f"{path} {why}.*once it is removed, the hub makes one anew"):
            _ = hub_identity(clock, hub)
        assert joining.enroll_host(clock, hub, "studio", None, HUB, "hub.local") != 0
        assert enrolled(hub)(A) == NotEnrolled()
        assert capsys.readouterr().out == ""


def test_a_hub_that_cannot_make_its_identity_refuses_saying_so_and_not_that_removing_it_mends_it(
    tmp_path: Path,
) -> None:
    hub = Home(tmp_path)
    hub.hosts.mkdir()
    hub.hosts.chmod(0o500)
    with pytest.raises(Rejected) as refused:
        _ = hub_identity(VirtualClock(), hub)
    assert str(refused.value).startswith(
        f"{hub.hosts / 'hub.pem'} cannot be made or read: [Errno 13] Permission denied"
    )
    assert "anew" not in str(refused.value)


@pytest.mark.parametrize(
    "code",
    [
        b"",
        b"not a code!",
        b"\xff\xfebm90IGpzb24",
        b"bm90IGpzb24",
        join_code(Joined(HubAddress("hub", 1), A, Token(""), "-----BEGIN CERTIFICATE-----")).encode(),
    ],
    ids=["empty", "not base64", "not ASCII", "not JSON", "no token"],
)
def test_what_is_no_join_code_is_refused_saying_so(code: bytes) -> None:
    with pytest.raises(Rejected):
        _ = parsed_join_code(code)


def test_a_hub_json_that_does_not_parse_is_refused_naming_its_path(tmp_path: Path) -> None:
    home = Home(tmp_path)
    assert read_joined(home) is None
    _ = home.hub.write_text("{")
    with pytest.raises(Rejected, match=str(home.hub)):
        _ = read_joined(home)


@pytest.mark.parametrize(
    ("text", "address", "written"),
    [
        ("hub", HubAddress("hub", HUB_PORT), "hub:47617"),
        ("hub.local:9000", HubAddress("hub.local", 9000), "hub.local:9000"),
        ("[fe80::1]:9000", HubAddress("fe80::1", 9000), "[fe80::1]:9000"),
        ("[fe80::1]", HubAddress("fe80::1", HUB_PORT), "[fe80::1]:47617"),
        ("fe80::1", HubAddress("fe80::1", HUB_PORT), "[fe80::1]:47617"),
    ],
)
def test_a_hubs_address_names_its_port_or_is_at_the_hubs_own_and_is_written_as_a_url_takes_it(
    text: str, address: HubAddress, written: str
) -> None:
    assert (hub_address(text), str(address), hub_address(written)) == (address, written, address)


@pytest.mark.parametrize(
    "text",
    ["", ":9000", "hub:port", "hub:0", "hub:65536", "hub:", "[fe80::1", "[fe80::1]9000", "[hub]:9000", "fe80::zz"],
)
def test_an_address_that_names_no_host_or_no_port_is_refused(text: str) -> None:
    with pytest.raises(Rejected):
        _ = hub_address(text)


@pytest.mark.parametrize(
    ("hostname", "name"),
    [
        ("Studio.local", "studio"),
        ("brandons-mbp", "brandons-mbp"),
        ("Brandon's MacBook Pro.local", "brandon-s-macbook-pro"),
        ("...", "hub"),
    ],
)
def test_the_hubs_own_host_is_named_from_its_machines_hostname_as_one_label(hostname: str, name: str) -> None:
    assert own_host(hostname) == name


@pytest.mark.parametrize("name", ["", "-studio", "studio-", "two words", "a.b", "x" * 64])
def test_a_host_is_named_by_one_dns_label(name: str) -> None:
    with pytest.raises(Rejected):
        _ = host_name(name)


def test_a_hosts_name_is_lowercased_as_its_hub_enrolls_it() -> None:
    assert host_name("Studio") == A


def test_a_file_placed_new_is_never_placed_over_one_already_there(tmp_path: Path) -> None:
    path = tmp_path / "held"
    assert place_new(path, "first", 0o600)
    assert not place_new(path, "second", 0o600)
    assert path.read_text() == "first"
    assert os.listdir(tmp_path) == ["held"]


def test_hands_enroll_prints_the_code_hands_join_takes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    clock = VirtualClock()
    hub, host = Home(tmp_path / "hub"), Home(tmp_path / "host")
    assert joining.enroll_host(clock, hub, "Studio", None, HUB, "hub.local") == 0
    code = capsys.readouterr().out.split("\n\n")[1]
    assert joining.join_hub(host, lambda: f"{code}\n".encode(), processes(), clock.wall, never_waits) == 0
    joined = read_joined(host)
    assert joined is not None
    assert (joined.host, joined.address, joined.token) == (
        A,
        HubAddress("hub.local", HUB_PORT),
        enrolled(hub)(A),
    )
    said = capsys.readouterr().out
    assert "joined the hub at hub.local:47617 as studio" in said
    assert "Run `hands host` here" in said
    assert joining.enroll_host(clock, hub, "studio", None, HUB, "hub.local") == exits.Failed(
        1, f"{A} is enrolled already: `hands unenroll {A}` ends its access, and it can be enrolled again after"
    )
    assert joining.unenroll_host(hub, "studio") == 0
    assert joining.unenroll_host(hub, "studio") == exits.Failed(1, "studio is not enrolled at this hub")
    assert joining.join_hub(host, lambda: b"garbage", processes(), clock.wall, never_waits) != 0


def test_hands_join_refuses_a_code_piped_in_that_is_not_text_saying_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    host = Home(tmp_path)
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(b"\xff\xfe a code mangled on its way\n")))
    assert joining.join_hub(host, joining.pasted_code, processes(), VirtualClock().wall, never_waits) != 0
    assert "hands: not a join code" in capsys.readouterr().err
    assert read_joined(host) is None


def never_waits() -> None:
    raise AssertionError("waited on a restart nothing was asked for")


def test_hands_join_on_a_host_whose_agent_runs_starts_it_again_onto_the_hub_joined(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    clock = VirtualClock()
    hub, host = Home(tmp_path / "hub"), Home(tmp_path / "host")
    assert joining.enroll_host(clock, hub, "studio", None, HUB, "hub.local") == 0
    code = capsys.readouterr().out.split("\n\n")[1]
    before = host_beat(
        "running", Unreached("the hub at hub.local:47617 admits no host by this name on this host's token", AT)
    )
    heartbeat.write(host.status, before)
    table = processes(Running(4242, caught=frozenset({RESTART_SIGNAL})))

    def started_again() -> None:
        # [LAW:one-source-of-truth] the agent exec'd in its own place reads the hub this home joined now, as it starts.
        assert read_joined(host) is not None
        heartbeat.write(host.status, replace(before, started_at=LATER))

    entries: list[Entry] = []
    # Inside the command's own event, as every command runs: what the restart came to is said on it.
    with unit("hands.command", entries.append, begun(clock)):
        assert joining.join_hub(host, lambda: f"{code}\n".encode(), table, lambda: LATER, started_again) == 0
    assert table.signalled == [(4242, RESTART_SIGNAL)]
    assert "hands host restarted" in capsys.readouterr().out
    [command] = events(entries)
    assert isinstance(command.facts["restart"], restart.Restarted)


def test_hands_join_on_a_home_hands_runs_on_says_a_hosts_agent_runs_there_once_it_stops(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    clock = VirtualClock()
    hub, host = Home(tmp_path / "hub"), Home(tmp_path / "host")
    assert joining.enroll_host(clock, hub, "studio", None, HUB, "hub.local") == 0
    code = capsys.readouterr().out.split("\n\n")[1]
    heartbeat.write(
        host.status,
        heartbeat.Status(4242, AT, LATER, heartbeat.HEARTBEAT, "running", 0, None, heartbeat.Run(None, False, ())),
    )
    assert (
        joining.join_hub(host, lambda: f"{code}\n".encode(), processes(Running(4242)), lambda: LATER, never_waits) == 0
    )
    said = capsys.readouterr().out
    assert "hands holds this home as pid 4242" in said
    assert "Run `hands host`" not in said


def test_hands_join_while_the_hosts_agent_is_starting_asks_it_nothing_and_says_how_to_move_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    clock = VirtualClock()
    hub, host = Home(tmp_path / "hub"), Home(tmp_path / "host")
    assert joining.enroll_host(clock, hub, "studio", None, HUB, "hub.local") == 0
    code = capsys.readouterr().out.split("\n\n")[1]
    heartbeat.write(host.status, host_beat("starting", Connecting()))
    table = processes(Running(4242, caught=frozenset({RESTART_SIGNAL})))
    # [LAW:no-ambient-temporal-coupling] an agent in its first moments may not yet catch the signal, which would end it.
    unasked = restart.said(restart.NotRunning(heartbeat.look(table, host.status, LATER)), LATER)
    entries: list[Entry] = []
    with unit("hands.command", entries.append, begun(clock)):
        joined = joining.join_hub(host, lambda: f"{code}\n".encode(), table, lambda: LATER, never_waits)
    guidance = "Until it starts again it may report to the hub joined before: `hands restart` here once it runs, or `hands host` if it does not."
    assert joined == exits.Failed(1, f"{unasked} {guidance}")
    assert table.signalled == []
    assert capsys.readouterr().err == f"hands: {unasked} {guidance}\n"


def test_an_enrollment_that_cannot_be_removed_is_refused_saying_where_it_is(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    hub = Home(tmp_path)
    stuck = hub.hosts / "studio.token"
    stuck.mkdir(parents=True)
    unenrolled = joining.unenroll_host(hub, "studio")
    assert isinstance(unenrolled, exits.Failed)
    assert unenrolled.why.startswith(f"cannot remove studio's enrollment at {stuck}, which stands as it was: ")
    assert capsys.readouterr().err == f"hands: {unenrolled.why}\n"
    assert stuck.is_dir()


def test_hands_join_and_enroll_on_a_home_that_cannot_be_written_say_so_and_exit_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    clock = VirtualClock()
    hub = Home(tmp_path / "hub")
    assert joining.enroll_host(clock, hub, "studio", None, HUB, "hub.local") == 0
    code = capsys.readouterr().out.split("\n\n")[1]
    # Each home a file, not a directory: nothing can be written under it.
    _ = (tmp_path / "file").write_text("")
    unwritable = Home(tmp_path / "file")
    for done in (
        joining.join_hub(unwritable, lambda: f"{code}\n".encode(), processes(), clock.wall, never_waits),
        joining.enroll_host(clock, unwritable, "studio", None, HUB, "hub.local"),
    ):
        assert isinstance(done, exits.Failed)
        assert done.code == 1
        assert str(tmp_path / "file") in done.why
    assert capsys.readouterr().err.count("hands: ") == 2


def test_hands_join_on_a_home_whose_heartbeat_cannot_be_read_takes_none_for_running_and_says_how_to_move_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    clock = VirtualClock()
    hub, host = Home(tmp_path / "hub"), Home(tmp_path / "host")
    assert joining.enroll_host(clock, hub, "studio", None, HUB, "hub.local") == 0
    code = capsys.readouterr().out.split("\n\n")[1]
    host.root.mkdir()
    _ = host.status.write_text("{")
    table = processes(Running(4242, caught=frozenset({RESTART_SIGNAL})))
    unasked = restart.said(restart.NotRunning(heartbeat.look(table, host.status, LATER)), LATER)
    entries: list[Entry] = []
    with unit("hands.command", entries.append, begun(clock)):
        joined = joining.join_hub(host, lambda: f"{code}\n".encode(), table, lambda: LATER, never_waits)
    guidance = "Until it starts again it may report to the hub joined before: `hands restart` here once it runs, or `hands host` if it does not."
    assert joined == exits.Failed(1, f"{unasked} {guidance}")
    assert table.signalled == []
    assert read_joined(host) is not None


def test_registry_keeps_observations_through_loss_and_reconciles_only_the_reconnecting_host() -> None:
    registry = HostRegistry()
    shared = HostSession(FIRST, Path("/code/project"), "project", AtWork())
    second = replace(shared, id=SECOND)
    snapshot = HostSnapshot((shared, second))
    registry.reported(HostReport(HUB, HostOrder(1, 0), AT, snapshot))
    registry.reported(HostReport(A, HostOrder(2, 0), AT, snapshot))
    original = registry.snapshot()
    local, other = original
    assert (local.host, other.host) == (HUB, A)
    for view, epoch in ((local, 1), (other, 2)):
        membership = f"{epoch}/0/{AT.isoformat()}"
        assert view.sessions == (Observation(shared, AT, membership), Observation(second, AT, membership))

    waiting = replace(shared, standing=HeldDialog("question", RequestId("q")))
    registry.reported(HostReport(A, HostOrder(2, 1), LATER, SessionUpdate(waiting)))
    registry.lost(A, 2, dropped("offline"))
    assert registry.snapshot() == (
        local,
        HostView(
            A,
            Disconnected(2, dropped("offline"), LATER),
            (Observation(waiting, LATER, other.sessions[0].membership), other.sessions[1]),
        ),
    )
    for sequence in (0, 1):
        registry.reported(HostReport(A, HostOrder(3, sequence), LATER, HostSnapshot((waiting,))))
    registry.reported(HostReport(A, HostOrder(2, 99), LATER, SessionEnded(FIRST)))
    registry.lost(A, 2, dropped("late close"))
    registry.reported(HostReport(A, HostOrder(3, 1), LATER, SessionEnded(FIRST)))
    assert registry.snapshot() == (
        local,
        HostView(A, Connected(HostOrder(3, 1), LATER), (Observation(waiting, LATER, f"3/0/{LATER.isoformat()}"),)),
    )
    assert [item.session for item in original[1].sessions] == [shared, second]

    registry.reported(HostReport(A, HostOrder(3, 2), LATER, SessionEnded(FIRST)))
    registry.lost(A, 3, dropped("offline again"))
    assert registry.snapshot()[1] == HostView(A, Disconnected(3, dropped("offline again"), LATER), ())


def test_losing_a_connection_before_its_snapshot_seals_the_epoch_without_advancing_last_heard() -> None:
    registry = HostRegistry()
    lost = dropped("no frames")
    registry.lost(B, 1, lost)
    registry.reported(HostReport(A, HostOrder(2, 0), AT, HostSnapshot(())))
    registry.lost(A, 3, lost)
    session = HostSession(FIRST, Path("/code/project"), None, AtWork())
    for epoch in (2, 3):
        registry.reported(HostReport(A, HostOrder(epoch, 1), LATER, SessionUpdate(session)))
        registry.lost(A, epoch, dropped("late close"))
    assert registry.snapshot() == (
        HostView(B, Disconnected(1, lost, None), ()),
        HostView(A, Disconnected(3, lost, AT), ()),
    )
    registry.reported(HostReport(A, HostOrder(4, 0), LATER, HostSnapshot((session,))))
    assert registry.snapshot()[1] == HostView(
        A, Connected(HostOrder(4, 0), LATER), (Observation(session, LATER, f"4/0/{LATER.isoformat()}"),)
    )


async def test_each_report_is_an_event_of_its_host_order_and_standings_never_where_a_session_works() -> None:
    entries: list[Entry] = []
    listener = Listener(HUB, lambda _: TOKEN, HostRegistry(), VirtualClock(), entries.append)
    channel = InProcess()
    at_work = HostSession(FIRST, Path("/code/private"), "named", AtWork())
    for message in (
        HostSnapshot((at_work, HostSession(SECOND, Path("/code/elsewhere"), None, AtRest()))),
        SessionUpdate(at_work),
        SessionEnded(FIRST),
    ):
        await channel.host.send(encoded(message))
    channel.drop("finished")
    await listener.serve(enrolled_as(CONNECTION), channel.hub)
    said = [dict(each.facts) for each in events(entries) if each.event == "host.report"]
    assert said == [
        {
            "host": A,
            "epoch": 1,
            "n": 0,
            "kind": "snapshot",
            "sessions": 2,
            "standing.at-work": 1,
            "standing.at-rest": 1,
        },
        {"host": A, "epoch": 1, "n": 1, "kind": "update", "session": FIRST, "standing": "at-work"},
        {"host": A, "epoch": 1, "n": 2, "kind": "ended", "session": FIRST},
    ]


def test_hands_host_that_will_not_start_says_why_where_it_was_run_and_in_its_event(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home, clock = Home(tmp_path), VirtualClock()
    assert main_on_fakes(["--home", str(home.root), "host"], clock) == 1
    _ = home.hub.write_text("{")
    assert main_on_fakes(["--home", str(home.root), "host"], clock) == 1
    err = capsys.readouterr().err.splitlines()
    assert err[0] == f"hands host: {UNJOINED}"
    assert err[1].startswith("hands host: ")
    assert str(home.hub) in err[1]
    entries: list[Said] = [json.loads(line) for line in audit.tail(home.audit, 100)[0]]
    said = [entry for entry in entries if entry.get("event") == "hands.host"]
    assert [(each["outcome"], each["facts"]["exit_code"]) for each in said] == [("failed", 1)] * 2
    assert said[0]["error"] == f"exited 1: it could not start: {UNJOINED}"
    assert said[1]["error"].startswith("exited 1: it could not start: ")
    assert str(home.hub) in said[1]["error"]


class Said(TypedDict):
    """An event of the audit log, by the fields a test reads of it."""

    event: str
    outcome: str
    error: str
    facts: dict[str, object]


# ---- what a host's agent says of itself


def test_a_host_agents_heartbeat_reads_back_as_it_was_written_and_one_with_no_writer_is_the_runs(
    tmp_path: Path,
) -> None:
    path = tmp_path / "status.json"
    for delivery in (Connecting(), Reached(AT, AT), HubStopped(AT), HubRestarting(AT), Unreached("refused", AT)):
        written = replace(host_beat("running", delivery), runs_from=Path("/venv"))
        heartbeat.write(path, written)
        assert heartbeat.read(path) == written
    # An agent that could read no hub this home joined names none.
    unjoined = replace(
        host_beat(heartbeat.Refusal("unreadable"), Connecting()), writer=heartbeat.HostAgent(None, Connecting())
    )
    heartbeat.write(path, unjoined)
    assert heartbeat.read(path) == unjoined
    run = heartbeat.Status(4242, AT, LATER, heartbeat.HEARTBEAT, "running", 0, None, heartbeat.Run(None, False, ()))
    heartbeat.write(path, run)
    fields: dict[str, object] = json.loads(path.read_text())
    del fields["writer"]
    _ = path.write_text(json.dumps(fields))
    assert heartbeat.read(path) == run
    _ = path.write_text(json.dumps({**fields, "writer": "a toaster"}))
    with pytest.raises(Rejected):
        _ = heartbeat.read(path)


def host_beat(
    lifecycle: heartbeat.Lifecycle | heartbeat.Refusal, delivery: Delivery, written: datetime = LATER
) -> heartbeat.Status:
    return heartbeat.Status(
        4242, AT, written, heartbeat.HEARTBEAT, lifecycle, 1, None, heartbeat.HostAgent(JOINED_AT, delivery)
    )


def test_hands_status_says_of_a_host_agent_whether_it_reaches_its_hub() -> None:
    now = LATER + timedelta(seconds=1)
    deliveries = (
        ("connecting", Connecting()),
        ("reached", Reached(AT, AT)),
        ("stopped", HubStopped(AT)),
        ("restarting", HubRestarting(AT)),
        ("unreached", Unreached("nothing answered at hub.local:47617", AT)),
    )
    said = {
        name: heartbeat.describe(heartbeat.Up(host_beat("running", delivery)), now) for name, delivery in deliveries
    }
    assert said == {
        "connecting": "hands host is up, reaching for its hub: pid 4242, up 31s, 1 live session",
        "reached": "hands host is up, reporting to its hub: pid 4242, up 31s, 1 live session",
        "stopped": "hands host is up, and its hub stopped 31s ago: pid 4242, up 31s, 1 live session",
        "restarting": "hands host is up, and its hub began starting again 31s ago: pid 4242, up 31s, 1 live session",
        "unreached": "hands host is up but has not reached its hub for 31s: nothing answered at hub.local:47617: pid 4242, up 31s, 1 live session",
    }
    assert (
        heartbeat.describe(heartbeat.Stopped(host_beat("stopped", Reached(AT, AT))), now)
        == "hands host is stopped: pid 4242 stopped 1s ago"
    )
    refused = host_beat(heartbeat.Refusal("joined no hub"), Connecting())
    assert (
        heartbeat.describe(
            heartbeat.Refused(heartbeat.Refusal("joined no hub"), refused.written_at, refused.writer), now
        )
        == "hands host refused to start 1s ago: joined no hub"
    )


def test_the_tmux_segment_warns_of_a_host_agent_whose_hub_is_unreached_alone() -> None:
    assert [
        indicator.segment(heartbeat.Up(host_beat("running", delivery)))
        for delivery in (Reached(AT, AT), HubStopped(AT), HubRestarting(AT), Unreached("refused", AT))
    ] == [
        "#[fg=green]✋#[default]",
        "#[fg=green]✋#[default]",
        "#[fg=green]✋#[default]",
        "#[fg=yellow]⚠︎ hands hub unreached#[default]",
    ]


def test_hands_host_on_a_home_that_joined_no_hub_or_one_it_cannot_read_does_not_start_and_says_why(
    tmp_path: Path,
) -> None:
    clock = VirtualClock(AT)
    home = Home(tmp_path)
    heart = heartbeat.Heart(home.status, 4242, AT, heartbeat.HEARTBEAT, lambda: None, clock)
    assert host_here(clock, processes(), home, heart, lambda _: None, FakeTerminals(), FakeFritters(), {}) == Unstarted(
        UNJOINED
    )
    assert not home.status.exists()
    # What a last agent said of its hub is kept through a start that cannot read which hub this home joined.
    heartbeat.write(home.status, host_beat("stopped", HubStopped(AT)))
    _ = home.hub.write_text("{")
    match host_here(clock, processes(), home, heart, lambda _: None, FakeTerminals(), FakeFritters(), {}):
        case Unstarted(why=why):
            assert str(home.hub) in why
        case other:
            raise AssertionError(f"started on a hub it cannot read: {other}")
    # [LAW:no-silent-failure] said where `hands status` and every hook will read it.
    said = heartbeat.read(home.status)
    assert said is not None
    assert said.writer == heartbeat.HostAgent(JOINED_AT, HubStopped(AT))
    assert str(home.hub) in heartbeat.describe(heartbeat.look(processes(), home.status, AT), AT)
    # One that cannot be read at all is refused as one that does not parse is.
    home.hub.unlink()
    home.hub.mkdir()
    assert isinstance(
        host_here(clock, processes(), home, heart, lambda _: None, FakeTerminals(), FakeFritters(), {}), Unstarted
    )
    assert f"{home.hub} cannot be read" in heartbeat.describe(heartbeat.look(processes(), home.status, AT), AT)


def test_an_agent_starts_where_the_last_left_its_hub_and_afresh_on_a_hub_joined_since() -> None:
    stopped = heartbeat.HostAgent(JOINED_AT, HubStopped(AT))
    assert resumed(stopped, JOINED_AT) == HubStopped(AT)
    assert resumed(heartbeat.HostAgent(JOINED_AT, HubRestarting(AT)), JOINED_AT) == HubRestarting(AT)
    # [LAW:one-source-of-truth] what was said of the last hub is not said of a hub joined since, which may never answer:
    # taken to be off, every hook on this host would be quiet, and `hands status` would speak of a hub it left.
    assert resumed(stopped, str(HubAddress("other.local", HUB_PORT))) == Connecting()
    assert resumed(heartbeat.HostAgent(None, HubStopped(AT)), JOINED_AT) == Connecting()
    assert resumed(heartbeat.HostAgent(JOINED_AT, Reached(AT, AT)), JOINED_AT) == Connecting()


def test_hands_restart_asks_a_host_agent_that_is_running_and_says_it_back_once_it_starts_again(tmp_path: Path) -> None:
    home = Home(tmp_path)
    before = host_beat("running", Reached(AT, AT))
    heartbeat.write(home.status, before)
    table = processes(Running(4242, caught=frozenset({RESTART_SIGNAL})))

    def started_again() -> None:
        # The agent exec'd in its own place, as `hands host --restarted`: the same pid, started later.
        heartbeat.write(home.status, replace(before, started_at=LATER))

    outcome = restart.restart(table, home, lambda: LATER, started_again)
    assert table.signalled == [(4242, RESTART_SIGNAL)]
    assert (
        restart.said(outcome, LATER) == "hands host restarted: pid 4242 is running again after 0s, with 1 live session."
    )


async def test_spoken_title_is_checked_on_the_host_before_its_next_report(tmp_path: Path) -> None:
    clock = VirtualClock()
    hub = Hub(tmp_path / "hub", clock)
    desk = peer(tmp_path / "desk", clock)
    member = replace(desk.joined(FIRST, 1), cwd=Path("/work/Shop"))
    desk.sessions.hear(SessionJoined(member, "startup"))
    snapshot = hub.heard.registry.snapshot
    read = selected_reader(hub.heard.registry, hub.listener, clock)
    selections = ConversationSelections(lambda: "desk", lambda _: asyncio.Future(), lambda heard: heard())
    show = session_overview_tool(snapshot, selections.current)
    follow = follow_session_tool(read, selections.current, snapshot)
    async with running(hub, report_own(hub.listener, desk.reporter)):
        await hub.heard.until(lambda: FIRST in hub.heard.standing(HUB))
        assert "Shop" in str((await show.body(include_quiet=True))["says"])
        # A /rename is visible in the transcript before any hook or scheduled title refresh.
        _ = member.transcript.write_text(
            json.dumps({"type": "custom-title", "customTitle": "cart", "sessionId": FIRST}, separators=(",", ":")) + "\n"
        )
        stale = await follow.body(which="listed", name="Shop")
        assert "text" not in stale
        assert "Shop, cart" in str(stale["says"])
        assert (await follow.body(which="listed", name="cart"))["project"] == "Shop"

        # Same ID, title, process, project and standing. The restart alone changes membership.
        previous = hub.heard.standing(HUB)[FIRST]
        desk.sessions.hear(SessionJoined(member, "resume"))
        await hub.heard.until(lambda: hub.heard.standing(HUB)[FIRST] != previous)
        assert (await follow.body(which="selected"))["kind"] == "absent"
        await desk.reader.read()
        await hub.heard.until(lambda: hub.heard.standing(HUB)[FIRST].name == "cart")
        assert "Shop, cart" in str((await show.body(include_quiet=True))["says"])
        assert (await follow.body(which="listed", name="Shop cart"))["project"] == "Shop"
        assert clock.now() == 0


def test_a_host_only_address_uses_the_installations_hub_port(tmp_path: Path) -> None:
    installed = Home(tmp_path, application=True)
    for address in ("mac.local", "[::1]", "::1"):
        assert hub_address(address, default_port=installed.hub_port).port == installed.hub_port
    assert hub_address("mac.local:8000", default_port=installed.hub_port).port == 8000
