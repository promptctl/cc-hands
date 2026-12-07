"""The backlog page: every open ticket under its epic with hands' summary for it, a drop that is a `lit rank`, and a
level that moves a ticket into its topic's epic for it."""

import asyncio
import getpass
import json
import os
import re
import shutil
import subprocess
import uuid
from collections.abc import AsyncGenerator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import pytest
from aiohttp import web
from aiohttp.base_protocol import BaseProtocol
from aiohttp.streams import StreamReader
from aiohttp.test_utils import TestClient, TestServer, make_mocked_request
from conftest import SYSTEM_PATH, events, executable, spawned_on
from fakelit import BUSY, UNTRACKED, FakeLit, Held, Outcome, described, inside, issue, read, with_history
from litcontract import LitContract, Refusal, refusing

from hands.clock import SYSTEM
from hands.sessions.audit import Entry
from hands.sessions.backlog import (
    LEVELS,
    LIT_TIMEOUT_SECONDS,
    Inherited,
    Level,
    Leveling,
    Lit,
    Move,
    NewEpic,
    Place,
    Standing,
    Untracked,
    comment,
    parse_level,
)
from hands.sessions.child import Children, SpawnedChildren
from hands.sessions.payload import Rejected
from hands.sessions.summaries import Summaries
from hands.sessions.wide import WideEvent, begun, unit
from hands.virtualclock import VirtualClock
from hands.voice import bearerroute
from hands.voice.backlogpage import backlog_routes, parse_asked, parse_leveling, parse_note, parse_project, shown
from hands.voice.summaries import Sighted, SummaryStore, sighted

TOKEN = "the-phones-token"
BEARING = {"Authorization": f"Bearer {TOKEN}"}
LIT = shutil.which("lit")
real_lit = pytest.mark.skipif(LIT is None, reason="the order is lit's, so it is lit that is driven")


# Two epics, the second ranked first; a closed child, and a follow-up filed under a closed ticket.
ISSUES = [
    issue("e2", "Second", status=None, kind="epic"),
    issue("e1", "First", status=None, kind="epic"),
    issue("e1.a", "A"),
    issue("e1.b", "B", status="in_progress"),
    issue("e1.c", "C", status="closed"),
    issue("e2.a", "D"),
    issue("e2.b", "Old", status="closed"),
    issue("e2.b.f", "Follow up"),
]
RELATIONS = [
    inside("e1", "e1.a"),
    inside("e1", "e1.b"),
    inside("e1", "e1.c"),
    inside("e2", "e2.a"),
    inside("e2", "e2.b"),
    inside("e2.b", "e2.b.f"),
]


async def test_the_page_is_every_open_ticket_under_its_epic_in_the_order_lit_lists_them_with_hands_summary_and_never_its_description() -> (
    None
):
    backlog = await described((ISSUES, RELATIONS))
    recorded: list[Entry] = []
    with unit("backlog.read", recorded.append, begun(SYSTEM), ("tickets", "summarised")):
        page = shown(Sighted(backlog, {"e1.a": "A, said.", "e2": "Second, said."}))
    assert page["tracked"] is True
    items = cast(list[dict[str, Any]], page["items"])
    # The follow-up inside a closed ticket is drawn where lit lists it: in that ticket's place, inside e2.
    assert [(node["id"], [child["id"] for child in node["children"]]) for node in items] == [
        ("e2", ["e2.a"]),
        ("e2.b.f", []),
        ("e1", ["e1.a", "e1.b"]),
    ]
    second, follow_up, first = items
    assert second["summary"] == "Second, said."
    assert first["children"][0]["summary"] == "A, said."
    # A ticket with no summary has none, rather than its description in its place.
    assert first["summary"] is None
    assert first["children"][1]["summary"] is None
    assert "The words of" not in json.dumps(page)
    assert first["children"][1]["status"] == "in_progress"
    assert first["status"] is None
    assert (first["kind"], first["children"][0]["kind"]) == ("epic", "task")
    # The frame a drop stays inside: the follow-up is drawn among the roots, and lit ranks it inside its closed parent.
    assert (second["frame"], first["children"][0]["frame"], follow_up["frame"]) == (None, "e1", "e2.b")
    # A ticket in an epic stands at no level of its topic yet; an epic, or a ticket in no epic, cannot be put at one.
    assert first["children"][0]["standing"] == {"epic": "e1", "level": None}
    assert (first["standing"], follow_up["standing"]) == (None, None)
    assert page["levels"] == ("high", "normal", "low")
    # The event counts what the page is given.
    [event] = events(recorded, "backlog.read")
    assert event.counts == {"tickets": 6, "summarised": 2}
    assert event.facts["tracked"] is True


def test_a_project_lit_does_not_track_is_drawn_as_none() -> None:
    recorded: list[Entry] = []
    with unit("backlog.read", recorded.append, begun(SYSTEM), ("tickets", "summarised")):
        assert shown(Untracked(Path("/nowhere"))) == {"tracked": False, "why": "lit has no workspace there"}
    [event] = events(recorded, "backlog.read")
    assert event.facts["tracked"] is False
    assert event.counts == {"tickets": 0, "summarised": 0}


async def test_a_move_is_only_between_tickets_lit_ranks_inside_the_same_parent() -> None:
    backlog = await read((ISSUES, RELATIONS))
    assert backlog.move("e1.b", Place("above", "e1.a")) == Move("e1.b", Place("above", "e1.a"))
    assert backlog.move("e1", Place("above", "e2")) == Move("e1", Place("above", "e2"))
    for ticket, place, why in [
        # A closed sibling is finished, and out of the backlog the page moves tickets in.
        ("e1.a", Place("below", "e1.c"), "no ticket e1.c"),
        ("e1.a", Place("above", "e2.a"), "not inside the same parent"),
        ("e2.b.f", Place("below", "e1"), "not inside the same parent"),
        ("e1.a", Place("above", "e1"), "not inside the same parent"),
        ("nope", Place("above", "e1.a"), "no ticket nope"),
        ("e1.a", Place("below", "nope"), "no ticket nope"),
        ("e1.a", Place("above", "e1.a"), "next to itself"),
    ]:
        with pytest.raises(Rejected, match=why):
            backlog.move(ticket, place)


async def test_an_archived_parent_frames_its_children_and_a_deleted_one_frames_nothing() -> None:
    issues = [
        issue("r", "Root", status=None, kind="epic"),
        issue("gone", "Deleted", status=None, kind="epic", deleted_at="2026-10-18T00:00:00Z"),
        issue("gone.a", "Left behind"),
        issue("shelf", "Archived", status=None, kind="epic", archived_at="2026-10-18T00:00:00Z"),
        issue("shelf.a", "Shelved"),
    ]
    backlog = await read((issues, [inside("gone", "gone.a"), inside("shelf", "shelf.a")]))
    # Both are roots of the tree the page draws, since lit lists neither parent.
    assert backlog.roots() == ("r", "gone.a", "shelf.a")
    assert backlog.children == {}
    assert (backlog.above("gone.a"), backlog.above("shelf.a")) == (None, backlog.outside["shelf"])
    assert backlog.move("gone.a", Place("below", "r")) == Move("gone.a", Place("below", "r"))
    with pytest.raises(Rejected, match="not inside the same parent"):
        backlog.move("shelf.a", Place("below", "r"))


async def test_a_move_has_landed_only_when_the_ticket_sits_directly_beside_its_target_in_their_frame() -> None:
    backlog = await read((ISSUES, RELATIONS))
    assert backlog.landed(Move("e1.a", Place("above", "e1.b")))
    assert backlog.landed(Move("e1.b", Place("below", "e1.a")))
    assert backlog.landed(Move("e2", Place("above", "e1")))
    assert not backlog.landed(Move("e1.b", Place("above", "e1.a")))
    # A closed ticket is in no frame of the backlog, so nothing lands beside it.
    assert not backlog.landed(Move("e1.b", Place("above", "e1.c")))
    assert not backlog.landed(Move("e1.a", Place("above", "e1.c")))
    # Beside it in rank, but not in its frame.
    assert not backlog.landed(Move("e1", Place("below", "e2.a")))


@pytest.mark.parametrize(
    ("body", "why"),
    [
        (b"not json", "JSON"),
        (b'{"project": "/", "ticket": "a"}', "one of above or below"),
        (b'{"project": "/", "ticket": "a", "above": "b", "below": "c"}', "never both"),
        (b'{"project": "/", "ticket": 3, "above": "b"}', "one of above or below"),
        (b'{"project": "p", "ticket": "a", "above": "b"}', "absolute path"),
        (b'{"project": "/no/such/directory", "ticket": "a", "above": "b"}', "no directory"),
    ],
)
def test_a_move_the_page_sends_is_refused_naming_what_is_wrong(body: bytes, why: str) -> None:
    with pytest.raises(Rejected, match=why):
        parse_asked(body)


def test_a_move_the_page_sends_is_its_project_resolved_its_ticket_and_its_place(tmp_path: Path) -> None:
    spelled = tmp_path / "project" / ".." / "project"
    (tmp_path / "project").mkdir()
    (tmp_path / "file").touch()
    body = json.dumps({"project": str(spelled), "ticket": "a", "below": "b"}).encode()
    # One directory has one name however it is spelled, so it is summarised once.
    assert parse_asked(body) == ((tmp_path / "project").resolve(), "a", Place("below", "b"))
    with pytest.raises(Rejected, match="no directory"):
        parse_project(str(tmp_path / "file"))
    with pytest.raises(Rejected, match="is no path"):
        parse_project("/a\0b")


# A topic's epic with a closed ticket, its epic for high, its epic for low, and a near miss of each kind.
LEVELED = [
    issue("w", "Train a new wake word", status=None, kind="epic", topic="wake-word"),
    issue("w.a", "Hey hands", topic="wake-word"),
    issue("w.b", "Many wake words", topic="wake-word"),
    issue("w.c", "Landed", status="closed", topic="wake-word"),
    issue("wh", "wake word - high", status=None, kind="epic", topic="wake-word"),
    issue("wh.a", "A wake word", topic="wake-word"),
    issue("wl", "wake word - low", status=None, kind="epic", topic="wake-word"),
    issue("wl.a", "Quiet rooms", topic="wake-word"),
    issue("wn", "Wake word - normal", status=None, kind="epic", topic="wake-word"),
    issue("xn", "wake word - normal", status=None, kind="epic", topic="wake"),
    issue("ww", "Wake words", status=None, kind="epic", topic="wake-words"),
    issue("ww.a", "Train your own", topic="wake-words"),
]
LEVELED_RELATIONS = [
    inside("w", "w.a"),
    inside("w", "w.b"),
    inside("w", "w.c"),
    inside("wh", "wh.a"),
    inside("wl", "wl.a"),
    inside("ww", "ww.a"),
]


async def test_a_ticket_stands_at_the_level_its_epics_exact_title_names_for_its_topic() -> None:
    backlog = await read((LEVELED, LEVELED_RELATIONS))
    assert backlog.standing("w.a") == Standing("w", None)
    assert backlog.standing("wh.a") == Standing("wh", "high")
    assert backlog.standing("w") is None


async def test_a_level_is_the_open_epic_of_that_topic_titled_exactly_so_or_one_made_beside_the_tickets_epic() -> None:
    backlog = await read((LEVELED, LEVELED_RELATIONS))
    assert backlog.leveling("w.a", "high") == Leveling("w.a", "high", "wh")
    assert backlog.leveling("w.b", "low") == Leveling("w.b", "low", "wl")
    # Differently cased and of another topic are none of them wake-word's epic for normal; one is made between high and low.
    assert backlog.leveling("w.b", "normal") == Leveling(
        "w.b", "normal", NewEpic("wake-word", "wake word - normal", None, Place("above", "wl"))
    )
    # A level's epic carries its topic, so a ticket in one goes to its topic's epic for another.
    assert backlog.leveling("wh.a", "normal").epic == NewEpic(
        "wake-word", "wake word - normal", None, Place("above", "wl")
    )
    assert backlog.leveling("ww.a", "high").epic == NewEpic(
        "wake-words", "wake words - high", None, Place("above", "ww")
    )
    refused: list[tuple[str, Level, str]] = [
        ("wh.a", "high", "already in wh"),
        ("w", "low", "is an epic"),
        ("nope", "low", "no ticket nope"),
        ("w.c", "high", "no ticket w.c"),
    ]
    for ticket, level, why in refused:
        with pytest.raises(Rejected, match=why):
            backlog.leveling(ticket, level)


async def test_a_level_epic_whose_every_ticket_is_closed_is_finished_and_a_press_makes_the_level_another_one_emptied_is_used_again() -> (
    None
):
    issues = [
        issue("w", "Train a new wake word", status=None, kind="epic", topic="wake-word"),
        issue("w.a", "Hey hands", topic="wake-word"),
        issue("wh", "wake word - high", status=None, kind="epic", topic="wake-word"),
        issue("wl", "wake word - low", status=None, kind="epic", topic="wake-word"),
        issue("wl.a", "Landed", status="closed", topic="wake-word"),
    ]
    backlog = await read((issues, [inside("w", "w.a"), inside("wl", "wl.a")]))
    # lit lists the finished epic as closed, so the backlog does not hold it; the emptied one, with no ticket, is open.
    assert "wl" not in backlog.tickets
    assert backlog.level_epics("wake-word", None) == {"high": "wh"}
    assert backlog.leveling("w.a", "low").epic == NewEpic("wake-word", "wake word - low", None, Place("below", "wh"))
    assert backlog.leveling("w.a", "high") == Leveling("w.a", "high", "wh")


async def test_a_level_epic_lit_archived_is_put_away_and_a_press_makes_the_level_another_epic() -> None:
    issues = [
        issue("w", "Train a new wake word", status=None, kind="epic", topic="wake-word"),
        issue("w.a", "Hey hands", topic="wake-word"),
        issue(
            "wh", "wake word - high", status=None, kind="epic", topic="wake-word", archived_at="2026-10-18T00:00:00Z"
        ),
        issue("wh.a", "A wake word", topic="wake-word"),
    ]
    backlog = await read((issues, [inside("w", "w.a"), inside("wh", "wh.a")]))
    assert backlog.level_epics("wake-word", None) == {}
    assert backlog.leveling("w.a", "high").epic == NewEpic("wake-word", "wake word - high", None, Place("above", "w"))
    # A ticket inside the archived epic stands inside no epic lit lists.
    assert backlog.standing("wh.a") is None


async def test_a_level_epic_made_is_placed_so_its_topics_levels_stay_high_over_normal_over_low() -> None:
    issues = [
        issue("w", "Train a new wake word", status=None, kind="epic", topic="wake-word"),
        issue("w.a", "Hey hands", topic="wake-word"),
        issue("wl", "wake word - low", status=None, kind="epic", topic="wake-word"),
        issue("wl.a", "Many wake words", topic="wake-word"),
    ]
    backlog = await read((issues, [inside("w", "w.a"), inside("wl", "wl.a")]))
    # Above the first lower level, wherever the ticket's own epic is.
    assert backlog.leveling("wl.a", "normal").epic == NewEpic(
        "wake-word", "wake word - normal", None, Place("above", "wl")
    )
    assert backlog.leveling("w.a", "high").epic == NewEpic("wake-word", "wake word - high", None, Place("above", "wl"))


async def test_drawn_leaves_out_an_epic_with_no_open_ticket_and_the_summary_keeps_it() -> None:
    issues = [
        issue("e", "Emptied", status=None, kind="epic"),
        issue("f", "Full", status=None, kind="epic"),
        issue("f.a", "A"),
    ]
    backlog = await described((issues, [inside("f", "f.a")]))
    with unit("backlog.read", lambda _entry: None, begun(SYSTEM), ("tickets", "summarised")):
        page = shown(Sighted(backlog, {}))
    assert [node["id"] for node in cast(list[dict[str, Any]], page["items"])] == ["f"]
    assert [part.id for part in backlog.thing().parts] == ["e", "f"]


async def test_a_level_made_inside_an_epic_is_made_in_the_same_one() -> None:
    issues = [
        issue("r", "Room", status=None, kind="epic"),
        issue("r.w", "Wake", status=None, kind="epic", topic="wake"),
        issue("r.w.a", "Hey", topic="wake"),
    ]
    backlog = await read((issues, [inside("r", "r.w"), inside("r.w", "r.w.a")]))
    assert backlog.leveling("r.w.a", "high").epic == NewEpic("wake", "wake - high", "r", Place("above", "r.w"))


async def test_a_level_is_had_only_where_its_epic_can_be_made_inside_the_roots_or_an_epic_the_backlog_holds() -> None:
    # The same wake word epic inside an epic lit archived, a ticket lit closed, and an open ticket: lit files a ticket
    # only inside an epic, and nothing is made inside work put away, so no ticket in any of them has a level.
    frames = [
        issue("shelf", "Shelf", status=None, kind="epic", archived_at="2026-10-18T00:00:00Z"),
        issue("old", "Old bug", status="closed"),
        issue("open", "Open bug"),
    ]
    wakes = [
        each
        for frame in ("shelf", "old", "open")
        for each in (
            issue(f"{frame}.w", "Wake", status=None, kind="epic", topic="wake"),
            issue(f"{frame}.w.a", "Hey", topic="wake"),
        )
    ]
    relations = [
        each
        for frame in ("shelf", "old", "open")
        for each in (inside(frame, f"{frame}.w"), inside(f"{frame}.w", f"{frame}.w.a"))
    ]
    backlog = await read(([*frames, *wakes], relations))
    assert [backlog.standing(f"{frame}.w.a") for frame in ("shelf", "old", "open")] == [None, None, None]
    with pytest.raises(
        Rejected, match="inside an epic lit ranks under neither the roots nor an epic the backlog holds"
    ):
        backlog.leveling("old.w.a", "high")


@pytest.mark.parametrize(
    ("body", "why"),
    [
        (b"[", "JSON"),
        (b'{"project": "/", "ticket": "a"}', "level: one of high, normal, low"),
        (b'{"project": "/", "ticket": "a", "level": "urgent"}', "level: one of high, normal, low"),
        (b'{"project": "/", "ticket": "a", "level": "High"}', "level: one of high, normal, low"),
        (b'{"project": "p", "ticket": "a", "level": "low"}', "absolute path"),
    ],
)
def test_a_level_the_page_sends_is_refused_naming_what_is_wrong(body: bytes, why: str) -> None:
    with pytest.raises(Rejected, match=why):
        parse_leveling(body)


def test_a_level_is_parsed_from_its_name_alone() -> None:
    assert [parse_level(level) for level in LEVELS] == list(LEVELS)
    assert (parse_level("High"), parse_level("urgent"), parse_level("")) == (None, None, None)


def test_a_level_the_page_sends_is_its_project_its_ticket_and_one_of_the_levels(tmp_path: Path) -> None:
    for level in LEVELS:
        assert parse_leveling(json.dumps({"project": str(tmp_path), "ticket": "a", "level": level}).encode()) == (
            tmp_path.resolve(),
            "a",
            level,
        )


# --- the routes, with lit faked where hands runs it


@dataclass
class Routes:
    """The page's own app, its routes resolved by its router and answered in this process, with lit faked."""

    app: web.Application
    recorded: list[Entry]
    lit: FakeLit
    project: Path

    async def post(self, path: str, **sent: str) -> tuple[int, str]:
        payload = StreamReader(BaseProtocol(asyncio.get_running_loop()), 2**16, loop=asyncio.get_running_loop())
        payload.feed_data(json.dumps({"project": str(self.project), **sent}).encode())
        payload.feed_eof()
        request = make_mocked_request("POST", path, headers=BEARING, app=self.app, payload=payload)
        match = await self.app.router.resolve(request)
        response = await match.handler(request)
        assert isinstance(response, web.Response)
        return response.status, response.text or ""

    async def get(self, path: str) -> tuple[int, str]:
        request = make_mocked_request("GET", f"{path}?project={self.project}", headers=BEARING, app=self.app)
        match = await self.app.router.resolve(request)
        response = await match.handler(request)
        assert isinstance(response, web.Response)
        return response.status, response.text or ""

    def fact(self, name: str, fact: str) -> object:
        [event] = events(self.recorded, name)
        return event.facts[fact]

    def event(self, name: str) -> WideEvent:
        [event] = events(self.recorded, name)
        return event


# A read of a backlog whose every parent it holds: lit's listing; and with its tickets' words, then theirs, by the ids it listed.
READ = ["ls"]
DESCRIBED = ["ls", "ls"]


def routed(tmp_path: Path, lit: FakeLit) -> Routes:
    project = tmp_path / "project"
    project.mkdir(parents=True)
    recorded: list[Entry] = []
    app = web.Application()
    app.add_routes(
        backlog_routes(
            Lit(lit.children(VirtualClock()), os.environ),
            SummaryStore(Summaries(tmp_path / "summaries.db")),
            TOKEN,
            recorded.append,
        )
    )
    return Routes(app, recorded, lit, project)


# A drop: B ranked above A in their epic.
DROP: Held = (
    [issue("e", "Voice", status=None, kind="epic"), issue("e.a", "A"), issue("e.b", "B")],
    [inside("e", "e.a"), inside("e", "e.b")],
)
# A leveling that makes its epic: the topic has no high epic yet, so it is made above the ticket's epic, and the ticket
# is alone in it.
MADE: Held = (
    [issue("w", "Train", status=None, kind="epic", topic="wake-word"), issue("w.a", "Hey hands", topic="wake-word")],
    [inside("w", "w.a")],
)
# A leveling into an epic that holds another ticket, which the leveled one is ranked below.
HELD: Held = (
    [
        issue("w", "Train", status=None, kind="epic", topic="wake-word"),
        issue("w.a", "Hey hands", topic="wake-word"),
        issue("wh", "wake word - high", status=None, kind="epic", topic="wake-word"),
        issue("wh.a", "Custom word", topic="wake-word"),
    ],
    [inside("w", "w.a"), inside("wh", "wh.a")],
)


def already_inside(lit: FakeLit) -> None:
    """Another writer moves the ticket into the high epic first, so lit's own `parent set` finds it there."""
    lit.relations = [each for each in lit.relations if each["src_id"] != "w.a"] + [inside("wh", "w.a")]


@dataclass(frozen=True)
class Case:
    """One of the page's lit writes: the event it is a fact on, its step, the lit subcommand it is, the backlog it is made
    in, the request, the answer where it lands, and how lit fails it having made it all the same, with the code it exits."""

    event: str
    step: str
    command: str
    backlog: Held
    path: str
    sent: Mapping[str, str]
    status: int
    landed: Outcome
    exits: int


WRITES = [
    pytest.param(
        Case(
            "backlog.ranked",
            "ranked",
            "rank",
            DROP,
            "/backlog/rank",
            {"ticket": "e.b", "above": "e.a"},
            200,
            Outcome(reason="command_failed"),
            1,
        ),
        id="rank",
    ),
    pytest.param(
        Case(
            "backlog.leveled",
            "created",
            "new",
            MADE,
            "/backlog/level",
            {"ticket": "w.a", "level": "high"},
            204,
            Outcome(reason="command_failed"),
            1,
        ),
        id="epic made",
    ),
    pytest.param(
        Case(
            "backlog.leveled",
            "ranked",
            "rank",
            MADE,
            "/backlog/level",
            {"ticket": "w.a", "level": "high"},
            204,
            Outcome(reason="workspace_busy"),
            1,
        ),
        id="epic ranked",
    ),
    # lit itself answers 6 to a parent set the backlog already holds.
    pytest.param(
        Case(
            "backlog.leveled",
            "moved",
            "parent",
            HELD,
            "/backlog/level",
            {"ticket": "w.a", "level": "high"},
            204,
            Outcome(meanwhile=already_inside),
            6,
        ),
        id="moved",
    ),
    pytest.param(
        Case(
            "backlog.leveled",
            "placed",
            "rank",
            HELD,
            "/backlog/level",
            {"ticket": "w.a", "level": "high"},
            204,
            Outcome(reason="command_failed"),
            1,
        ),
        id="ranked last",
    ),
    pytest.param(
        Case(
            "backlog.noted",
            "noted",
            "comment",
            MADE,
            "/backlog/note",
            {"ticket": "w.a", "text": "Split it"},
            204,
            Outcome(reason="command_failed"),
            1,
        ),
        id="note",
    ),
]


@pytest.mark.parametrize("write", WRITES)
async def test_a_write_lit_fails_having_made_it_is_one_that_landed(tmp_path: Path, write: Case) -> None:
    routes = routed(tmp_path, FakeLit.of(write.backlog, {write.command: write.landed}))
    answered, body = await routes.post(write.path, **write.sent)
    assert answered == write.status, body
    assert routes.fact(write.event, write.step) == "yes"
    assert f"exited {write.exits}" in str(routes.fact(write.event, f"{write.step}_said"))


@pytest.mark.parametrize("write", WRITES)
@pytest.mark.parametrize(
    "refused", [Outcome(writes=False, reason="workspace_busy"), Outcome(writes=False)], ids=["failed", "exited 0"]
)
async def test_a_write_the_backlog_after_does_not_have_is_not_done_whatever_lit_exited(
    tmp_path: Path, write: Case, refused: Outcome
) -> None:
    routes = routed(tmp_path, FakeLit.of(write.backlog, {write.command: refused}))
    answered, body = await routes.post(write.path, **write.sent)
    assert answered == 409
    assert "lit holds after does not have" in body
    assert ("workspace_busy" in body) == (refused.reason == "workspace_busy")
    event = routes.event(write.event)
    assert event.outcome == "failed"
    assert event.error == body
    assert event.facts[write.step] == "no"


@pytest.mark.parametrize("write", WRITES)
@pytest.mark.parametrize(
    ("reads", "unseen"),
    [(BUSY, "could not be read: lit "), (UNTRACKED, "lit no longer tracks")],
    ids=["unreadable", "untracked"],
)
async def test_a_write_whose_backlog_cannot_be_read_again_is_not_known(
    tmp_path: Path, write: Case, reads: Refusal, unseen: str
) -> None:
    routes = routed(tmp_path, FakeLit.of(write.backlog, {write.command: Outcome(reason="command_failed", reads=reads)}))
    answered, body = await routes.post(write.path, **write.sent)
    # lit may have written, so the answer says what is not known and never that nothing was done.
    assert answered == 502
    assert body.startswith("whether lit holds ")
    assert "is not known" in body
    assert "command_failed" in body
    assert unseen in body
    event = routes.event(write.event)
    assert event.outcome == "failed"
    assert event.error == body
    assert event.facts[write.step] == "unknown"


@pytest.mark.parametrize("write", WRITES)
async def test_a_write_whose_request_is_cancelled_while_lit_is_asked_is_not_known(tmp_path: Path, write: Case) -> None:
    asked = asyncio.Event()
    routes = routed(tmp_path, FakeLit.of(write.backlog, {write.command: Outcome(asked=asked, answer=asyncio.Event())}))
    request = asyncio.create_task(routes.post(write.path, **write.sent))
    await asked.wait()
    request.cancel()
    with pytest.raises(asyncio.CancelledError):
        await request
    # lit may have written before the request ended, and no read after it settled whether it did.
    assert routes.fact(write.event, write.step) == "unknown"


@pytest.mark.parametrize("write", WRITES)
async def test_a_write_lit_cannot_be_started_for_is_not_done_and_no_read_is_made_after_it(
    tmp_path: Path, write: Case
) -> None:
    lit = FakeLit.of(write.backlog, {write.command: Outcome(gone=True)})
    routes = routed(tmp_path, lit)
    answered, body = await routes.post(write.path, **write.sent)
    assert answered == 502
    assert "lit could not be started" in body
    assert "the backlog" not in body
    assert lit.calls[-1] == write.command, f"a read was made after a write no lit ran for: {lit.calls}"
    assert routes.fact(write.event, write.step) == "no"


async def test_a_drop_the_page_cannot_send_is_refused_before_lit_is_asked(tmp_path: Path) -> None:
    lit = FakeLit.of(DROP, {})
    routes = routed(tmp_path, lit)
    status, body = await routes.post("/backlog/rank", ticket="e.b")
    assert status == 400
    assert body.startswith("not moved: a move is ")
    assert lit.calls == []


async def test_a_drop_in_a_project_lit_does_not_track_is_refused_before_anything_is_written(tmp_path: Path) -> None:
    lit = FakeLit.of(DROP, {}, reads=UNTRACKED)
    routes = routed(tmp_path, lit)
    assert await routes.post("/backlog/rank", ticket="e.b", above="e.a") == (
        404,
        f"not moved: {routes.project} has no backlog: lit has no workspace there",
    )
    assert lit.calls == ["ls"]
    assert "ranked" not in routes.event("backlog.ranked").facts


def unranked_target(lit: FakeLit) -> None:
    """Another writer deletes the epic the made epic is to be ranked above."""
    next(each for each in lit.issues if each["id"] == "w")["deleted_at"] = "2026-11-21T10:00:00Z"


async def test_an_epic_made_that_cannot_be_ranked_where_asked_is_said_made_at_the_bottom_of_its_frame(
    tmp_path: Path,
) -> None:
    lit = FakeLit.of(MADE, {"new": Outcome(meanwhile=unranked_target)})
    routes = routed(tmp_path, lit)
    status, body = await routes.post("/backlog/level", ticket="w.a", level="high")
    event = routes.event("backlog.leveled")
    assert (status, body) == (
        409,
        f"lit made {event.facts['epic']}, wake word - high, at the bottom of its frame, and it cannot be ranked above w: the backlog has no ticket w",
    )
    # The read after looks up the epic lit no longer lists that its ticket still names, to see whether it frames it.
    assert event.facts["created"] == "yes"
    assert not {"ranked", "moved", "placed"} & event.facts.keys()
    assert lit.calls == [*READ, "new", *READ, "ls"]


async def test_the_page_reads_the_same_bytes_of_lit_however_much_history_the_workspace_gains(tmp_path: Path) -> None:
    drawn: list[tuple[int, str, list[bytes]]] = []
    for at, lit in enumerate((FakeLit.of(DROP), with_history(DROP))):
        routes = routed(tmp_path / str(at), lit)
        status, body = await routes.get("/backlog/tickets")
        drawn.append((status, body, lit.written_out))
    assert drawn[0] == drawn[1]
    assert drawn[0][0] == 200


async def test_a_drop_reads_the_backlog_once_after_its_rank_and_answers_with_it(tmp_path: Path) -> None:
    lit = FakeLit.of(DROP, {})
    routes = routed(tmp_path, lit)
    status, body = await routes.post("/backlog/rank", ticket="e.b", above="e.a")
    assert status == 200
    assert [child["id"] for child in json.loads(body)["items"][0]["children"]] == ["e.b", "e.a"]
    # Its descriptions only after the rank: the summaries it is answered with are found by them, and the check before is the order alone.
    assert lit.calls == [*READ, "rank", *DESCRIBED]
    assert routes.fact("backlog.ranked", "ranked") == "yes"
    assert str(routes.fact("backlog.ranked", "ranked_said")).startswith("lit exited 0: e.b ")


async def test_a_leveling_reads_the_backlog_once_after_each_write_and_says_a_rank_it_did_not_need(
    tmp_path: Path,
) -> None:
    lit = FakeLit.of(MADE, {})
    routes = routed(tmp_path, lit)
    assert await routes.post("/backlog/level", ticket="w.a", level="high") == (204, "")
    assert lit.calls == [*READ, "new", *READ, "rank", *READ, "parent", *READ]
    event = routes.event("backlog.leveled")
    assert (event.facts["created"], event.facts["ranked"], event.facts["moved"], event.facts["placed"]) == (
        "yes",
        "yes",
        "yes",
        "unneeded",
    )
    # The high epic made is ranked directly above the ticket's epic, and the ticket is alone in it.
    assert lit.order().index("made-2") == lit.order().index("w") - 1
    assert lit.parent("w.a") == "made-2"
    assert event.facts["epic"] == "made-2"


async def test_a_leveling_into_an_epic_lit_holds_makes_none_and_ranks_the_ticket_last_there(tmp_path: Path) -> None:
    lit = FakeLit.of(HELD, {})
    routes = routed(tmp_path, lit)
    assert await routes.post("/backlog/level", ticket="w.a", level="high") == (204, "")
    event = routes.event("backlog.leveled")
    assert (event.facts["created"], event.facts["ranked"], event.facts["moved"], event.facts["placed"]) == (
        "unneeded",
        "unneeded",
        "yes",
        "yes",
    )
    assert lit.parent("w.a") == "wh"
    assert lit.order().index("wh.a") < lit.order().index("w.a")


async def test_a_ticket_lit_moves_in_last_among_its_epics_open_tickets_needs_no_rank(tmp_path: Path) -> None:
    # The ticket ranks below the high epic's one ticket, and lit keeps that rank when it moves it.
    below: Held = (
        [
            issue("wh", "wake word - high", status=None, kind="epic", topic="wake-word"),
            issue("wh.a", "Custom word", topic="wake-word"),
            issue("w", "Train", status=None, kind="epic", topic="wake-word"),
            issue("w.a", "Hey hands", topic="wake-word"),
        ],
        [inside("wh", "wh.a"), inside("w", "w.a")],
    )
    lit = FakeLit.of(below, {})
    routes = routed(tmp_path, lit)
    assert await routes.post("/backlog/level", ticket="w.a", level="high") == (204, "")
    assert lit.calls == [*READ, "parent", *READ]
    assert routes.fact("backlog.leveled", "placed") == "unneeded"


def filed_last_in_high(lit: FakeLit) -> None:
    """Another writer files an open ticket at the bottom of the high epic."""
    lit.issues.append(issue("wh.z", "Filed meanwhile", topic="wake-word"))
    lit.relations.append(inside("wh", "wh.z"))


async def test_a_ticket_ranked_below_the_last_and_not_last_after_is_not_placed(tmp_path: Path) -> None:
    lit = FakeLit.of(HELD, {"rank": Outcome(meanwhile=filed_last_in_high)})
    routes = routed(tmp_path, lit)
    status, body = await routes.post("/backlog/level", ticket="w.a", level="high")
    # Directly below the ticket that was last, and not last there.
    assert lit.order()[lit.order().index("wh.a") + 1] == "w.a"
    assert status == 409
    assert body.startswith("the backlog lit holds after does not have w.a last in wh; lit exited 0: ")
    assert routes.fact("backlog.leveled", "placed") == "no"


async def test_a_note_on_a_ticket_lit_does_not_hold_is_refused_before_anything_is_written(tmp_path: Path) -> None:
    lit = FakeLit.of(MADE, {})
    routes = routed(tmp_path, lit)
    status, body = await routes.post("/backlog/note", ticket="page-nope", text="Split it")
    assert (status, body) == (404, f"not noted: lit holds no ticket page-nope in {routes.project}")
    assert lit.calls == ["export"]
    assert "noted" not in routes.event("backlog.noted").facts


async def test_a_note_is_kept_only_where_the_page_signed_the_comment_that_says_it(tmp_path: Path) -> None:
    # lit refuses the page's comment while a session leaves the same words on the ticket.
    lit = FakeLit.of(
        MADE,
        {
            "comment": Outcome(
                writes=False,
                meanwhile=lambda lit: lit.note("w.a", "Split it", "claude_a-session"),
                reason="workspace_busy",
            )
        },
    )
    routes = routed(tmp_path, lit)
    status, body = await routes.post("/backlog/note", ticket="w.a", text="Split it")
    assert status == 409
    assert body.startswith("the workspace lit holds after does not have the note on w.a; ")
    assert routes.fact("backlog.noted", "noted") == "no"


# --- the routes, against lit itself


@dataclass
class Page:
    client: TestClient[web.Request, web.Application]
    store: SummaryStore
    recorded: list[Entry]
    clock: VirtualClock

    def events(self, name: str) -> list[WideEvent]:
        return events(self.recorded, name)


@pytest.mark.parametrize(
    ("body", "why"),
    [
        (b"{", "a note is JSON"),
        (b'{"project": "/tmp", "ticket": "a"}', "a note is {project, ticket, and text"),
        (b'{"project": "/tmp", "ticket": "a", "text": "  \\n "}', "not blank"),
        (b'{"project": "/tmp", "ticket": "a", "text": "a\\u0000b"}', "holding a NUL"),
        (b'{"project": "/tmp", "ticket": "a\\u0000", "text": "ok"}', "holding a NUL"),
    ],
)
def test_a_note_the_page_sends_is_refused_naming_what_is_wrong(body: bytes, why: str) -> None:
    with pytest.raises(Rejected, match=re.escape(why)):
        parse_note(body)


def test_a_note_the_page_sends_is_its_project_resolved_its_ticket_and_its_words_trimmed(tmp_path: Path) -> None:
    assert parse_note(json.dumps({"project": str(tmp_path / "."), "ticket": "a", "text": " split it \n"}).encode()) == (
        tmp_path.resolve(),
        "a",
        "split it",
    )


@pytest.fixture
def session() -> str | None:
    """The Claude Code session hands was started inside: none, unless a test names one (`INSIDE_A_SESSION`)."""
    return None


# hands started from inside a Claude Code session: its environment carries the session's id, which lit would take for
# who acts before any `--by`.
INSIDE_A_SESSION = pytest.mark.parametrize("session", ["a-session"], ids=["inside a session"])


@pytest.fixture
def started_in(environment: dict[str, str], session: str | None) -> Mapping[str, str]:
    """The environment hands was started in, which the page's lit runs in: the test's own (conftest's `environment`),
    inside `session` where there is one."""
    return environment if session is None else {**environment, "CLAUDE_CODE_SESSION_ID": session}


@pytest.fixture
async def page(tmp_path: Path, started_in: Mapping[str, str]) -> AsyncGenerator[Page]:
    recorded: list[Entry] = []
    store = SummaryStore(Summaries(tmp_path / "summaries.db"))
    app = web.Application()
    # [LAW:no-ambient-temporal-coupling] a clock nobody moves unless a test does, so no lit the page runs is ended by the machine being slow.
    clock = VirtualClock()
    # The page's lit is the one in the test's own bin, lit itself until a test stubs it (`stub_lit`), and none once a
    # stub removes itself: no other lit is on the page's PATH.
    unstub_lit(tmp_path)
    app.add_routes(
        backlog_routes(
            Lit(SpawnedChildren(clock, recorded.append), {**started_in, "PATH": f"{tmp_path / 'bin'}:{SYSTEM_PATH}"}),
            store,
            TOKEN,
            recorded.append,
        )
    )
    client = TestClient(TestServer(app))
    await client.start_server()
    yield Page(client, store, recorded, clock)
    await client.close()


@dataclass
class Workspace:
    """A git repository with a lit workspace of its own, in a temporary directory."""

    root: Path

    def lit(self, *arguments: str) -> str:
        """The id lit printed first."""
        return subprocess.run(
            [str(LIT), *arguments], cwd=self.root, check=True, capture_output=True, text=True
        ).stdout.split()[0]

    def order(self, *ids: str) -> list[str]:
        """`ids` in the rank order `lit export` reports them in, read raw."""
        return [id for id, _, _ in self.held() if id in ids]

    def held(self) -> list[tuple[str, str, str | None]]:
        """Every ticket lit holds, as its id, rank, and parent, in rank order, read raw."""
        exported = json.loads(
            subprocess.run([str(LIT), "export"], cwd=self.root, check=True, capture_output=True).stdout
        )
        parents = {
            relation["src_id"]: relation["dst_id"]
            for relation in exported["relations"]
            if relation["type"] == "parent-child"
        }
        return [
            (entry["id"], entry["rank"], parents.get(entry["id"]))
            for entry in sorted(exported["issues"], key=lambda entry: entry["rank"])
        ]


@pytest.fixture
def workspace(tmp_path: Path) -> Workspace:
    root = tmp_path / "project"
    root.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run([str(LIT), "init"], cwd=root, check=True, capture_output=True)
    return Workspace(root)


def unstub_lit(tmp_path: Path) -> None:
    """Make the page's lit lit itself again."""
    (tmp_path / "bin").mkdir(exist_ok=True)
    executable(tmp_path / "bin" / "lit", f'#!/bin/sh\nexec {LIT} "$@"\n')


def stub_lit(tmp_path: Path, **before: str) -> None:
    """Make the page's lit one that runs each script in `before` ahead of the lit subcommand it is named for, then runs lit itself."""
    stub = tmp_path / "bin" / "lit"
    assert stub.read_text() == f'#!/bin/sh\nexec {LIT} "$@"\n', (
        "a second stub lit would replace the first without a word"
    )
    branches = "".join(f'if [ "$1" = {subcommand} ]; then\n{script}\nfi\n' for subcommand, script in before.items())
    executable(stub, f'#!/bin/sh\n{branches}exec {LIT} "$@"\n')


def epic(workspace: Workspace, title: str, *children: str, topic: str = "page") -> tuple[str, ...]:
    made = workspace.lit("new", "--type", "epic", "--title", title, "--topic", topic)
    return (made, *(workspace.lit("new", "--parent", made, "--title", child, "--topic", topic) for child in children))


async def moved(page: Page, workspace: Workspace, ticket: str, **place: str) -> tuple[int, str]:
    response = await page.client.post(
        "/backlog/rank", json={"project": str(workspace.root), "ticket": ticket, **place}, headers=BEARING
    )
    return response.status, await response.text()


async def leveled(page: Page, workspace: Workspace, ticket: str, level: str) -> tuple[int, str]:
    response = await page.client.post(
        "/backlog/level", json={"project": str(workspace.root), "ticket": ticket, "level": level}, headers=BEARING
    )
    return response.status, await response.text()


async def level(page: Page, workspace: Workspace, ticket: str, level: str) -> list[dict[str, Any]]:
    """The roots the page is given once `ticket` is put at `level`: the level is answered with nothing, since the page
    drew the press when it was made, and the backlog is read again."""
    assert await leveled(page, workspace, ticket, level) == (204, "")
    response = await page.client.get("/backlog/tickets", params={"project": str(workspace.root)}, headers=BEARING)
    return (await response.json())["items"]


def titled(items: list[dict[str, Any]]) -> list[tuple[str, list[str]]]:
    """Each root the page is given, by title, over its children's ids."""
    return [(node["title"], [child["id"] for child in node["children"]]) for node in items]


@pytest.mark.outside
async def test_the_page_is_served_to_anyone_and_its_backlog_to_the_phones_token_alone(page: Page) -> None:
    shown_page = await page.client.get("/backlog")
    assert shown_page.status == 200
    assert "drag its card up or down" in await shown_page.text()
    assert (await page.client.get("/backlog/tickets?project=/tmp")).status == 401
    assert (await page.client.post("/backlog/rank", json={})).status == 401
    assert (await page.client.post("/backlog/level", json={})).status == 401
    assert (await page.client.post("/backlog/note", json={})).status == 401
    keyless = (
        page.events("backlog.read")
        + page.events("backlog.ranked")
        + page.events("backlog.leveled")
        + page.events("backlog.noted")
    )
    assert [event.error for event in keyless] == [bearerroute.REFUSED] * 4


@pytest.mark.outside
@pytest.mark.parametrize(
    ("query", "why"),
    [
        ("", "absolute path"),
        ("?project=relative/path", "absolute path"),
        ("?project=/no/such/directory", "no directory"),
        ("?project=/a%00b", "is no path"),
    ],
)
async def test_a_read_that_names_no_directory_is_refused_rather_than_asking_lit(
    page: Page, query: str, why: str
) -> None:
    response = await page.client.get(f"/backlog/tickets{query}", headers=BEARING)
    assert response.status == 400
    assert why in await response.text()


@pytest.mark.outside
@real_lit
async def test_a_directory_lit_has_no_workspace_in_is_drawn_as_untracked(page: Page, tmp_path: Path) -> None:
    (await asyncio.to_thread(subprocess.run, ["git", "init", "-q"], cwd=tmp_path, check=True))
    response = await page.client.get("/backlog/tickets", params={"project": str(tmp_path)}, headers=BEARING)
    assert response.status == 200
    assert await response.json() == {"tracked": False, "why": "lit has no workspace there"}
    [event] = page.events("backlog.read")
    assert event.outcome == "ok"
    assert event.facts["tracked"] is False


@pytest.mark.outside
@real_lit
async def test_the_read_is_lits_backlog_with_hands_summaries_and_asks_for_the_rest(
    page: Page, workspace: Workspace
) -> None:
    voice, mic, parser = epic(workspace, "Voice", "Fix the mic", "Fix the parser")
    read = await sighted(Lit(spawned_on(page.clock), os.environ), page.store, workspace.root)
    assert isinstance(read, Sighted)
    # The leaves are said first; the epic waits on them.
    page.store.keep({due.digest: f"Said of {due.id}." for due in page.store.reckon(read.described.thing()).due})
    response = await page.client.get("/backlog/tickets", params={"project": str(workspace.root)}, headers=BEARING)
    assert response.status == 200
    [node] = (await response.json())["items"]
    assert node["id"] == voice
    assert node["summary"] is None
    assert [(child["id"], child["summary"]) for child in node["children"]] == [
        (mic, f"Said of {mic}."),
        (parser, f"Said of {parser}."),
    ]
    [event] = page.events("backlog.read")
    assert event.outcome == "ok"
    assert event.facts["project"] == workspace.root
    assert event.counts == {"tickets": 3, "summarised": 2}


@pytest.mark.outside
@real_lit
async def test_a_drop_ranks_the_ticket_in_lit_and_the_page_is_answered_with_lits_order(
    page: Page, workspace: Workspace
) -> None:
    _, mic, parser, docs = epic(workspace, "Voice", "Fix the mic", "Fix the parser", "Write the docs")
    assert workspace.order(mic, parser, docs) == [mic, parser, docs]
    status, body = await moved(page, workspace, docs, above=mic)
    assert status == 200
    assert workspace.order(mic, parser, docs) == [docs, mic, parser]
    [node] = json.loads(body)["items"]
    assert [child["id"] for child in node["children"]] == [docs, mic, parser]
    status, _ = await moved(page, workspace, mic, below=parser)
    assert status == 200
    assert workspace.order(mic, parser, docs) == [docs, parser, mic]
    first, second = page.events("backlog.ranked")
    assert first.outcome == "ok"
    assert (first.facts["ticket"], first.facts["place"], first.facts["ranked"]) == (
        docs,
        Place("above", mic),
        "yes",
    )
    # What it showed after: the epic and its three tickets, none said yet.
    assert first.counts == {"tickets": 4, "summarised": 0}
    assert second.outcome == "ok"
    assert second.facts["place"] == Place("below", parser)


@pytest.mark.outside
@real_lit
async def test_epics_are_dragged_among_themselves(page: Page, workspace: Workspace) -> None:
    voice, *_ = epic(workspace, "Voice", "Fix the mic")
    wire, *_ = epic(workspace, "Wire", "Tap it")
    status, _ = await moved(page, workspace, wire, above=voice)
    assert status == 200
    assert workspace.order(voice, wire) == [wire, voice]


@pytest.mark.outside
@real_lit
async def test_a_move_across_epics_is_refused_and_nothing_in_lit_moves(page: Page, workspace: Workspace) -> None:
    voice, mic = epic(workspace, "Voice", "Fix the mic")
    wire, tap = epic(workspace, "Wire", "Tap it")
    before = workspace.order(voice, mic, wire, tap)
    # lit itself would carry this out by moving the Wire epic above the Voice one.
    status, body = await moved(page, workspace, tap, above=mic)
    assert status == 400
    assert "not inside the same parent" in body
    status, body = await moved(page, workspace, "nope", above=mic)
    assert status == 400
    assert "no ticket nope" in body
    assert workspace.order(voice, mic, wire, tap) == before
    assert [event.outcome for event in page.events("backlog.ranked")] == ["failed", "failed"]


@pytest.mark.outside
@real_lit
async def test_a_deleted_epics_child_is_moved_among_the_roots(page: Page, workspace: Workspace) -> None:
    root, *_ = epic(workspace, "Root", "Keep it")
    gone, left = epic(workspace, "Gone", "Left behind")
    other, *_ = epic(workspace, "Other", "Another")
    workspace.lit("delete", gone, "--reason", "Dropped.")
    status, _ = await moved(page, workspace, left, below=root)
    assert status == 200
    assert workspace.order(root, left, other) == [root, left, other]


@pytest.mark.outside
@real_lit
async def test_an_archived_epics_child_is_not_moved_among_the_roots(page: Page, workspace: Workspace) -> None:
    root, *_ = epic(workspace, "Root", "Keep it")
    shelf, shelved = epic(workspace, "Shelf", "Shelved")
    workspace.lit("archive", shelf, "--reason", "Later.")
    before = workspace.order(root, shelf, shelved)
    status, body = await moved(page, workspace, shelved, above=root)
    assert status == 400
    assert "not inside the same parent" in body
    assert workspace.order(root, shelf, shelved) == before


@pytest.mark.outside
@real_lit
async def test_a_move_lit_makes_otherwise_because_the_backlog_changed_meanwhile_is_a_conflict(
    page: Page, workspace: Workspace, tmp_path: Path
) -> None:
    voice, mic, parser = epic(workspace, "Voice", "Fix the mic", "Fix the parser")
    wire, *_ = epic(workspace, "Wire", "Tap it")
    # An agent puts the parser in the Wire epic between the page's read and its rank: lit ranks the Wire epic instead.
    stub_lit(tmp_path, rank=f"{LIT} parent set --child {parser} --parent {wire} >/dev/null")
    status, body = await moved(page, workspace, parser, above=mic)
    # What lit ranked instead is said in lit's own words, to the page and on the event; nothing is undone.
    assert status == 409
    assert f"does not have {parser} above {mic}" in body
    assert f"ranked the epic {wire} instead" in body
    assert workspace.order(voice, wire) == [wire, voice]
    [event] = page.events("backlog.ranked")
    assert event.outcome == "failed"
    assert event.error == body
    assert event.facts["ranked"] == "no"
    assert f"ranked the epic {wire} instead" in str(event.facts["ranked_said"])


@pytest.mark.outside
@real_lit
async def test_a_rank_lit_fails_is_a_failure_carrying_lits_verdict(
    page: Page, workspace: Workspace, tmp_path: Path
) -> None:
    _, mic, parser = epic(workspace, "Voice", "Fix the mic", "Fix the parser")
    stub_lit(tmp_path, rank=refusing("workspace_busy", "the store is locked"))
    status, body = await moved(page, workspace, parser, above=mic)
    assert status == 409
    assert body.startswith(f"the backlog lit holds after does not have {parser} above {mic}; lit rank")
    assert "workspace_busy" in body
    assert workspace.order(mic, parser) == [mic, parser]
    [event] = page.events("backlog.ranked")
    assert event.outcome == "failed"
    assert event.error is not None
    assert "workspace_busy" in event.error
    assert event.facts["ranked"] == "no"


@pytest.mark.outside
async def test_a_lit_that_does_not_answer_in_its_bound_fails_the_read(page: Page, tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    stub_lit(tmp_path, ls="exec sleep 600")
    read = asyncio.create_task(page.client.get("/backlog/tickets", params={"project": str(project)}, headers=BEARING))
    # The bound is waited out on the page's clock, so it comes due as the test moves the clock to it and no sooner.
    waiting = asyncio.create_task(page.clock.sleeping(page.clock.at + LIT_TIMEOUT_SECONDS))
    await asyncio.wait({read, waiting}, return_when=asyncio.FIRST_COMPLETED)
    waiting.cancel()
    assert not read.done(), f"the read ended before lit's bound was waited on: {read}"
    page.clock.advance(LIT_TIMEOUT_SECONDS)
    response = await read
    assert response.status == 502
    assert "was killed with SIGKILL, because it ran past" in await response.text()
    [event] = page.events("backlog.read")
    assert event.outcome == "failed"
    assert event.error is not None
    assert "was killed with SIGKILL, because it ran past" in event.error


@pytest.mark.outside
@real_lit
async def test_a_rank_in_a_project_lit_then_no_longer_tracks_is_not_known_and_says_why(
    page: Page, workspace: Workspace, tmp_path: Path
) -> None:
    _, mic, parser = epic(workspace, "Voice", "Fix the mic", "Fix the parser")
    # lit ranks, and the workspace is gone before the read after.
    stub_lit(tmp_path, rank=f'{LIT} "$@" || exit\nrm -rf .git\nexit 0')
    status, body = await moved(page, workspace, parser, above=mic)
    assert status == 502
    assert body.startswith(f"whether lit holds {parser} above {mic} is not known; lit exited 0: ")
    assert body.endswith(f"; and lit no longer tracks {workspace.root}: lit has no workspace there")
    [event] = page.events("backlog.ranked")
    assert event.outcome == "failed"
    assert event.error == body
    assert event.facts["ranked"] == "unknown"


@pytest.mark.outside
@real_lit
async def test_a_rank_whose_backlog_could_not_be_read_again_is_not_known(
    page: Page, workspace: Workspace, tmp_path: Path
) -> None:
    _, mic, parser = epic(workspace, "Voice", "Fix the mic", "Fix the parser")
    ranked = tmp_path / "ranked"
    # lit ranks, and every read after it fails.
    stub_lit(
        tmp_path,
        ls=f"if [ -e {ranked} ]; then\n{refusing('workspace_busy', 'the store is locked')}\nfi",
        rank=f"touch {ranked}",
    )
    status, body = await moved(page, workspace, parser, above=mic)
    assert status == 502
    assert body.startswith(f"whether lit holds {parser} above {mic} is not known; lit exited 0: ")
    assert f"the backlog in {workspace.root} could not be read" in body
    assert "workspace_busy" in body
    assert workspace.order(mic, parser) == [parser, mic]
    [event] = page.events("backlog.ranked")
    assert event.outcome == "failed"
    assert event.error == body
    assert event.facts["ranked"] == "unknown"


@pytest.mark.outside
@real_lit
async def test_a_rank_lit_is_killed_on_after_writing_it_is_a_drop_that_landed(
    page: Page, workspace: Workspace, tmp_path: Path
) -> None:
    _, mic, parser = epic(workspace, "Voice", "Fix the mic", "Fix the parser")
    # lit writes the rank, then is killed before it can say so.
    stub_lit(tmp_path, rank=f'{LIT} "$@" >/dev/null\nkill -9 $$')
    status, _ = await moved(page, workspace, parser, above=mic)
    assert status == 200
    assert workspace.order(mic, parser) == [parser, mic]
    [event] = page.events("backlog.ranked")
    assert event.outcome == "ok"
    assert event.facts["ranked"] == "yes"
    assert "was ended by SIGKILL" in str(event.facts["ranked_said"])


@pytest.mark.outside
@real_lit
@pytest.mark.parametrize(
    ("listing", "why"),
    [
        (refusing("workspace_busy", "locked"), "workspace_busy"),
        ("echo not a listing", "a line of lit's listing is 6 fields"),
    ],
    ids=["busy", "not a listing"],
)
async def test_a_read_lit_cannot_give_is_a_failure_on_the_page_and_its_event(
    page: Page, workspace: Workspace, tmp_path: Path, listing: str, why: str
) -> None:
    stub_lit(tmp_path, ls=listing)
    response = await page.client.get("/backlog/tickets", params={"project": str(workspace.root)}, headers=BEARING)
    body = await response.text()
    assert response.status == 502
    assert body.startswith(f"the backlog in {workspace.root} could not be read")
    assert why in body
    [event] = page.events("backlog.read")
    assert event.outcome == "failed"
    assert event.error is not None
    assert why in event.error


@pytest.mark.outside
@pytest.mark.parametrize(
    ("body", "why"),
    [(b"{}", "one of above or below"), (b'{"project": "/", "ticket": "a", "above": "b", "below": "c"}', "never both")],
)
async def test_a_move_the_page_cannot_send_is_refused_and_its_event_says_why(page: Page, body: bytes, why: str) -> None:
    response = await page.client.post("/backlog/rank", data=body, headers=BEARING)
    text = await response.text()
    assert response.status == 400
    assert text.startswith("not moved: ")
    assert why in text
    [event] = page.events("backlog.ranked")
    assert event.outcome == "failed"
    assert event.error == text


@pytest.mark.outside
@real_lit
async def test_a_read_asks_for_a_pass_only_while_a_summary_is_missing(page: Page, workspace: Workspace) -> None:
    epic(workspace, "Voice", "Fix the mic")
    read = await sighted(Lit(spawned_on(page.clock), os.environ), page.store, workspace.root)
    assert isinstance(read, Sighted)
    assert await page.store.wanted()
    # Every ticket said, round by round, as the summarising task says them.
    while due := page.store.reckon(read.described.thing()).due:
        page.store.keep({each.digest: f"Said of {each.id}." for each in due})
    again = await sighted(Lit(spawned_on(page.clock), os.environ), page.store, workspace.root)
    assert isinstance(again, Sighted)
    assert len(again.said) == 3
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(page.store.wanted(), 0.2)


@pytest.mark.outside
@real_lit
async def test_a_level_moves_the_ticket_into_its_topics_epic_for_it_made_beside_its_epic_the_first_time(
    page: Page, workspace: Workspace
) -> None:
    train, hey, custom, many = epic(
        workspace,
        "Train a new wake word",
        "Implement wake word mode",
        "Hey hands",
        "Many wake words",
        topic="wake-word",
    )
    items = await level(page, workspace, hey, "high")
    [high] = [node for node in items if node["title"] == "wake word - high"]
    # Made directly above the epic the ticket was in, and the ticket moved into it with its id.
    assert titled(items) == [("wake word - high", [hey]), ("Train a new wake word", [custom, many])]
    assert high["children"][0]["standing"] == {"epic": high["id"], "level": "high"}
    items = await level(page, workspace, custom, "high")
    # The same epic, not a second.
    assert titled(items) == [("wake word - high", [hey, custom]), ("Train a new wake word", [many])]
    items = await level(page, workspace, hey, "low")
    # Made directly below the epic the ticket is in now: its topic's high one.
    assert titled(items) == [
        ("wake word - high", [custom]),
        ("wake word - low", [hey]),
        ("Train a new wake word", [many]),
    ]
    low = next(node["id"] for node in items if node["title"] == "wake word - low")
    assert workspace.order(high["id"], low, train) == [high["id"], low, train]
    first, second, third = page.events("backlog.leveled")
    assert first.outcome == "ok"
    assert (
        first.facts["ticket"],
        first.facts["level"],
        first.facts["epic"],
        first.facts["created"],
        first.facts["moved"],
    ) == (hey, "high", high["id"], "yes", "yes")
    assert second.outcome == "ok"
    assert (second.facts["ticket"], second.facts["epic"], second.facts["created"]) == (
        custom,
        high["id"],
        "unneeded",
    )
    # Alone in a new epic, or ranked below the ticket already there, it is last where it joins and needs no rank.
    assert (first.facts["placed"], second.facts["placed"]) == ("unneeded", "unneeded")
    assert third.outcome == "ok"
    assert (third.facts["level"], third.facts["epic"], third.facts["created"]) == (
        "low",
        low,
        "yes",
    )


@pytest.mark.outside
@real_lit
async def test_a_level_the_ticket_is_at_already_is_refused_and_nothing_in_lit_moves(
    page: Page, workspace: Workspace
) -> None:
    _, hey = epic(workspace, "Train a new wake word", "Hey hands", topic="wake-word")
    await level(page, workspace, hey, "normal")
    before = workspace.held()
    status, body = await leveled(page, workspace, hey, "normal")
    assert status == 400
    assert body.startswith("not leveled: ")
    assert "already in" in body
    # No ticket is made, ranked, or moved to another parent.
    assert workspace.held() == before
    assert [event.outcome for event in page.events("backlog.leveled")] == ["ok", "failed"]


@pytest.mark.outside
@real_lit
async def test_a_move_lit_refuses_after_making_the_epic_says_the_epic_was_made_and_the_ticket_was_not_moved(
    page: Page, workspace: Workspace, tmp_path: Path
) -> None:
    _, hey = epic(workspace, "Train a new wake word", "Hey hands", topic="wake-word")
    stub_lit(tmp_path, parent=refusing("workspace_busy", "the store is locked"))
    status, body = await leveled(page, workspace, hey, "high")
    [event] = page.events("backlog.leveled")
    assert status == 409
    assert body.startswith(f"the backlog lit holds after does not have {hey} in {event.facts['epic']}; lit parent")
    assert "workspace_busy" in body
    assert event.outcome == "failed"
    assert (event.facts["created"], event.facts["moved"]) == ("yes", "no")
    # The epic stands made and empty, and the next press puts the ticket in it rather than making another.
    unstub_lit(tmp_path)
    items = await level(page, workspace, hey, "high")
    # The epic it was in holds nothing open now, and is drawn no more.
    assert titled(items) == [("wake word - high", [hey])]
    assert page.events("backlog.leveled")[1].facts["created"] == "unneeded"


@pytest.mark.outside
@real_lit
async def test_a_move_lit_is_killed_on_after_writing_it_finishes_the_leveling(
    page: Page, workspace: Workspace, tmp_path: Path
) -> None:
    _, hey = epic(workspace, "Train a new wake word", "Hey hands", topic="wake-word")
    stub_lit(tmp_path, parent=f'{LIT} "$@" >/dev/null\nkill -9 $$')
    assert await leveled(page, workspace, hey, "low") == (204, "")
    [event] = page.events("backlog.leveled")
    assert event.outcome == "ok"
    assert (event.facts["created"], event.facts["moved"], event.facts["placed"]) == (
        "yes",
        "yes",
        "unneeded",
    )


@pytest.mark.outside
@real_lit
async def test_a_level_epic_made_keeps_its_topics_levels_in_order_whatever_epic_the_ticket_is_in(
    page: Page, workspace: Workspace
) -> None:
    _, first, second, third = epic(
        workspace, "Train a new wake word", "Hey hands", "Many wake words", "Train your own", topic="wake-word"
    )
    await level(page, workspace, first, "low")
    # From the low epic, normal goes above it, not below.
    items = await level(page, workspace, first, "normal")
    assert [title for title, _ in titled(items)] == ["Train a new wake word", "wake word - normal"]
    await level(page, workspace, second, "low")
    # From the topic's own epic, high goes above the normal one, not above the topic's epic.
    items = await level(page, workspace, third, "high")
    titles = [title for title, _ in titled(items)]
    assert titles == ["wake word - high", "wake word - normal", "wake word - low"]
    exported = json.loads(
        (
            await asyncio.to_thread(
                subprocess.run, [str(LIT), "export"], cwd=workspace.root, check=True, capture_output=True
            )
        ).stdout
    )
    epics = [
        entry["title"]
        for entry in sorted(exported["issues"], key=lambda entry: entry["rank"])
        if entry["issue_type"] == "epic"
    ]
    assert epics == ["Train a new wake word", "wake word - high", "wake word - normal", "wake word - low"]


@pytest.mark.outside
@real_lit
async def test_a_level_epic_made_from_a_topics_high_one_goes_between_it_and_the_topics_epic(
    page: Page, workspace: Workspace
) -> None:
    train, first, second = epic(workspace, "Train a new wake word", "Hey hands", "Many wake words", topic="wake-word")
    await level(page, workspace, first, "high")
    await level(page, workspace, second, "low")
    items = await level(page, workspace, first, "normal")
    assert [title for title, _ in titled(items)] == ["wake word - normal", "wake word - low"]
    ids = {node["title"]: node["id"] for node in items}
    exported = json.loads(
        (
            await asyncio.to_thread(
                subprocess.run, [str(LIT), "export"], cwd=workspace.root, check=True, capture_output=True
            )
        ).stdout
    )
    high = next(entry["id"] for entry in exported["issues"] if entry["title"] == "wake word - high")
    assert workspace.order(high, ids["wake word - normal"], ids["wake word - low"], train) == [
        high,
        ids["wake word - normal"],
        ids["wake word - low"],
        train,
    ]


@pytest.mark.outside
@real_lit
async def test_a_ticket_leveled_out_of_its_epic_takes_the_emptied_epic_off_the_page(
    page: Page, workspace: Workspace
) -> None:
    _, hey = epic(workspace, "Train a new wake word", "Hey hands", topic="wake-word")
    items = await level(page, workspace, hey, "normal")
    assert titled(items) == [("wake word - normal", [hey])]
    [event] = page.events("backlog.leveled")
    assert event.outcome == "ok"
    assert event.counts == {}


@pytest.mark.outside
@real_lit
@pytest.mark.parametrize(
    ("before_rank", "status", "ranked", "moved"),
    [
        (refusing("workspace_busy", "the store is locked"), 409, "no", None),
        (f'{LIT} "$@" >/dev/null\nkill -9 $$', 204, "yes", "yes"),
    ],
    ids=["refused", "killed after writing"],
)
async def test_a_rank_lit_fails_after_the_epic_is_made_is_settled_by_the_backlog_after_it(
    page: Page, workspace: Workspace, tmp_path: Path, before_rank: str, status: int, ranked: str, moved: str | None
) -> None:
    _, hey = epic(workspace, "Train a new wake word", "Hey hands", topic="wake-word")
    stub_lit(tmp_path, rank=before_rank)
    answered, body = await leveled(page, workspace, hey, "high")
    [event] = page.events("backlog.leveled")
    assert answered == status, body
    # The move is never asked of lit where the epic's rank does not hold.
    assert (event.facts["created"], event.facts["ranked"], event.facts.get("moved")) == ("yes", ranked, moved)
    assert status == 204 or body.startswith(f"the backlog lit holds after does not have {event.facts['epic']} above ")


@pytest.mark.outside
@real_lit
async def test_a_ticket_whose_epic_is_inside_an_archived_one_is_refused_before_lit_makes_anything(
    page: Page, workspace: Workspace
) -> None:
    room, *_ = epic(workspace, "Room", "Keep it", topic="room")
    wake = workspace.lit(
        "new", "--type", "epic", "--parent", room, "--title", "Train a new wake word", "--topic", "wake-word"
    )
    hey = workspace.lit("new", "--parent", wake, "--title", "Hey hands", "--topic", "wake-word")
    # Archived, the room still frames the wake word epic's rank, and the tree draws that epic as a root.
    workspace.lit("archive", room, "--reason", "Later.")
    status, body = await leveled(page, workspace, hey, "high")
    assert status == 400
    assert body.startswith("not leveled: ")
    assert "under neither the roots nor an epic the backlog holds" in body
    exported = json.loads(
        (
            await asyncio.to_thread(
                subprocess.run, [str(LIT), "export"], cwd=workspace.root, check=True, capture_output=True
            )
        ).stdout
    )
    assert not [entry for entry in exported["issues"] if entry["title"] == "wake word - high"]
    [event] = page.events("backlog.leveled")
    assert not {"created", "ranked", "moved", "placed"} & event.facts.keys()
    # The page is given no level for it, so it draws no buttons for it.
    response = await page.client.get("/backlog/tickets", params={"project": str(workspace.root)}, headers=BEARING)
    [shelved] = [node for node in (await response.json())["items"] if node["id"] == wake]
    assert [(child["id"], child["standing"]) for child in shelved["children"]] == [(hey, None)]


@pytest.mark.outside
@real_lit
async def test_a_level_epic_whose_every_ticket_is_closed_is_finished_and_the_next_press_makes_the_level_another(
    page: Page, workspace: Workspace
) -> None:
    _, hey, custom = epic(workspace, "Train a new wake word", "Hey hands", "Custom wake word", topic="wake-word")
    items = await level(page, workspace, hey, "high")
    finished = next(node["id"] for node in items if node["title"] == "wake word - high")
    workspace.lit("close", hey, "--resolution", "obsolete", "--reason", "Dropped.")
    items = await level(page, workspace, custom, "high")
    # lit lists the epic it closed no more, so the press makes the level an epic of its own.
    [made] = [node["id"] for node in items if node["title"] == "wake word - high"]
    assert made != finished
    assert titled(items) == [("wake word - high", [custom])]
    assert page.events("backlog.leveled")[1].facts["created"] == "yes"


@pytest.mark.outside
@real_lit
async def test_a_level_epic_lit_archived_is_put_away_and_the_next_press_makes_the_level_another(
    page: Page, workspace: Workspace
) -> None:
    _, hey, custom = epic(workspace, "Train a new wake word", "Hey hands", "Custom wake word", topic="wake-word")
    items = await level(page, workspace, hey, "high")
    shelved = next(node["id"] for node in items if node["title"] == "wake word - high")
    workspace.lit("archive", shelved, "--reason", "Put away.")
    items = await level(page, workspace, custom, "high")
    # A ticket inside an archived epic is a root of the tree, as the epic lit lists no longer holds it, drawn where lit
    # lists it: in the archived epic's place, made above the second.
    assert titled(items) == [("Hey hands", []), ("wake word - high", [custom])]
    [made] = [node["id"] for node in items if node["title"] == "wake word - high"]
    assert made != shelved
    exported = json.loads(
        (
            await asyncio.to_thread(
                subprocess.run, [str(LIT), "export"], cwd=workspace.root, check=True, capture_output=True
            )
        ).stdout
    )
    # The archived epic is kept as lit archived it, holding what it held, and nothing is moved into it.
    [kept] = [entry for entry in exported["issues"] if entry["id"] == shelved]
    assert kept["archived_at"] is not None
    assert {
        relation["src_id"]
        for relation in exported["relations"]
        if relation["type"] == "parent-child" and relation["dst_id"] == shelved
    } == {hey}
    assert page.events("backlog.leveled")[1].facts["created"] == "yes"


def exported_epics(workspace: Workspace) -> list[dict[str, Any]]:
    exported = json.loads(
        subprocess.run([str(LIT), "export"], cwd=workspace.root, check=True, capture_output=True).stdout
    )
    parents = {
        relation["src_id"]: relation["dst_id"]
        for relation in exported["relations"]
        if relation["type"] == "parent-child"
    }
    return [
        {**entry, "parent": parents.get(entry["id"])}
        for entry in sorted(exported["issues"], key=lambda entry: entry["rank"])
        if entry["issue_type"] == "epic"
    ]


@pytest.mark.outside
@real_lit
async def test_a_ticket_leveled_into_an_epic_holding_others_is_ranked_last_there(
    page: Page, workspace: Workspace
) -> None:
    _, old, second, third = epic(
        workspace,
        "Train a new wake word",
        "Implement wake word mode",
        "Hey hands",
        "Many wake words",
        topic="wake-word",
    )
    await level(page, workspace, second, "high")
    await level(page, workspace, third, "high")
    # The oldest ticket ranks above both, and lit keeps that rank when it moves it: it is ranked below them instead.
    items = await level(page, workspace, old, "high")
    assert titled(items) == [("wake word - high", [second, third, old])]
    assert page.events("backlog.leveled")[2].facts["placed"] == "yes"


@pytest.mark.outside
@real_lit
async def test_a_topic_in_two_frames_has_its_own_level_epics_in_each(page: Page, workspace: Workspace) -> None:
    rooms = [
        workspace.lit("new", "--type", "epic", "--title", title, "--topic", topic)
        for title, topic in [("Kitchen", "kitchen"), ("Garage", "garage")]
    ]
    wakes = [
        workspace.lit("new", "--type", "epic", "--parent", room, "--title", "Wake word", "--topic", "wake-word")
        for room in rooms
    ]
    tickets = [workspace.lit("new", "--parent", wake, "--title", "Hey hands", "--topic", "wake-word") for wake in wakes]
    for ticket in tickets:
        await level(page, workspace, ticket, "high")
    highs = [entry for entry in exported_epics(workspace) if entry["title"] == "wake word - high"]
    assert sorted(entry["parent"] for entry in highs) == sorted(rooms)
    [event, again] = page.events("backlog.leveled")
    assert (event.facts["created"], again.facts["created"]) == ("yes", "yes")


@pytest.mark.outside
@real_lit
async def test_an_epic_made_that_the_read_after_does_not_hold_where_it_was_asked_is_a_failure(
    page: Page, workspace: Workspace, tmp_path: Path
) -> None:
    other, *_ = epic(workspace, "Other", "Keep it", topic="other")
    _, hey = epic(workspace, "Train a new wake word", "Hey hands", topic="wake-word")
    # lit files the new epic inside another one than it was asked to.
    stub_lit(tmp_path, new=f'exec {LIT} "$@" --parent {other}')
    status, body = await leveled(page, workspace, hey, "high")
    assert status == 409
    assert body.startswith("the backlog lit holds after does not have the epic wake word - high; lit exited 0: ")
    [event] = page.events("backlog.leveled")
    assert event.facts["created"] == "no"
    assert not {"ranked", "moved"} & event.facts.keys()
    assert "epic" not in event.facts


@pytest.mark.outside
@real_lit
async def test_a_project_lit_stops_tracking_once_the_epic_is_made_is_said_as_such(
    page: Page, workspace: Workspace, tmp_path: Path
) -> None:
    _, hey = epic(workspace, "Train a new wake word", "Hey hands", topic="wake-word")
    made = tmp_path / "made"
    stub_lit(
        tmp_path,
        ls=f"if [ -e {made} ]; then\n{refusing('workspace_not_initialized', 'no workspace')}\nfi",
        new=f"touch {made}",
    )
    status, body = await leveled(page, workspace, hey, "high")
    assert status == 502
    assert body.startswith("whether lit holds the epic wake word - high is not known; lit exited 0: ")
    assert body.endswith(f"; and lit no longer tracks {workspace.root}: lit has no workspace there")
    [event] = page.events("backlog.leveled")
    assert event.facts["created"] == "unknown"


async def noted(page: Page, workspace: Workspace, ticket: str, text: str) -> tuple[int, str]:
    response = await page.client.post(
        "/backlog/note", json={"project": str(workspace.root), "ticket": ticket, "text": text}, headers=BEARING
    )
    return response.status, await response.text()


@pytest.mark.outside
@real_lit
@INSIDE_A_SESSION
async def test_a_note_is_a_lit_comment_on_the_ticket_signed_by_the_person_not_a_session(
    page: Page, workspace: Workspace
) -> None:
    _, hey = epic(workspace, "Train a new wake word", "Hey hands", topic="wake-word")
    assert await noted(page, workspace, hey, "  Say which word wakes it \n") == (204, "")
    shown = (
        await asyncio.to_thread(
            subprocess.run, [str(LIT), "show", hey], cwd=workspace.root, check=True, capture_output=True, text=True
        )
    ).stdout
    assert f"[{getpass.getuser()}] Say which word wakes it" in shown
    [event] = page.events("backlog.noted")
    assert event.outcome == "ok"
    assert (event.facts["ticket"], event.facts["chars"], event.facts["noted"]) == (
        hey,
        23,
        "yes",
    )


@pytest.mark.outside
@real_lit
async def test_a_note_on_a_ticket_lit_does_not_hold_is_refused_before_lit_is_asked_to_keep_it(
    page: Page, workspace: Workspace
) -> None:
    status, body = await noted(page, workspace, "page-nope", "Split it")
    assert (status, body) == (404, f"not noted: lit holds no ticket page-nope in {workspace.root}")
    [event] = page.events("backlog.noted")
    assert event.outcome == "failed"
    assert "noted" not in event.facts


@pytest.mark.outside
@real_lit
async def test_a_note_for_a_flag_is_refused_before_lit_is_asked(page: Page, workspace: Workspace) -> None:
    # lit would read it as its own flag, and `--help` exits 0 keeping nothing; no ticket lit holds is one.
    assert await noted(page, workspace, "--help", "Split it") == (
        404,
        f"not noted: lit holds no ticket --help in {workspace.root}",
    )
    [event] = page.events("backlog.noted")
    assert event.outcome == "failed"
    assert "noted" not in event.facts


def actors(workspace: Workspace) -> list[tuple[str, str]]:
    """Each change lit recorded, as what it did and who it says did it."""
    exported = json.loads(
        subprocess.run([str(LIT), "export"], cwd=workspace.root, check=True, capture_output=True).stdout
    )
    return [(event["action"], event["actor"]) for event in exported["events"]]


@pytest.mark.outside
@real_lit
@INSIDE_A_SESSION
async def test_a_level_press_is_signed_by_the_person_even_inside_a_session(page: Page, workspace: Workspace) -> None:
    _, hey = epic(workspace, "Train a new wake word", "Hey hands", topic="wake-word")
    before = len(actors(workspace))
    await level(page, workspace, hey, "high")
    # The epic it made and the move into it are the person's.
    made = actors(workspace)[before:]
    assert made
    assert {actor for _, actor in made} == {getpass.getuser()}


@pytest.mark.outside
@real_lit
async def test_a_comment_signed_by_no_one_is_the_sessions_hands_runs_in(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, hey = epic(workspace, "Train a new wake word", "Hey hands", topic="wake-word")
    session = str(uuid.uuid4())
    monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", session)
    # `hands file-tickets` comments as the session it is run from.
    await comment(Lit(spawned_on(VirtualClock()), os.environ), workspace.root, hey, "Seen again.", Inherited())
    exported = json.loads(
        (
            await asyncio.to_thread(
                subprocess.run, [str(LIT), "export"], cwd=workspace.root, check=True, capture_output=True
            )
        ).stdout
    )
    [said] = [each for each in exported["comments"] if each["body"] == "Seen again."]
    assert session in said["created_by"]
    assert getpass.getuser() not in said["created_by"]


@pytest.mark.outside
@real_lit
async def test_a_note_lit_is_killed_on_after_keeping_it_is_kept(
    page: Page, workspace: Workspace, tmp_path: Path
) -> None:
    _, hey = epic(workspace, "Train a new wake word", "Hey hands", topic="wake-word")
    # lit keeps the comment, then dies before it can say so.
    stub_lit(tmp_path, comment=f'{LIT} "$@" >/dev/null\nkill -9 $$')
    assert await noted(page, workspace, hey, "Split it") == (204, "")
    [event] = page.events("backlog.noted")
    assert event.outcome == "ok"
    assert event.facts["noted"] == "yes"


def lit_gone_after_reading(tmp_path: Path) -> None:
    """lit answers the page's read before its write and is gone from PATH for whatever the page asks it next. Each read's
    runs are made one after another, and the read before a drop or a level is the backlog's listing alone where, as in
    each of these, the backlog names no parent outside it; a note's read is the export."""
    stub_lit(tmp_path, ls='rm -f "$0"', export='rm -f "$0"')


@pytest.mark.outside
@real_lit
async def test_a_note_whose_lit_is_gone_for_the_write_says_nothing_was_noted(
    page: Page, workspace: Workspace, tmp_path: Path
) -> None:
    _, hey = epic(workspace, "Train a new wake word", "Hey hands", topic="wake-word")
    lit_gone_after_reading(tmp_path)
    status, body = await noted(page, workspace, hey, "Split it")
    assert status == 502
    assert body.startswith(f"not noted: lit could not be started in {workspace.root}: ")
    [event] = page.events("backlog.noted")
    assert event.outcome == "failed"
    assert event.facts["noted"] == "no"


@pytest.mark.outside
@real_lit
async def test_a_rank_whose_lit_is_gone_for_the_write_says_nothing_was_moved(
    page: Page, workspace: Workspace, tmp_path: Path
) -> None:
    _, mic, parser = epic(workspace, "Voice", "Fix the mic", "Fix the parser")
    lit_gone_after_reading(tmp_path)
    status, body = await moved(page, workspace, parser, above=mic)
    assert status == 502
    assert body.startswith(f"not moved: lit could not be started in {workspace.root}: ")
    assert workspace.order(mic, parser) == [mic, parser]
    [event] = page.events("backlog.ranked")
    assert event.outcome == "failed"
    assert event.facts["ranked"] == "no"


@pytest.mark.outside
@real_lit
async def test_a_level_whose_lit_is_gone_for_its_first_write_says_nothing_was_leveled(
    page: Page, workspace: Workspace, tmp_path: Path
) -> None:
    _, hey = epic(workspace, "Train a new wake word", "Hey hands", topic="wake-word")
    lit_gone_after_reading(tmp_path)
    status, body = await leveled(page, workspace, hey, "high")
    assert status == 502
    assert body.startswith(f"not leveled: lit could not be started in {workspace.root}: ")
    [event] = page.events("backlog.leveled")
    assert event.outcome == "failed"
    assert event.facts["created"] == "no"
    assert "moved" not in event.facts


@pytest.mark.outside
@real_lit
@INSIDE_A_SESSION
async def test_a_drop_from_the_page_ranks_outside_the_session_hands_was_started_in(
    page: Page, workspace: Workspace, tmp_path: Path
) -> None:
    _, mic, parser = epic(workspace, "Voice", "Fix the mic", "Fix the parser")
    seen = tmp_path / "seen"
    # lit rank takes no --by, and still runs in the person's environment, not the session's.
    stub_lit(tmp_path, rank=f'echo "session=$CLAUDE_CODE_SESSION_ID" > {seen}')
    status, _ = await moved(page, workspace, parser, above=mic)
    assert status == 200
    assert seen.read_text() == "session=\n"


@pytest.mark.outside
@real_lit
async def test_a_note_saved_while_a_ticket_is_leveled_waits_its_turn_and_is_kept(
    page: Page, workspace: Workspace
) -> None:
    _, hey, custom = epic(workspace, "Train a new wake word", "Hey hands", "Custom wake word", topic="wake-word")
    leveling, noting = await asyncio.gather(
        leveled(page, workspace, hey, "high"), noted(page, workspace, custom, "Say which word")
    )
    assert (leveling, noting) == ((204, ""), (204, ""))
    shown = (
        await asyncio.to_thread(
            subprocess.run, [str(LIT), "show", custom], cwd=workspace.root, check=True, capture_output=True, text=True
        )
    ).stdout
    assert "Say which word" in shown


# --- what hands relies on of lit, held to the fake and to lit (litcontract.py)


class TestTheFakeLit(LitContract):
    @pytest.fixture
    def project(self, tmp_path: Path) -> Path:
        return tmp_path

    @pytest.fixture
    def children(self) -> Children:
        return FakeLit.of(([], [])).children(VirtualClock())


@pytest.mark.outside
@real_lit
class TestLit(LitContract):
    @pytest.fixture
    def project(self, workspace: Workspace) -> Path:
        return workspace.root

    @pytest.fixture
    def children(self) -> Children:
        return spawned_on(VirtualClock())
