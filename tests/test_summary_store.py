"""The summary store: a summary for any content-addressed thing, kept until the thing changes, served by read_backlog and read_ticket."""

import asyncio
import json
import os
import re
import shlex
import shutil
import subprocess
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import fakelit
import pytest
from conftest import VirtualClock, events, spawned_on
from fakechildren import Answer as Ended
from fakechildren import Answers, Asked, FakeChildren, exited
from fakelit import UNTRACKED, FakeLit, described, inside, issue, read, with_history
from fixtures.litevents import refused
from fixtures.sessionregistry import new_sessions
from litcontract import refusing

from hands.clock import SYSTEM
from hands.core.events import Joined
from hands.core.session import Membership, SessionId
from hands.core.summaries import Due, Thing, answered, digest, page, reckon
from hands.sessions import wide
from hands.sessions.audit import Entry
from hands.sessions.backlog import (
    BACKLOG,
    Described,
    Epic,
    Lit,
    LitFailed,
    Reasoned,
    Ticket,
    Unexplained,
    Unlaunched,
    Untracked,
    Words,
    backlog_of,
    events_file,
    parse_export,
    parse_listing,
    parse_words,
    read_backlog,
    read_words,
    rotated,
)
from hands.sessions.child import SpawnedChildren
from hands.sessions.payload import Rejected
from hands.sessions.summaries import Summaries
from hands.sessions.wide import WideEvent
from hands.voice.summaries import Backlog, SummaryStore
from hands.voice.summarising import BACKLOG_PASS, summarise_backlog, told
from hands.voice.summary import SummaryFailed
from hands.voice.tools import backlog_tools

SID = SessionId("s1")


def ticket(
    id: str, title: str, description: str = "", status: str | None = "open", kind: str = "task"
) -> dict[str, object]:
    return issue(id, title, status, kind, topic="voice", description=description)


# An epic with two open children and one closed, a loose ticket, a closed loose ticket, and an epic whose every child is closed.
ISSUES = [
    ticket("e1", "The wire", "Put a proxy between the brain and the API.", status=None, kind="epic"),
    ticket("e1.a", "The proxy", "Forward every request."),
    ticket("e1.b", "The tail", "Append the sessions' state.", status="in_progress"),
    ticket("e1.c", "Settings", "Which settings replace bare.", status="closed"),
    ticket("t1", "Fix the flaky test", "It fails one run in ten."),
    ticket("t2", "Old bug", "Already fixed.", status="closed"),
    ticket("e2", "Done epic", "All of it landed.", status=None, kind="epic"),
    ticket("e2.a", "Landed", "Shipped.", status="closed"),
]
RELATIONS = [inside("e1", "e1.a"), inside("e1", "e1.b"), inside("e1", "e1.c"), inside("e2", "e2.a")]
COMMENTS: list[dict[str, object]] = [
    {
        "id": "c1",
        "issue_id": "t1",
        "body": "Seen again on CI.",
        "created_at": "2026-09-29T10:00:00Z",
        "created_by": "claude",
    }
]
# ISSUES with one ticket's words edited.
EDITED = [
    ticket("e1.a", "The proxy", "Forward every request, and stream the reply.") if issue["id"] == "e1.a" else issue
    for issue in ISSUES
]


def export(
    issues: list[dict[str, object]] = ISSUES,
    relations: list[dict[str, object]] = RELATIONS,
    comments: list[dict[str, object]] = COMMENTS,
    version: int = 5,
) -> bytes:
    return fakelit.export(issues, relations, comments, version=version)


# Where the fake lit's workspace is: it is answered in memory, so the directory is only its name.
PROJECT = Path("/project")


@pytest.fixture
def fake() -> FakeLit:
    """lit holding ISSUES under RELATIONS, with COMMENTS, in PROJECT."""
    return FakeLit.of((ISSUES, RELATIONS), comments=COMMENTS)


def grown() -> FakeLit:
    """lit holding the same backlog as `fake`, with years of finished work beside it."""
    return with_history((ISSUES, RELATIONS), COMMENTS)


# --- keys: what changes a summary, and what does not


def tree(a: str = "Forward every request.") -> Thing:
    return Thing(
        "root",
        "",
        (Thing("e1", "The wire", (Thing("e1.a", a, ()), Thing("e1.b", "The tail", ()))), Thing("t1", "Flaky", ())),
    )


def keys(thing: Thing, known: dict[str, str]) -> dict[str, str]:
    """Every thing's key once everything is said: the store filled round by round, as the task fills it."""
    by_digest: dict[str, str] = {}
    ids: dict[str, str] = {}
    while (reckoning := reckon(thing, "v1", lambda key: by_digest.get(key) or known.get(key))).due:
        for due in reckoning.due:
            by_digest[due.digest] = f"said {due.id} {due.digest[:8]}"
            ids[due.id] = due.digest
    return ids


def test_leaves_are_due_first_and_a_parent_only_once_every_part_is_said() -> None:
    first = reckon(tree(), "v1", lambda _key: None)
    assert sorted(due.id for due in first.due) == ["e1.a", "e1.b", "t1"]
    assert first.waiting == 2
    assert first.said == {}
    leaves = {due.digest: f"said {due.id}" for due in first.due}
    second = reckon(tree(), "v1", leaves.get)
    assert [due.id for due in second.due] == ["e1"]
    # The parent is shown each part's summary, and keyed by them.
    assert second.due[0].parts == (("e1.a", "said e1.a"), ("e1.b", "said e1.b"))
    assert second.waiting == 1


def test_editing_one_thing_changes_its_key_and_those_above_it_and_no_other() -> None:
    before = keys(tree(), {})
    after = keys(tree(a="Forward every request, and stream the reply."), {})
    assert {id for id in before if before[id] != after[id]} == {"e1.a", "e1", "root"}


def test_an_edit_whose_new_summary_is_the_old_one_changes_nothing_above_it() -> None:
    # Parents are keyed by their parts' summaries, not their parts' text: a summary that did not change is no news upward.
    old = reckon(Thing("e1.a", "Forward every request.", ()), "v1", lambda _key: None).due[0]
    new = reckon(Thing("e1.a", "Forward every request!", ()), "v1", lambda _key: None).due[0]
    same = {old.digest: "Forwards requests.", new.digest: "Forwards requests."}
    assert old.digest != new.digest
    parent = [
        reckon(Thing("e1", "The wire", (Thing("e1.a", text, ()),)), "v1", same.get).due[0].digest
        for text in ("Forward every request.", "Forward every request!")
    ]
    assert parent[0] == parent[1]


def test_a_rerank_changes_no_key() -> None:
    reranked = Thing(
        "root",
        "",
        (
            Thing("t1", "Flaky", ()),
            Thing("e1", "The wire", (Thing("e1.b", "The tail", ()), Thing("e1.a", "Forward every request.", ()))),
        ),
    )
    assert keys(reranked, {}) == keys(tree(), {})


def test_a_new_summariser_version_is_a_new_key_for_everything() -> None:
    assert digest("v1", "text", []) != digest("v2", "text", [])


# --- the summariser's page and its reply


def dues(*ids: str) -> list[Due]:
    return [Due(id, digest("v1", id, []), f"text of {id}", ()) for id in ids]


def test_the_page_names_each_item_and_cuts_a_long_text_in_its_middle() -> None:
    [due] = dues("t1")
    shown = page([Due("e1", due.digest, "a" * 20 + "x" * 20 + "z" * 10, (("e1.a", "A summary."),))], text_limit=10)
    assert (
        shown
        == '<item id="e1">\naaaaa\n[40 characters left out]\nzzzzz\n<parts>\n- e1.a: A summary.\n</parts>\n</item>'
    )


def test_a_reply_gives_each_id_its_summary_and_says_what_it_missed_and_what_it_made_up() -> None:
    batch = dues("a", "b", "c")
    answer = answered("a: First.\n\nb: Second.\nz: Not asked.\nchatter", batch)
    assert answer.said == {batch[0].digest: "First.", batch[1].digest: "Second."}
    assert answer.missing == ("c",)
    assert answer.stray == ("z: Not asked.", "chatter")


def test_an_id_said_twice_is_said_by_neither() -> None:
    batch = dues("a")
    answer = answered("a: One.\na: Two.", batch)
    assert answer.said == {}
    assert answer.missing == ("a",)
    assert answer.stray == ("a: One.", "a: Two.")


# --- the backlog lit lists


async def test_the_backlog_is_every_unfinished_root_in_the_order_lit_lists_them_over_its_unfinished_children() -> None:
    backlog = await described((ISSUES, RELATIONS))
    assert backlog.roots() == ("e1", "t1")
    assert backlog.children["e1"] == ("e1.a", "e1.b")
    # lit lists no closed ticket, and no epic whose every ticket is closed; an epic has no status of its own.
    assert not {"e1.c", "t2", "e2", "e2.a"} & backlog.tickets.keys()
    assert backlog.tickets["e1"].status is None
    thing = backlog.thing()
    assert thing.id == BACKLOG
    assert [part.id for part in thing.parts] == ["e1", "t1"]
    assert [part.id for part in thing.parts[0].parts] == ["e1.a", "e1.b"]
    assert thing.parts[1].text == "Fix the flaky test\n\nIt fails one run in ten."


async def test_a_follow_up_filed_under_a_closed_ticket_stands_as_a_root() -> None:
    backlog = await described(
        ([*ISSUES, ticket("t2.f", "Follow up", "What the fix left.")], [*RELATIONS, inside("t2", "t2.f")])
    )
    assert backlog.roots() == ("e1", "t1", "t2.f")
    # lit ranks it among the others inside the closed ticket, which is held as lit lists it.
    assert backlog.above("t2.f") == backlog.outside["t2"]
    assert str(backlog.outside["t2"].state) == "closed"
    assert [part.id for part in backlog.thing().parts] == ["e1", "t1", "t2.f"]


async def test_a_child_whose_parent_lit_keeps_no_ticket_of_stands_as_a_root() -> None:
    backlog = await read((ISSUES, [*RELATIONS, inside("gone", "t1")]))
    assert "t1" in backlog.roots()
    assert backlog.above("t1") is None


async def test_a_ticket_lit_deleted_or_archived_is_not_in_the_backlog_and_what_was_said_on_it_is_still_in_the_workspace() -> (
    None
):
    # A deleted epic over a deleted child still in progress, and an archived loose ticket: lit lists none of them.
    gone = [
        {**ticket("e3", "Dropped", status=None, kind="epic"), "deleted_at": "2026-10-18T00:00:00Z"},
        {**ticket("e3.a", "Half done", status="in_progress"), "deleted_at": "2026-10-18T00:00:00Z"},
    ]
    shelved = {**ticket("t3", "Shelved"), "archived_at": "2026-10-18T00:00:00Z"}
    said = {**COMMENTS[0], "id": "c2", "issue_id": "e3.a", "body": "Nearly there."}
    backlog = await read(([*ISSUES, *gone, shelved], [*RELATIONS, inside("e3", "e3.a")]))
    assert not {"e3", "e3.a", "t3"} & backlog.tickets.keys()
    assert backlog.roots() == ("e1", "t1")
    workspace = parse_export(
        export(
            issues=[*ISSUES, *gone, shelved], relations=[*RELATIONS, inside("e3", "e3.a")], comments=[*COMMENTS, said]
        )
    )
    assert workspace.comments["e3.a"][0].body == "Nearly there."
    assert "t3" in workspace.kept
    assert "t3" not in workspace.unarchived


async def test_the_backlog_is_read_in_the_same_bytes_however_much_history_the_workspace_gains(fake: FakeLit) -> None:
    history = grown()
    assert await described(history) == await described(fake)
    assert history.written_out == fake.written_out


@pytest.mark.parametrize(
    ("raw", "why"),
    [
        (b"t1 | open | task | voice | -\n", "is 6 fields, id, state, type, topic, parent, title, not 5"),
        (
            b"t1 | done | task | voice | - | Fix it\n",
            "a status lit lists is one of open, in_progress, closed, not 'done'",
        ),
        (b"t1 | open+shelved | task | voice | - | Fix it\n", "is one of archived, deleted, not 'shelved'"),
        (b"t1 | Open | task | voice | - | Fix it\n", "not 'Open'"),
        (b"t1 | open | task | voice | - | \xff\n", "not UTF-8"),
        (b"t1 | open | task | voice | - | Fix it", "ends inside a line"),
    ],
)
def test_a_listing_hands_does_not_read_is_refused(raw: bytes, why: str) -> None:
    with pytest.raises(Rejected, match=re.escape(why)):
        parse_listing(raw)


@pytest.mark.parametrize(
    ("raw", "why"),
    [
        (b"---\nid: t1\ntitle: Fix it\n", "description"),
        (b"---\nid: t1\ndescription: Fix it.\n", "title"),
        (b"---\nid: [t1\n", "does not parse"),
        (b"---\n- t1\n", "a ticket lit wrote as yaml"),
    ],
)
def test_words_hands_does_not_read_are_refused(raw: bytes, why: str) -> None:
    with pytest.raises(Rejected, match=re.escape(why)):
        parse_words(raw)


def test_a_tickets_words_are_read_as_the_text_lit_wrote_whatever_they_look_like() -> None:
    written = b'---\nid: t1\ntitle: 1.5\ndescription: 2026-10-19\n---\nid: t2\ntitle: "yes"\ndescription: "no"\n---\nid: t3\ntitle: Both\ndescription: |-\n  Two\n  lines\n'
    assert parse_words(written) == {
        "t1": Words("1.5", "2026-10-19"),
        "t2": Words("yes", "no"),
        "t3": Words("Both", "Two\nlines"),
    }


def test_the_backlog_is_made_of_unfinished_tickets_each_in_the_status_lit_lists() -> None:
    listing = parse_listing(
        b"e1 | in_progress | epic | voice | - | The wire\ne1.a | open | task | voice | e1 | The proxy\n"
    )
    with pytest.raises(Rejected, match="lit listed t2 as closed:wontfix"):
        backlog_of(parse_listing(b"t2 | closed:wontfix | task | voice | - | Old bug\n"), {})
    # An epic is listed in the status its tickets add up to, which puts it in the backlog, and has none of its own.
    assert backlog_of(listing, {}).tickets == {
        "e1": Epic("e1", "The wire", "voice", None),
        "e1.a": Ticket("e1.a", "The proxy", "task", "e1", "open"),
    }


async def test_each_ticket_asked_for_by_its_id_is_described_whatever_became_of_it_or_the_read_is_refused(
    fake: FakeLit,
) -> None:
    # One closed since it was listed is described all the same: lit is asked for each in every state it keeps one in.
    assert await read_words(fake.lit(), PROJECT, ("t2", "e1.a")) == {
        "t2": Words("Old bug", "Already fixed."),
        "e1.a": Words("The proxy", "Forward every request."),
    }
    with pytest.raises(Rejected, match="lit wrote no words of nope when asked for each by its id"):
        await read_words(fake.lit(), PROJECT, ("e1.a", "nope"))


def test_what_was_said_on_a_ticket_is_in_the_order_said_however_lit_wrote_each_time() -> None:
    # lit drops a fraction's trailing zeros, so as text the later of these sorts first.
    said = [
        {**COMMENTS[0], "id": f"c{at}", "body": body, "created_at": when}
        for at, (body, when) in enumerate((("Second", "2026-09-29T10:00:00.12Z"), ("First", "2026-09-29T10:00:00.1Z")))
    ]
    workspace = parse_export(export(comments=said))
    assert [comment.body for comment in workspace.comments["t1"]] == ["First", "Second"]
    with pytest.raises(Rejected, match="created_at should be a time"):
        parse_export(export(comments=[{**COMMENTS[0], "created_at": "yesterday"}]))


def test_a_described_ticket_has_the_one_title_its_words_were_written_with_and_its_summary_is_made_of() -> None:
    # Retitled between the listing and the read of its words: the ticket is the one read of its words has it, drawn and
    # summarised alike, and in the place the listing has it.
    listed = backlog_of(parse_listing(b"t1 | open | task | voice | - | Fix the flaky test\n"), {})
    backlog = Described.of(listed, {"t1": Words("Fix the flaky mic test", "It fails one run in five.")})
    assert backlog.tickets["t1"] == Ticket("t1", "Fix the flaky mic test", "task", None, "open")
    assert backlog.thing().parts[0].text == "Fix the flaky mic test\n\nIt fails one run in five."


@pytest.mark.parametrize(
    ("raw", "why"),
    [
        (export(version=3), "version 3"),
        (export(version=6), "version 6"),
        (export(issues=[ticket("t1", "x", status="wontfix")]), "status"),
        (b"not json", "not JSON"),
    ],
)
def test_an_export_hands_does_not_read_is_refused(raw: bytes, why: str) -> None:
    with pytest.raises(Rejected, match=why):
        parse_export(raw)


def test_lit_0_20_and_0_21_exports_read_as_the_same_workspace() -> None:
    # 0.21 writes version 5, adding each ticket's plan and its law reviews; a machine still on 0.20 writes 4, without them.
    v5 = json.loads(export(issues=[{**ISSUES[0], "plan": "Touches: the parser."}, *ISSUES[1:]]))
    v5["plan_reviews"] = [
        {
            "id": "r1",
            "issue_id": ISSUES[0]["id"],
            "verdict": "pass",
            "laws": ["one-source-of-truth"],
            "plan_digest": "d",
            "created_at": "2026-10-19T10:00:00Z",
            "created_by": "claude",
        }
    ]
    v4 = {**{key: value for key, value in json.loads(export()).items() if key != "plan_reviews"}, "version": 4}
    assert parse_export(json.dumps(v4).encode()) == parse_export(json.dumps(v5).encode())


# --- the pass: lit read, the summariser asked, the store filled


class Summariser:
    """A summariser that writes `said <id> <n>` for each item it is asked, `n` counting its calls, and remembers every page."""

    def __init__(self, first: int = 1) -> None:
        self.pages: list[str] = []
        self.first = first

    async def __call__(self, page: str) -> str:
        self.pages.append(page)
        return "\n".join(f"{id}: said {id} {self.first + len(self.pages) - 1}" for id in self.asked(page))

    @staticmethod
    def asked(page: str) -> list[str]:
        return re.findall(r'<item id="([^"]+)">', page)


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A project directory, with a `lit` first on PATH that exits 2 until a test makes it run what it says (fake_lit)."""
    bin = tmp_path / "bin"
    bin.mkdir()
    lit = bin / "lit"
    lit.write_text("#!/bin/sh\nexit 2\n")
    lit.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin}:{Path('/bin')}:{Path('/usr/bin')}")
    root = tmp_path / "project"
    root.mkdir()
    return root


def holding(fake: FakeLit, issues: list[dict[str, object]]) -> None:
    """`fake` lit holding `issues` from now on, in their order, under the relations it holds."""
    fake.issues = [dict(each) for each in issues]


async def test_a_pass_says_the_whole_backlog_leaves_first_and_audits_itself(fake: FakeLit, tmp_path: Path) -> None:
    store = SummaryStore(Summaries(tmp_path / "summaries.db"))
    summarise = Summariser()
    records: list[Entry] = []
    await summarise_backlog(SYSTEM, fake.lit(), PROJECT, store, summarise, records.append, batch=2)
    # Three leaves in two batches, then the epic, then the backlog over the epic and the loose ticket.
    assert [summarise.asked(page) for page in summarise.pages] == [["e1.a", "e1.b"], ["t1"], ["e1"], [BACKLOG]]
    assert set(store.reckon((await described(fake)).thing()).said) == {"e1.a", "e1.b", "t1", "e1", BACKLOG}
    [record] = events(records, BACKLOG_PASS)
    assert isinstance(record, WideEvent)
    assert (
        record.event,
        record.outcome,
        record.facts["project"],
        record.facts["tracked"],
    ) == ("summary.backlog", "ok", PROJECT, True)
    assert record.counts == {
        "things": 5,
        "known": 0,
        "said": 5,
        "missing": 0,
        "rounds": 3,
        "calls": 4,
        "failed_calls": 0,
        "stray": 0,
        "items": 4,
        "items_said": 4,
        "items_known": 0,
        "items_missing": 0,
    }
    assert (record.facts["left_out"], record.facts["errors"]) == ((), ())


async def test_editing_one_ticket_resays_only_it_and_what_sits_above_it(fake: FakeLit, tmp_path: Path) -> None:
    store = SummaryStore(Summaries(tmp_path / "summaries.db"))
    await summarise_backlog(SYSTEM, fake.lit(), PROJECT, store, Summariser(), lambda _entry: None)
    holding(fake, EDITED)
    # Numbered on from the first pass, so the edited ticket's summary is new, as a real summariser's would be.
    summarise = Summariser(first=100)
    records: list[Entry] = []
    await summarise_backlog(SYSTEM, fake.lit(), PROJECT, store, summarise, records.append)
    assert [summarise.asked(page) for page in summarise.pages] == [["e1.a"], ["e1"], [BACKLOG]]
    [record] = events(records, BACKLOG_PASS)
    assert isinstance(record, WideEvent)
    assert (record.counts["known"], record.counts["said"]) == (2, 3)


async def test_a_rerank_or_a_status_change_asks_the_summariser_nothing(fake: FakeLit, tmp_path: Path) -> None:
    store = SummaryStore(Summaries(tmp_path / "summaries.db"))
    await summarise_backlog(SYSTEM, fake.lit(), PROJECT, store, Summariser(), lambda _entry: None)
    # The loose ticket ranked first, and the ticket in progress back to open.
    holding(
        fake,
        [
            *(issue for issue in ISSUES if issue["id"] == "t1"),
            *(
                {**issue, "status": "open"} if issue["id"] == "e1.b" else issue
                for issue in ISSUES
                if issue["id"] != "t1"
            ),
        ],
    )
    summarise = Summariser()
    await summarise_backlog(SYSTEM, fake.lit(), PROJECT, store, summarise, lambda _entry: None)
    assert summarise.pages == []


async def test_what_the_summariser_leaves_out_stays_missing_and_the_pass_says_so(fake: FakeLit, tmp_path: Path) -> None:
    store = SummaryStore(Summaries(tmp_path / "summaries.db"))

    async def forgets_t1(page: str) -> str:
        return "\n".join([*(f"{id}: said {id}" for id in Summariser.asked(page) if id != "t1"), "t9: Not asked."])

    records: list[Entry] = []
    await summarise_backlog(SYSTEM, fake.lit(), PROJECT, store, forgets_t1, records.append)
    # The epic is said; the backlog, keyed by t1's summary too, cannot be.
    assert set(store.reckon((await described(fake)).thing()).said) == {"e1.a", "e1.b", "e1"}
    [record] = events(records, BACKLOG_PASS)
    assert isinstance(record, WideEvent)
    assert (record.outcome, record.counts["said"], record.counts["missing"]) == (
        "ok",
        3,
        2,
    )
    # Asked in every round, left out of every reply: the event tells a model that skips an item from calls that failed.
    assert (record.counts["rounds"], record.facts["left_out"], record.counts["failed_calls"]) == (
        3,
        ("t1", "t1", "t1"),
        0,
    )
    # A line in each reply that names nothing asked.
    assert record.counts["stray"] == 3


async def test_each_pass_counts_its_work_items_on_its_event_and_is_told_from_it_alone(
    fake: FakeLit, tmp_path: Path
) -> None:
    store = SummaryStore(Summaries(tmp_path / "summaries.db"))
    records: list[Entry] = []
    # The two tickets, the loose ticket, and the epic: four work items; the backlog's own summary is none of them.
    await summarise_backlog(SYSTEM, fake.lit(), PROJECT, store, Summariser(), records.append)
    await summarise_backlog(SYSTEM, fake.lit(), PROJECT, store, Summariser(), records.append)
    holding(fake, EDITED)
    await summarise_backlog(SYSTEM, fake.lit(), PROJECT, store, Summariser(first=100), records.append)

    async def forgets_t1(page: str) -> str:
        return "\n".join(f"{id}: said {id}" for id in Summariser.asked(page) if id != "t1")

    await summarise_backlog(
        SYSTEM, fake.lit(), PROJECT, SummaryStore(Summaries(tmp_path / "other.db")), forgets_t1, records.append
    )

    # A summariser whose summary for an edited ticket comes back word for word: its epic is not asked again.
    async def steady(page: str) -> str:
        return "\n".join(f"{id}: said {id}" for id in Summariser.asked(page))

    holding(fake, ISSUES)
    steadied = SummaryStore(Summaries(tmp_path / "steady.db"))
    await summarise_backlog(SYSTEM, fake.lit(), PROJECT, steadied, steady, records.append)
    holding(fake, EDITED)
    await summarise_backlog(SYSTEM, fake.lit(), PROJECT, steadied, steady, records.append)

    # A closed ticket leaves only the backlog's own summary due; a call for it that fails summarises nothing.
    async def fails(page: str) -> str:
        raise SummaryFailed("boom")

    holding(
        fake,
        [
            {**issue, "status": "closed", "closed_at": "2026-10-19T10:00:00Z"} if issue["id"] == "t1" else issue
            for issue in EDITED
        ],
    )
    await summarise_backlog(SYSTEM, fake.lit(), PROJECT, steadied, fails, records.append)
    passes = events(records, BACKLOG_PASS)
    assert [
        (
            record.outcome,
            record.facts["overview"],
            *(record.counts[name] for name in ("items", "items_said", "items_known", "items_missing")),
        )
        for record in passes
    ] == [
        ("ok", "said", 4, 4, 0, 0),
        ("ok", "known", 4, 0, 4, 0),
        ("ok", "said", 4, 2, 2, 0),
        ("ok", "missing", 4, 3, 0, 1),
        ("ok", "said", 4, 4, 0, 0),
        ("ok", "known", 4, 1, 3, 0),
        ("failed", "missing", 3, 0, 3, 0),
    ]
    assert [told(record) for record in passes] == [
        f"summarised 4 work items and the backlog's overview for {PROJECT}",
        f"the backlog of {PROJECT} is already fully summarised: 4 work items",
        f"summarised 2 work items and the backlog's overview for {PROJECT}, 2 already were",
        f"summarised 3 work items for {PROJECT}; 1 work item and the backlog's overview still missing a summary",
        f"summarised 4 work items and the backlog's overview for {PROJECT}",
        f"summarised 1 work item for {PROJECT}, 3 already were",
        f"summarised 0 work items for {PROJECT}, 3 already were; the backlog's overview still missing a summary",
    ]


async def test_a_project_lit_cannot_read_fails_its_pass_saying_why(fake: FakeLit, tmp_path: Path) -> None:
    fake.reads = exited(1, err=b"lit stopped\n")
    records: list[Entry] = []
    await summarise_backlog(
        SYSTEM, fake.lit(), PROJECT, SummaryStore(Summaries(tmp_path / "summaries.db")), Summariser(), records.append
    )
    [record] = events(records, BACKLOG_PASS)
    assert isinstance(record, WideEvent)
    assert record.outcome == "failed"
    assert "exited 1" in (record.error or "")
    assert record.counts == dict.fromkeys(
        (
            "things",
            "known",
            "said",
            "missing",
            "rounds",
            "calls",
            "failed_calls",
            "stray",
            "items",
            "items_said",
            "items_known",
            "items_missing",
        ),
        0,
    )


@pytest.mark.outside
async def test_a_project_whose_directory_was_removed_ends_its_pass_with_nothing_to_do_saying_why(
    tmp_path: Path,
) -> None:
    records: list[Entry] = []
    await summarise_backlog(
        SYSTEM,
        Lit(spawned_on(SYSTEM), os.environ),
        tmp_path / "removed-worktree",
        SummaryStore(Summaries(tmp_path / "summaries.db")),
        Summariser(),
        records.append,
    )
    [record] = events(records, BACKLOG_PASS)
    assert isinstance(record, WideEvent)
    assert (record.outcome, record.facts["gone"]) == ("ok", True)


@pytest.mark.outside
async def test_a_removed_directory_reads_as_no_backlog_saying_it_is_gone(project: Path) -> None:
    # The spawn's failure names the missing directory, not lit (which the project fixture put on PATH).
    gone = project / "removed-worktree"
    assert await read_backlog(Lit(spawned_on(SYSTEM), os.environ), gone) == Untracked(gone, gone=True)


@pytest.mark.outside
async def test_a_project_path_that_is_a_file_is_a_lit_that_never_started_not_a_removed_directory(project: Path) -> None:
    file = project / "a-file"
    file.write_text("")
    with pytest.raises(LitFailed, match="Not a directory") as failed:
        await read_backlog(Lit(spawned_on(SYSTEM), os.environ), file)
    assert failed.value.failure == Unlaunched()


@pytest.mark.outside
async def test_a_project_hands_cannot_enter_is_a_lit_that_never_started_not_a_removed_directory(project: Path) -> None:
    locked = project / "locked"
    (locked / "inside").mkdir(parents=True)
    locked.chmod(0)
    try:
        with pytest.raises(LitFailed, match="Permission denied") as failed:
            await read_backlog(Lit(spawned_on(SYSTEM), os.environ), locked / "inside")
        assert failed.value.failure == Unlaunched()
    finally:
        locked.chmod(0o700)


def fake_lit(script: str) -> None:
    """Make the `lit` the project fixture put first on PATH run `script` instead."""
    (Path(os.environ["PATH"].split(":")[0]) / "lit").write_text(f"#!/bin/sh\n{script}")


NEVER_INITIALIZED = refusing("workspace_not_initialized", "lit workspace is not initialized.")


@pytest.mark.outside
async def test_a_project_lit_was_never_set_up_in_has_no_backlog_and_its_pass_says_so_without_failing(
    project: Path, tmp_path: Path
) -> None:
    fake_lit(NEVER_INITIALIZED)
    summarise = Summariser()
    records: list[Entry] = []
    await summarise_backlog(
        SYSTEM,
        Lit(spawned_on(SYSTEM), os.environ),
        project,
        SummaryStore(Summaries(tmp_path / "summaries.db")),
        summarise,
        records.append,
    )
    [record] = events(records, BACKLOG_PASS)
    assert summarise.pages == []
    assert isinstance(record, WideEvent)
    assert (record.outcome, record.facts["tracked"]) == ("ok", False)
    assert record.counts == dict.fromkeys(
        (
            "things",
            "known",
            "said",
            "missing",
            "rounds",
            "calls",
            "failed_calls",
            "stray",
            "items",
            "items_said",
            "items_known",
            "items_missing",
        ),
        0,
    )


@pytest.mark.outside
async def test_a_refusal_for_any_other_reason_is_unread_never_untracked(project: Path) -> None:
    # lit's busy refusal arrives on code 1 (docs/cli-reference.md in links, "Every reason").
    fake_lit(refusing("workspace_busy", "another lit process holds the store"))
    with pytest.raises(LitFailed, match="workspace_busy"):
        await read_backlog(Lit(spawned_on(SYSTEM), os.environ), project)


@pytest.mark.outside
@pytest.mark.skipif(shutil.which("lit") is None, reason="lit's own refusals are what is matched")
@pytest.mark.parametrize("git", [True, False], ids=["lit never initialised", "outside any git repository"])
async def test_a_directory_real_lit_has_no_workspace_in_is_untracked(tmp_path: Path, git: bool) -> None:
    if git:
        init = await asyncio.create_subprocess_exec("git", "init", "-q", cwd=tmp_path)
        assert await init.wait() == 0
    assert await read_backlog(Lit(spawned_on(SYSTEM), os.environ), tmp_path) == Untracked(tmp_path)


def lit_that(records: Callable[[Mapping[str, str], Path], int], environment: Mapping[str, str]) -> Lit:
    """lit run in `environment`, which writes what `records` writes of its run to its events file, and exits on the code
    it gives."""

    async def lit(asked: Asked) -> Ended:
        assert asked.env is not None
        assert asked.cwd is not None
        return exited(records(asked.env, asked.cwd), err=b"lit stopped\n")

    return Lit(FakeChildren(VirtualClock(), {"lit": Answers(lit)}), environment)


def written(env: Mapping[str, str], cwd: Path, line: str) -> None:
    """`line` appended to the events file lit keeps for a run in `cwd` in `env`, as it was written: whole or torn."""
    events = events_file(env, cwd)
    assert isinstance(events, Path)
    events.parent.mkdir(parents=True, exist_ok=True)
    with events.open("a") as lines:
        lines.write(line + "\n")


def run_s(env: Mapping[str, str]) -> tuple[str, str]:
    """The trace and the span of the run `env` was handed."""
    _, trace, span, _ = env["TRACEPARENT"].split("-")
    return trace, span


@pytest.mark.parametrize("rotated", [False, True], ids=["as written", "rotated since"])
async def test_a_run_lit_recorded_no_workspace_for_is_untracked_wherever_its_line_is_kept(
    tmp_path: Path, rotated: bool
) -> None:
    lit = lit_that(
        lambda env, cwd: refused(env, cwd, "lit ls", "workspace_not_initialized", rotated=rotated),
        {"XDG_STATE_HOME": str(tmp_path / "state")},
    )
    assert await read_backlog(lit, tmp_path) == Untracked(tmp_path)


async def test_the_reason_a_refusal_is_read_by_is_the_run_s_own_never_a_worker_s_or_a_line_that_quotes_it(
    tmp_path: Path,
) -> None:
    def busy_with_others_after(env: Mapping[str, str], cwd: Path) -> int:
        code = refused(env, cwd, "lit ls", "workspace_busy")
        refused(env, cwd, "lit sync push", "workspace_not_initialized", worker="f" * 16)
        # Another trace's line, whose error quotes the run's traceparent as a value it was given.
        written(
            env,
            cwd,
            json.dumps(
                {
                    "event": "lit show",
                    "trace_id": "0" * 32,
                    "parent_span_id": "1" * 16,
                    "error": f"no issue {env['TRACEPARENT']}",
                    "reason": "workspace_not_initialized",
                }
            ),
        )
        return code

    with pytest.raises(LitFailed, match=r"\(workspace_busy\)") as failed:
        await read_backlog(lit_that(busy_with_others_after, {"XDG_STATE_HOME": str(tmp_path / "state")}), tmp_path)
    assert failed.value.failure == Reasoned("workspace_busy")


async def test_a_reason_on_disk_is_found_past_a_newer_torn_line_or_an_events_file_hands_cannot_read(
    tmp_path: Path,
) -> None:
    def kept_past_what_cannot_be_read(env: Mapping[str, str], cwd: Path) -> int:
        code = refused(env, cwd, "lit ls", "workspace_not_initialized", rotated=True)
        trace, span = run_s(env)
        events = events_file(env, cwd)
        assert isinstance(events, Path)
        with rotated(events).open("a") as lines:
            lines.write(f'{{"trace_id": "{trace}", "parent_span_id": "{span}", "rea\n')
        events.mkdir()
        return code

    assert await read_backlog(
        lit_that(kept_past_what_cannot_be_read, {"XDG_STATE_HOME": str(tmp_path / "state")}), tmp_path
    ) == Untracked(tmp_path)


def no_line(env: Mapping[str, str], cwd: Path) -> int:
    return 3


def a_line_of_no_reason(env: Mapping[str, str], cwd: Path) -> int:
    trace, span = run_s(env)
    written(env, cwd, json.dumps({"event": "lit ls", "trace_id": trace, "parent_span_id": span, "exit_code": 3}))
    return 3


def a_directory_for_each_file(env: Mapping[str, str], cwd: Path) -> int:
    events = events_file(env, cwd)
    assert isinstance(events, Path)
    events.mkdir(parents=True)
    rotated(events).mkdir()
    return 3


# Why lit's line gave no reason, for each way a refusal is left of none.
@pytest.mark.parametrize(
    ("records", "state", "why"),
    [
        (no_line, True, "events.jsonl holds no line for it; "),
        (a_line_of_no_reason, True, "events.jsonl names no reason"),
        (a_directory_for_each_file, True, "events.jsonl.1 could not be read"),
        (no_line, False, "lit had no XDG_STATE_HOME or HOME"),
    ],
    ids=["no line", "a line of no reason", "no file hands can read", "nowhere to keep one"],
)
async def test_a_refusal_whose_reason_lit_s_line_does_not_give_is_unexplained_saying_why(
    tmp_path: Path, records: Callable[[Mapping[str, str], Path], int], state: bool, why: str
) -> None:
    with pytest.raises(LitFailed, match=re.escape(why)) as failed:
        await read_backlog(lit_that(records, {"XDG_STATE_HOME": str(tmp_path / "state")} if state else {}), tmp_path)
    assert isinstance(failed.value.failure, Unexplained)
    assert why in failed.value.failure.why


@pytest.mark.outside
async def test_lit_runs_as_the_span_of_its_own_child_run_event_inside_the_work_it_is_run_for(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    fake_lit(NEVER_INITIALIZED)
    records: list[Entry] = []
    began = wide.begun(SYSTEM)
    with wide.unit("backlog.read", records.append, began):
        assert await read_backlog(Lit(SpawnedChildren(SYSTEM, records.append), os.environ), project) == Untracked(
            project
        )
    [ran] = events(records, "child.run")
    [line] = (tmp_path / "state" / "links-issue-tracker" / "events.jsonl").read_text().splitlines()
    assert (ran.trace_id, ran.span_id, ran.parent_id) == (
        began.span.trace_id,
        json.loads(line)["parent_span_id"],
        began.span.span_id,
    )


@pytest.mark.outside
async def test_a_read_of_lit_that_hangs_is_unread_and_its_process_is_not_left_running(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_lit("echo $$ > pid\nexec sleep 30\n")
    monkeypatch.setattr("hands.sessions.backlog.LIT_TIMEOUT_SECONDS", 0.5)
    # The deadline is on a clock the test moves, and moved only once lit has written its pid: on the machine's clock a
    # loaded machine can run out the half second before the shell has started.
    clock = VirtualClock()
    reading = asyncio.create_task(read_backlog(Lit(spawned_on(clock), os.environ), project))
    await clock.sleeping(0.5)
    # Created before written: the shell opens pid, then writes to it.
    while not (project / "pid").is_file() or not (project / "pid").read_text().strip():
        if reading.done():
            await reading  # lit never ran: raise the read's own error rather than wait on a pid that will not come
        await asyncio.sleep(0.01)
    clock.advance(0.5)
    with pytest.raises(LitFailed, match="was killed with SIGKILL, because it ran past"):
        await reading
    with pytest.raises(ProcessLookupError):
        os.kill(int((project / "pid").read_text()), 0)


async def test_a_summariser_that_cannot_start_is_a_failed_call_that_fails_the_pass(
    fake: FakeLit, tmp_path: Path
) -> None:
    async def no_claude(_page: str) -> str:
        raise SummaryFailed("the side question had no answer: no Claude Code to ask: claude")

    records: list[Entry] = []
    await summarise_backlog(
        SYSTEM, fake.lit(), PROJECT, SummaryStore(Summaries(tmp_path / "summaries.db")), no_claude, records.append
    )
    [record] = events(records, BACKLOG_PASS)
    assert isinstance(record, WideEvent)
    assert (
        record.outcome,
        record.counts["said"],
        record.counts["calls"],
        record.counts["failed_calls"],
    ) == ("failed", 0, 1, 1)
    said = "SummaryFailed: the side question had no answer: no Claude Code to ask: claude"
    assert record.facts["errors"] == (said,)
    assert record.error == f"the summariser failed on 3 things: {said}"


async def test_a_backlog_with_nothing_left_asks_the_summariser_nothing_and_its_pass_is_all_zeros(
    tmp_path: Path,
) -> None:
    fake = FakeLit.of(([ticket("t2", "Old bug", status="closed")], []))
    summarise = Summariser()
    records: list[Entry] = []
    await summarise_backlog(
        SYSTEM, fake.lit(), PROJECT, SummaryStore(Summaries(tmp_path / "summaries.db")), summarise, records.append
    )
    [record] = events(records, BACKLOG_PASS)
    assert summarise.pages == []
    # [LAW:nothing-unseen] ran and did nothing: every count written, as zero.
    assert isinstance(record, WideEvent)
    assert record.outcome == "ok"
    assert record.counts == dict.fromkeys(
        (
            "things",
            "known",
            "said",
            "missing",
            "rounds",
            "calls",
            "failed_calls",
            "stray",
            "items",
            "items_said",
            "items_known",
            "items_missing",
        ),
        0,
    )


# --- the tools


async def tools(project: Path, store: SummaryStore, lit: Lit) -> dict[str, Any]:
    sessions = new_sessions(clock=SYSTEM)
    await sessions.apply(Joined(Membership(SID, pid=4242, cwd=project, transcript=project / "s1.jsonl"), "startup"))
    return {tool.name: tool.body for tool in backlog_tools(sessions, store, lit)}


async def test_read_backlog_serves_titles_until_the_summaries_are_made_and_asks_for_them(
    fake: FakeLit, tmp_path: Path
) -> None:
    store = SummaryStore(Summaries(tmp_path / "summaries.db"))
    read_backlog = (await tools(PROJECT, store, fake.lit()))["read_backlog"]
    before = dict(await read_backlog(session="s1"))
    assert "summary" not in before
    assert before["unsummarised"] == 2
    # Where the tracker is, so the brain works it there with lit.
    assert before["directory"] == str(PROJECT)
    # The epic's closed ticket is out of the backlog, and counted as done under it.
    assert before["items"] == [
        {"id": "e1", "title": "The wire", "children_open": 2, "children_done": 1},
        {"id": "t1", "title": "Fix the flaky test", "status": "open"},
    ]
    # The read is a sighting: the backlog is asked for, to be said off the voice path.
    assert await store.wanted() == Backlog(PROJECT)
    await summarise_backlog(SYSTEM, fake.lit(), PROJECT, store, Summariser(), lambda _entry: None)
    after = dict(await read_backlog(session="s1"))
    assert after["summary"] == f"said {BACKLOG} 3"
    assert after["unsummarised"] == 0
    assert [item["summary"] for item in after["items"]] == ["said e1 2", "said t1 1"]


async def test_read_ticket_gives_the_summary_and_what_is_open_under_it_and_its_own_words_only_when_asked(
    fake: FakeLit, tmp_path: Path
) -> None:
    store = SummaryStore(Summaries(tmp_path / "summaries.db"))
    await summarise_backlog(SYSTEM, fake.lit(), PROJECT, store, Summariser(), lambda _entry: None)
    read_ticket = (await tools(PROJECT, store, fake.lit()))["read_ticket"]
    epic = dict(await read_ticket(session="s1", ticket="e1"))
    assert epic["summary"] == "said e1 2"
    assert "description" not in epic
    assert (epic["children_open"], epic["children_done"]) == (2, 1)
    assert [item["id"] for item in epic["open_children"]] == ["e1.a", "e1.b"]
    assert epic["open_children"][1] == {
        "id": "e1.b",
        "title": "The tail",
        "summary": "said e1.b 1",
        "status": "in_progress",
    }
    leaf = dict(await read_ticket(session="s1", ticket="e1.a"))
    assert leaf["parent"]["id"] == "e1"
    assert leaf["parent"]["children_done"] == 1
    assert leaf["open_children"] == []
    full = dict(await read_ticket(session="s1", ticket="t1", full=True))
    assert full["description"] == "It fails one run in ten."
    assert full["comments"] == [{"by": "claude", "at": "2026-09-29T10:00:00+00:00", "body": "Seen again on CI."}]


async def test_read_ticket_gives_a_ticket_the_backlog_no_longer_holds_by_its_state_as_lit_lists_it(
    fake: FakeLit, tmp_path: Path
) -> None:
    read_ticket = (await tools(PROJECT, SummaryStore(Summaries(tmp_path / "summaries.db")), fake.lit()))["read_ticket"]
    # A closed ticket, and an epic whose every ticket is closed: finished, not missing.
    assert await read_ticket(session="s1", ticket="t2") == {"id": "t2", "title": "Old bug", "state": "closed"}
    assert await read_ticket(session="s1", ticket="e2") == {"id": "e2", "title": "Done epic", "state": "closed"}
    full = dict(await read_ticket(session="s1", ticket="e1.c", full=True))
    assert (full["state"], full["description"], full["comments"]) == ("closed", "Which settings replace bare.", [])
    # A ticket filed under a closed one is in the backlog, under a parent lit lists as closed.
    fake.issues.append(ticket("t2.f", "Follow up", "What the fix left."))
    fake.relations.append(inside("t2", "t2.f"))
    assert dict(await read_ticket(session="s1", ticket="t2.f"))["parent"] == {
        "id": "t2",
        "title": "Old bug",
        "state": "closed",
    }
    assert await read_ticket(session="s1", ticket="nope") == {"error": f"lit keeps no ticket nope in {PROJECT}"}
    # One lit deleted is kept by lit, and handed over as deleted, with what it said.
    fake.issues.append({**ticket("t3", "Dropped", "Not needed."), "deleted_at": "2026-10-18T00:00:00Z"})
    fake.comments.append(
        {
            "id": "c3",
            "issue_id": "t3",
            "body": "Dropping it.",
            "created_at": "2026-10-18T00:00:00Z",
            "created_by": "claude",
        }
    )
    full = dict(await read_ticket(session="s1", ticket="t3", full=True))
    assert (full["state"], full["description"], [comment["body"] for comment in full["comments"]]) == (
        "open+deleted",
        "Not needed.",
        ["Dropping it."],
    )


async def test_read_ticket_refuses_what_cannot_be_one_ticket_id_without_asking_lit(
    fake: FakeLit, tmp_path: Path
) -> None:
    read_ticket = (await tools(PROJECT, SummaryStore(Summaries(tmp_path / "summaries.db")), fake.lit()))["read_ticket"]
    # lit is asked for tickets by a comma-separated list of ids: an empty one is no slot of it, and a comma two.
    for named in ("", "e1,t1"):
        assert await read_ticket(session="s1", ticket=named) == {
            "error": f"{named!r} is no ticket id: an id is never empty and holds no comma"
        }
    assert fake.calls == []


async def test_the_backlog_tools_read_the_same_bytes_however_much_history_the_workspace_gains_beside_the_epics_they_answer_of(
    fake: FakeLit, tmp_path: Path
) -> None:
    answers: list[tuple[object, object, list[bytes]]] = []
    for at, lit in enumerate((fake, grown())):
        bodies = await tools(PROJECT, SummaryStore(Summaries(tmp_path / f"summaries{at}.db")), lit.lit())
        answers.append(
            (
                await bodies["read_backlog"](session="s1"),
                await bodies["read_ticket"](session="s1", ticket="e1"),
                lit.written_out,
            )
        )
    assert answers[0] == answers[1]


async def test_the_backlog_tools_say_what_they_could_not_read(fake: FakeLit, tmp_path: Path) -> None:
    store = SummaryStore(Summaries(tmp_path / "summaries.db"))
    bodies = await tools(PROJECT, store, fake.lit())
    assert await bodies["read_backlog"](session="s9") == {"error": "there is no session s9"}
    fake.reads = exited(1, err=b"lit stopped\n")
    assert "could not be read" in str((await bodies["read_backlog"](session="s1"))["error"])
    assert "could not be read" in str((await bodies["read_ticket"](session="s1", ticket="t1"))["error"])
    fake.reads = UNTRACKED
    # No backlog is an answer, not an error; a ticket in it is still one the brain asked for that is not there.
    assert await bodies["read_backlog"](session="s1") == {
        "directory": str(PROJECT),
        "tracked": False,
        "why": "lit has no workspace there",
        "items": [],
    }
    assert "has no backlog, so no ticket t1" in str((await bodies["read_ticket"](session="s1", ticket="t1"))["error"])


async def test_a_workspace_gone_partway_through_a_tools_reads_is_no_backlog_whichever_read_found_it(
    fake: FakeLit, tmp_path: Path
) -> None:
    async def vanishing(asked: Asked) -> Ended:
        # The listing and the words are read; the workspace is gone before the closed children are counted.
        if fake.calls == ["ls", "ls"]:
            fake.reads = UNTRACKED
        return await fake.run(asked)

    lit = Lit(FakeChildren(VirtualClock(), {"lit": Answers(vanishing)}), os.environ)
    read_backlog = (await tools(PROJECT, SummaryStore(Summaries(tmp_path / "summaries.db")), lit))["read_backlog"]
    assert await read_backlog(session="s1") == {
        "directory": str(PROJECT),
        "tracked": False,
        "why": "lit has no workspace there",
        "items": [],
    }
    assert fake.calls == ["ls", "ls", "ls"]


@pytest.mark.outside
@pytest.mark.skipif(shutil.which("lit") is None, reason="the brain works a tracker with lit")
async def test_what_the_brain_files_ranks_comments_on_and_closes_from_its_own_directory_lands_in_the_tracker_read_backlog_reads(
    tmp_path: Path,
) -> None:
    repository, brain = tmp_path / "a project", tmp_path / "brain" / "cwd"
    repository.mkdir()
    brain.mkdir(parents=True)
    git_init = await asyncio.create_subprocess_exec("git", "init", "-q", cwd=repository)
    assert await git_init.wait() == 0
    lit_init = await asyncio.create_subprocess_exec(
        "lit", "init", cwd=repository, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
    )
    await lit_init.communicate()
    assert lit_init.returncode == 0
    bodies = await tools(
        repository, SummaryStore(Summaries(tmp_path / "summaries.db")), Lit(spawned_on(SYSTEM), os.environ)
    )
    empty = dict(await bodies["read_backlog"](session="s1"))
    assert empty["items"] == []

    def lit(*arguments: str) -> str:
        """lit as the brain's shell runs it: from the brain's own directory, in the directory read_backlog named; the id it printed."""
        command = f"cd {shlex.quote(str(empty['directory']))} && lit {shlex.join(arguments)}"
        return subprocess.run(
            ["/bin/sh", "-c", command], cwd=brain, check=True, capture_output=True, text=True
        ).stdout.split()[0]

    # Every ticket but an epic lives inside one, so the epic is the backlog's one item and the tickets its children.
    epic = lit("new", "--type", "epic", "--title", "Voice", "--topic", "voice")
    mic, parser, docs = (
        lit("new", "--parent", epic, "--title", title, "--topic", "voice")
        for title in ("Fix the flaky mic test", "Fix the parser", "Write the docs")
    )
    lit("rank", docs, "--above", mic)
    lit("comment", "add", parser, "--body", "Seen again on CI.")
    lit("close", mic, "--resolution", "obsolete", "--reason", "The mic test is gone.")
    read = dict(await bodies["read_backlog"](session="s1"))
    assert [item["title"] for item in read["items"]] == ["Voice"]
    children = dict(await bodies["read_ticket"](session="s1", ticket=epic))["open_children"]
    assert [child["title"] for child in children] == ["Write the docs", "Fix the parser"]
    commented = dict(await bodies["read_ticket"](session="s1", ticket=parser, full=True))
    assert [comment["body"] for comment in commented["comments"]] == ["Seen again on CI."]
    assert dict(await bodies["read_ticket"](session="s1", ticket=mic))["state"] == "closed:obsolete"


async def test_a_project_is_wanted_once_however_its_path_is_spelled(tmp_path: Path) -> None:
    real = tmp_path / "project"
    real.mkdir()
    (tmp_path / "link").symlink_to(real)
    store = SummaryStore(Summaries(tmp_path / "summaries.db"))
    # A session's cwd through a link, and a page's resolved path: one project, one pass.
    store.want(tmp_path / "link")
    store.want(real.resolve())
    assert await store.wanted() == Backlog(real.resolve())
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(store.wanted(), 0.2)


def test_the_store_keeps_what_it_was_told_across_opening_it_again(tmp_path: Path) -> None:
    key = digest("v1", "text", [])
    Summaries(tmp_path / "summaries.db").keep({key: "Kept."})
    reopened = Summaries(tmp_path / "summaries.db")
    assert reopened.known(key) == "Kept."
    # A key already said keeps its first summary.
    reopened.keep({key: "Rewritten."})
    assert reopened.known(key) == "Kept."
