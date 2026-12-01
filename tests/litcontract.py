"""What hands relies on of lit's writes, its listing and its export, as one contract held to two parties: the fake lit the unit layer
plays (FakeLit in tests/fakelit.py), in `make check`, and lit itself, in a workspace of its own, in the outside
tests. The cases are written once, here, through hands' own adapter (hands.sessions.backlog), and each holder runs all of
them against its own `project`, through its own `children`, so each asserts the same of both: that is what holds the fake to lit. A claim lit no
longer keeps fails the run against lit, and the fake is changed to match.

The claims: an epic is made at the bottom of its frame and found by its frame, title, and topic; a ticket filed is at the
top of its epic; a rank puts a ticket beside its target; lit lists its tree, each ticket after what holds it, one inside
an epic it archived in that epic's place, and one inside a ticket it deleted among the roots at its own rank; a move
keeps the ticket's rank, and the same move again is code 6,
state_already_holds, the reason lit records on its line of the events file under the trace hands hands it, wherever lit keeps that file, and no reason where it keeps none; a comment is held signed by its signer; each write's first word is the ticket it wrote; and lit lists no finished ticket,
an epic being finished once every ticket in it is at every depth, an emptied epic and an archived ticket counting for
none, with a closed ticket found by its id in its state and counted under its parent, and a title holding ` | ` read
whole."""

import os
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import pytest
from fakechildren import Answer as Ended
from fakechildren import exited
from fixtures import litevents
from fixtures.litevents import CODES, refused

from hands.sessions.backlog import (
    LIT_TIMEOUT_SECONDS,
    Backlog,
    Described,
    Failure,
    Inherited,
    Lit,
    LitFailed,
    Move,
    NewEpic,
    Person,
    Place,
    Reasoned,
    Unexplained,
    Workspace,
    adopt,
    comment,
    file_ticket,
    lookup,
    make_epic,
    rank,
    read_backlog,
    read_described,
    read_done,
    read_workspace,
)
from hands.sessions.child import Children, Ran
from hands.sessions.waitstatus import Exited

SIGNER = Person("hands-contract")


async def read(lit: Lit, project: Path) -> Backlog:
    backlog = await read_backlog(lit, project)
    assert isinstance(backlog, Backlog), backlog
    return backlog


async def described(lit: Lit, project: Path) -> Described:
    read = await read_described(lit, project)
    assert isinstance(read, Described), read
    return read


async def workspace(lit: Lit, project: Path) -> Workspace:
    read = await read_workspace(lit, project)
    assert isinstance(read, Workspace), read
    return read


async def made(lit: Lit, project: Path, title: str, inside: str | None = None) -> str:
    """The id of the epic lit made titled `title`, inside `inside` or among the roots, the first word it said."""
    said = await make_epic(lit, project, NewEpic("wake-word", title, inside, Place("above", "unused")), SIGNER)
    return said.split()[0]


async def done(lit: Lit, project: Path, ticket: str) -> None:
    """lit closes `ticket` as done."""
    await _unmade(lit, project, "done", ticket)


async def archive(lit: Lit, project: Path, ticket: str) -> None:
    """lit puts `ticket` away."""
    await _unmade(lit, project, "archive", ticket)


async def delete(lit: Lit, project: Path, ticket: str) -> None:
    """lit deletes `ticket`, keeping it."""
    await _unmade(lit, project, "delete", ticket)


async def _unmade(lit: Lit, project: Path, command: str, ticket: str) -> None:
    """lit run for a write hands makes none of, so the contract runs it as hands runs lit."""
    match await lit.children.run(
        "lit",
        command,
        ticket,
        "--reason",
        "Landed.",
        "--by",
        SIGNER.name,
        limit=LIT_TIMEOUT_SECONDS,
        cwd=project,
        env=lit.environment,
    ):
        case Ran(ending=Exited(code=0)):
            pass
        case ran:
            raise AssertionError(f"lit {command} {ticket} did not end 0: {ran}")


async def filed(lit: Lit, project: Path, epic: str, title: str) -> str:
    return await file_ticket(lit, project, epic, "wake-word", title, f"The words of {title}.", "contract", Inherited())


class LitContract:
    """The claims, one method each. A holder subclasses it and gives a `project` fixture and the `children` that run its lit: a directory lit holds an empty
    backlog for, as the party it holds runs it."""

    @pytest.fixture
    def lit(self, children: Children) -> Lit:
        """lit as hands runs it, by the holder's `children`, in the test's own environment."""
        return Lit(children, os.environ)

    async def test_an_epic_made_is_at_the_bottom_of_its_frame_and_found_by_its_title_and_topic(
        self, project: Path, lit: Lit
    ) -> None:
        train = await made(lit, project, "Train a new wake word")
        high = await made(lit, project, "wake word - high")
        backlog = await read(lit, project)
        assert backlog.roots() == (train, high)
        assert backlog.level_epics("wake-word", None) == {"high": high}

    async def test_a_ticket_filed_is_at_the_top_of_its_epic(self, project: Path, lit: Lit) -> None:
        epic = await made(lit, project, "Train a new wake word")
        first = await filed(lit, project, epic, "Hey hands")
        second = await filed(lit, project, epic, "Many wake words")
        backlog = await read(lit, project)
        assert backlog.children[epic] == (second, first)
        assert (backlog.tickets[first].title, backlog.above(first)) == ("Hey hands", backlog.tickets[epic])

    async def test_a_rank_puts_the_ticket_directly_beside_its_target(self, project: Path, lit: Lit) -> None:
        epic = await made(lit, project, "Train a new wake word")
        first = await filed(lit, project, epic, "Hey hands")
        second = await filed(lit, project, epic, "Many wake words")
        move = Move(second, Place("below", first))
        said = await rank(lit, project, move, SIGNER)
        assert said.split()[0] == second
        backlog = await read(lit, project)
        assert backlog.landed(move)
        assert backlog.children[epic] == (first, second)

    async def test_lit_lists_its_tree_and_a_ticket_inside_what_it_lists_not_where_that_was(
        self, project: Path, lit: Lit
    ) -> None:
        shelf = await made(lit, project, "Old wake words")
        gone = await made(lit, project, "Wake words nobody asked for")
        last = await made(lit, project, "Many wake words")
        shelved = await filed(lit, project, last, "Ok computer")
        orphan = await filed(lit, project, last, "Hello there")
        # Each keeps the rank it was filed at, below every epic, as it moves.
        await adopt(lit, project, shelved, shelf, SIGNER)
        await adopt(lit, project, orphan, gone, SIGNER)
        await archive(lit, project, shelf)
        await delete(lit, project, gone)
        # By rank alone the shelved one would be last, and were a deleted ticket a parent the orphan would be first: lit
        # lists the shelved one where its archived epic was, and the orphan at its own rank among the roots.
        assert (await read(lit, project)).roots() == (shelved, last, orphan)

    async def test_a_move_keeps_the_tickets_rank_and_the_same_move_again_already_holds(
        self, project: Path, lit: Lit
    ) -> None:
        epic = await made(lit, project, "Train a new wake word")
        ticket = await filed(lit, project, epic, "Hey hands")
        high = await made(lit, project, "wake word - high")
        later = await filed(lit, project, high, "Many wake words")
        said = await adopt(lit, project, ticket, high, SIGNER)
        assert said.split()[0] == ticket
        backlog = await read(lit, project)
        # It keeps the rank it had, ahead of the one filed into its new epic after it, so it is not last there.
        assert backlog.above(ticket) == backlog.tickets[high]
        assert backlog.children[high] == (ticket, later)
        with pytest.raises(LitFailed, match="exited 6") as again:
            await adopt(lit, project, ticket, high, SIGNER)
        assert again.value.failure == Reasoned("state_already_holds")

    @pytest.mark.parametrize(
        ("state", "failure"),
        [
            ({"XDG_STATE_HOME": ""}, Reasoned("state_already_holds")),
            ({"XDG_STATE_HOME": "{tmp}/state"}, Reasoned("state_already_holds")),
            # A relative XDG_STATE_HOME is taken from the directory lit runs in.
            ({"XDG_STATE_HOME": "state"}, Reasoned("state_already_holds")),
            # With neither, lit keeps no line, nor finds the mirror a write needs, and hands looks for no line.
            (
                {"XDG_STATE_HOME": "", "HOME": ""},
                Unexplained("lit had no XDG_STATE_HOME or HOME to keep its events line under"),
            ),
        ],
        ids=["under HOME", "under XDG_STATE_HOME", "under a relative XDG_STATE_HOME", "under neither"],
    )
    async def test_a_refusal_s_reason_is_read_off_lit_s_line_wherever_lit_keeps_it(
        self, project: Path, lit: Lit, tmp_path: Path, state: dict[str, str], failure: Failure
    ) -> None:
        epic = await made(lit, project, "Train a new wake word")
        ticket = await filed(lit, project, epic, "Hey hands")
        high = await made(lit, project, "wake word - high")
        await adopt(lit, project, ticket, high, SIGNER)
        keeping = Lit(
            lit.children, {**lit.environment, **{name: value.format(tmp=tmp_path) for name, value in state.items()}}
        )
        with pytest.raises(LitFailed) as again:
            await adopt(keeping, project, ticket, high, SIGNER)
        assert again.value.failure == failure

    async def test_a_comment_is_held_on_its_ticket_signed_by_its_signer(self, project: Path, lit: Lit) -> None:
        epic = await made(lit, project, "Train a new wake word")
        ticket = await filed(lit, project, epic, "Hey hands")
        said = await comment(lit, project, ticket, "Split it", SIGNER)
        assert said.split()[0] == ticket
        [note] = (await workspace(lit, project)).comments[ticket]
        assert (note.by, note.body) == (SIGNER.name, "Split it")

    async def test_a_finished_ticket_is_out_of_the_backlog_and_an_epic_is_finished_once_its_every_ticket_is(
        self, project: Path, lit: Lit
    ) -> None:
        epic = await made(lit, project, "Train a new wake word")
        emptied = await made(lit, project, "wake word - high", inside=epic)
        ticket = await filed(lit, project, epic, "Hey | hands")
        await done(lit, project, ticket)
        backlog = await read(lit, project)
        # lit counts the tickets in an epic, at every depth: an epic with none in it is open, and the one holding it and
        # a closed ticket is closed, so it is listed no more and frames the open one as a root.
        assert tuple(backlog.tickets) == (emptied,)
        assert backlog.roots() == (emptied,)
        assert backlog.above(emptied) == backlog.outside[epic]
        assert {id: str(row.state) for id, row in backlog.outside.items()} == {epic: "closed"}
        found = await lookup(lit, project, (ticket, "probe-nope"))
        assert {id: (str(row.state), row.title, row.parent) for id, row in found.items()} == {
            ticket: ("closed", "Hey | hands", epic)
        }
        assert await read_done(lit, project, backlog, (epic, emptied)) == {epic: 1, emptied: 0}

    async def test_an_archived_ticket_counts_for_none_of_its_epics_state(self, project: Path, lit: Lit) -> None:
        epic = await made(lit, project, "Train a new wake word")
        shelved = await filed(lit, project, epic, "Hey hands")
        landed = await filed(lit, project, epic, "Many wake words")
        await archive(lit, project, shelved)
        await done(lit, project, landed)
        assert (await read(lit, project)).tickets == {}
        found = await lookup(lit, project, (epic, shelved))
        assert {id: str(row.state) for id, row in found.items()} == {epic: "closed", shelved: "open+archived"}

    async def test_a_title_holding_the_listings_separator_is_read_whole(self, project: Path, lit: Lit) -> None:
        epic = await made(lit, project, "Voice | wire")
        ticket = await filed(lit, project, epic, "Mic | parser | tail")
        read = await described(lit, project)
        assert (read.tickets[epic].title, read.tickets[ticket].title) == ("Voice | wire", "Mic | parser | tail")
        assert read.descriptions[ticket] == "The words of Mic | parser | tail."


@dataclass(frozen=True)
class Refusal:
    """lit stopping short of what it was asked, on `reason`: it says `why`, exits on the code it gives `reason`, and
    records `reason` on its invocation's line of the events file."""

    reason: str
    why: str


def answered(answer: "Ended | Refusal", env: Mapping[str, str], cwd: Path, command: str) -> Ended:
    """What a run of lit's `command` in `cwd`, in `env`, that ends in `answer` leaves: a refusal's line in its events
    file, and what it exited with."""
    match answer:
        case Refusal(reason=reason, why=why):
            return exited(refused(env, cwd, command, reason), err=f"{why}\nremediation: retry\n".encode())
        case ended:
            return ended


def refusing(reason: str, why: str) -> str:
    """A stub lit's script that refuses as `answered` has the fake refuse, for the subcommand it was run with."""
    return f'"{sys.executable}" "{litevents.__file__}" {reason} "lit $1"\necho \'{why}\' >&2\nexit {CODES[reason]}'
