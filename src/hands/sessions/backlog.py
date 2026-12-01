"""A project's lit backlog, its unfinished tickets in their tree, read from `lit ls` as lit lists them; and the whole
workspace behind it, read from `lit export`, for the readers of what only the export holds: comments, closings, and
archived tickets.

The backlog is asked for alone, so reading it costs what the backlog holds, whatever history the workspace has behind
it: the export writes every ticket, comment and event lit ever kept. Each is read fresh at every call and kept nowhere
[LAW:one-source-of-truth]: lit is where the backlog is, and its rank order is changed only by the lit writes here:
`lit rank`, and the `lit new` and `lit parent set` that place a ticket.
"""

import asyncio
import errno
import re
from collections import Counter
from collections.abc import Awaitable, Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from functools import cached_property
from pathlib import Path
from types import MappingProxyType
from typing import ClassVar, Literal, get_args

# [LAW:no-silent-failure] PyYAML's loader over libyaml: a PyYAML built without libyaml has none, and this import fails
# naming it, where the first read of a backlog would otherwise fail on it.
from yaml import CBaseLoader, YAMLError, load_all

from hands.core.summaries import Thing
from hands.core.trace import Span
from hands.sessions import child, waitstatus, wide
from hands.sessions.child import Children
from hands.sessions.lines import newest_first
from hands.sessions.payload import Payload, Rejected, one_of

# The largest workspace on this machine (links, 8.6 MB of export) takes 5 s to export; past this lit is stuck, not slow.
LIT_TIMEOUT_SECONDS = 30.0

# The export versions whose every field read here means what this parser reads it as; another is refused rather than
# half read. 5 adds each ticket's plan and its law reviews to 4 (lit 0.21), and neither is read here; an issue's other
# fields are written as before (links internal/model/model.go, issueJSON).
EXPORT_VERSIONS = (4, 5)

# The statuses of a ticket in the backlog: lit's listing holds no other.
Unfinished = Literal["open", "in_progress"]
UNFINISHED: tuple[Unfinished, ...] = get_args(Unfinished)
Status = Literal[Unfinished, "closed"]
STATUSES: tuple[Status, ...] = get_args(Status)
# What lit did with a ticket it keeps out of its listing: put it away, or deleted it.
Retention = Literal["archived", "deleted"]
RETENTIONS: tuple[Retention, ...] = get_args(Retention)

# [LAW:one-source-of-truth] the columns of lit's listing a ticket is read from, each cell read by its column's name. The
# title is last: lit refuses a line break in one and writes a ` | ` inside one as is, so the line's last cell is the
# whole title.
COLUMNS = ("id", "state", "type", "topic", "parent", "title")
# The columns a closed child is counted by: which it is, and what it is inside. Its title is not read, since the closed
# children of an epic grow with its history.
CLOSED = ("id", "parent")
# The listing of tickets by id in every state lit keeps them in, so the ids alone choose what it holds.
EVERY_STATE = ("--status", ",".join(STATUSES), "--include-archived", "--include-deleted")

# A state as lit's listing writes it (links docs/cli-reference.md, "lit ls"): the status, why a closed ticket closed, and
# what lit did with one it keeps out of its listing, as in `closed:duplicate+archived`.
_STATE = re.compile(r"(?P<status>[a-z_]+)(?::(?P<resolution>[a-z_]+))?(?:\+(?P<retention>[a-z_]+))?")

# The id of the whole backlog, as a thing to be said, beside the ids lit gives its tickets.
BACKLOG = "backlog"

# [LAW:one-source-of-truth] the levels a ticket is put at, highest first: each topic has an epic for each, and the
# order the user ranks those epics in is the order their tickets are pulled in. lit's own priority is not touched.
Level = Literal["high", "normal", "low"]
LEVELS: tuple[Level, ...] = get_args(Level)


def parse_level(named: str) -> Level | None:
    """The level `named` names, None where it names none."""
    return next((level for level in LEVELS if level == named), None)


def level_title(topic: str, level: Level) -> str:
    """The title of `topic`'s epic for `level`: the slug's words, then the level, as in `wake word - high`."""
    return f"{topic.replace('-', ' ')} - {level}"


@dataclass(frozen=True)
class Lit:
    """lit as hands runs it: started by `children`, in a copy of `environment` taken as it is made, so a later change to
    the process's own environment reaches no lit run. [LAW:one-source-of-truth] every lit run for hands is run in it,
    as its signer has it (`Signer.runs_in`)."""

    children: Children
    environment: Mapping[str, str]

    def __post_init__(self) -> None:
        object.__setattr__(self, "environment", MappingProxyType(dict(self.environment)))


@dataclass(frozen=True)
class Person:
    """A person a write is lit's for: the name lit records the write under, on a command that takes `--by`, and on
    every command, the environment it runs in for them."""

    name: str

    @property
    def signature(self) -> tuple[str, ...]:
        return ("--by", self.name)

    def runs_in(self, environment: Mapping[str, str]) -> Mapping[str, str]:
        """`environment` without the Claude Code session hands may have been started inside, which lit would take for
        who acts before any `--by`."""
        return {name: value for name, value in environment.items() if name != "CLAUDE_CODE_SESSION_ID"}


@dataclass(frozen=True)
class Inherited:
    """Whoever the environment hands runs in says acts: inside a Claude Code session, that session. A read runs as it,
    and so does a write hands makes of its own accord."""

    @property
    def signature(self) -> tuple[str, ...]:
        return ()

    def runs_in(self, environment: Mapping[str, str]) -> Mapping[str, str]:
        return environment


# Who a lit run is made as.
Signer = Person | Inherited


@dataclass(frozen=True)
class Reasoned:
    """lit refused, on `reason`, the token its line in its events file names for the refusal (links docs/cli-reference.md,
    "Every reason")."""

    reason: str


@dataclass(frozen=True)
class Unexplained:
    """lit exited non-zero, and hands could not read a reason for it off lit's line, and why: lit keeps the line only as
    it can (links docs/events.md), so a lit that could not write it, or a file hands cannot read, leaves a refusal of no
    reason."""

    why: str


@dataclass(frozen=True)
class Unexited:
    """lit did not end on an exit of its own: it was killed past its limit or by a signal, wrote past what hands reads,
    or was never reaped."""


@dataclass(frozen=True)
class NoTicketId:
    """lit exited 0 on a `lit new` and said no ticket's id."""


@dataclass(frozen=True)
class ProjectGone:
    """The directory lit was to run in no longer exists (a worktree cleaned up): lit never started there."""


@dataclass(frozen=True)
class Unlaunched:
    """The OS could not start lit's program in the directory; the message says what the OS said."""


# [LAW:types-are-the-program] how lit failed, closed, and [LAW:one-source-of-truth] the one discriminator of it: a
# caller tells each failure from the others by matching it, never by reading the message. The last two are lit never
# run, so nothing was written.
Failure = Reasoned | Unexplained | Unexited | NoTicketId | ProjectGone | Unlaunched


class LitFailed(Exception):
    """lit did not do what it was asked in a directory: the message says why, and `failure` is how."""

    def __init__(self, message: str, failure: Failure) -> None:
        super().__init__(message)
        self.failure = failure


@dataclass(frozen=True)
class Untracked:
    """A directory lit was never set up in, or that is in no git repository: it has no backlog, which is an answer, not
    a failure. `gone` says the directory itself was removed (a worktree cleaned up), so there is nothing to run lit in."""

    project: Path
    gone: bool = False

    @property
    def why(self) -> str:
        """[LAW:one-source-of-truth] why there is no backlog, as every reader says it."""
        return "the directory no longer exists" if self.gone else "lit has no workspace there"


# A failed lit command's reason is the token lit's published contract (links docs/cli-reference.md) tells apart the
# failures one exit code covers by. Two say it has no workspace here: `lit init` never ran in this repository, or this
# is no git repository.
NO_WORKSPACE = ("workspace_not_initialized", "outside_git_workspace")


@dataclass(frozen=True)
class State:
    """A ticket's state as lit lists it: its status, why lit closed it where it recorded why, and what lit did with it
    where it keeps it out of its listing."""

    status: Status
    resolution: str | None
    retention: Retention | None

    def __str__(self) -> str:
        """The state as lit writes it."""
        resolved = "" if self.resolution is None else f":{self.resolution}"
        return f"{self.status}{resolved}{'' if self.retention is None else f'+{self.retention}'}"


def parse_state(written: str) -> State:
    """[LAW:parse-dont-validate] the state lit's listing wrote; raises Rejected naming what it is not."""
    found = _STATE.fullmatch(written)
    if found is None:
        raise Rejected(
            f"a state lit lists is a status, a reason, and a retention, as in closed:duplicate+archived, not {written!r}"
        )
    return State(
        one_of(found["status"], STATUSES, "a status lit lists is one of"),
        found["resolution"],
        _retention(found["retention"]),
    )


def _retention(written: str | None) -> Retention | None:
    """What lit did with a ticket it keeps out of its listing, None for one it lists."""
    if written is None:
        return None
    retention: Retention = one_of(written, RETENTIONS, "a ticket lit keeps out of its listing is one of")
    return retention


@dataclass(frozen=True)
class Listed:
    """A ticket as lit's listing writes it, one line of COLUMNS: where it is, and what it is called. `parent` is the
    parent lit names for it, whether or not lit lists that parent."""

    id: str
    state: State
    kind: str
    topic: str
    parent: str | None
    title: str


def parse_listing(raw: bytes) -> tuple[Listed, ...]:
    """`lit ls --columns` of COLUMNS, parsed once [LAW:parse-dont-validate]: a Listed a line, in the order lit listed them."""
    return tuple(map(_listed, _lines(raw)))


def _lines(raw: bytes) -> list[str]:
    """The lines lit's listing wrote, each ended by its newline and nowhere else, since lit refuses a line break in a
    title; raises Rejected where they are not text, or the last is cut short of its newline. A listing is one whole
    answer, so a part of it lit did not write is refused rather than read around."""
    try:
        *lines, rest = raw.decode().split("\n")
    except UnicodeDecodeError as error:
        raise Rejected(f"lit's listing is not UTF-8: {error}") from None
    if rest:
        raise Rejected(f"lit's listing ends inside a line: {rest!r}")
    return lines


def _listed(line: str) -> Listed:
    cell = _cells(line, COLUMNS)
    return Listed(
        cell["id"],
        parse_state(cell["state"]),
        cell["type"],
        cell["topic"],
        None if cell["parent"] == "-" else cell["parent"],
        cell["title"],
    )


def _cells(line: str, columns: tuple[str, ...]) -> Mapping[str, str]:
    """[LAW:single-enforcer] a line of lit's listing of `columns`, each cell by its column's name: the one way a line of
    any listing is split. The last cell is the rest of the line, so a title, which lit writes last, is read whole."""
    cells = line.split(" | ", len(columns) - 1)
    if len(cells) != len(columns):
        raise Rejected(
            f"a line of lit's listing is {len(columns)} fields, {', '.join(columns)}, not {len(cells)}: {line!r}"
        )
    return dict(zip(columns, cells, strict=True))


@dataclass(frozen=True)
class Words:
    """A ticket's own words, as one document of lit's yaml writes them, so both are of the same ticket as lit held it."""

    title: str
    description: str


def parse_words(raw: bytes) -> Mapping[str, Words]:
    """`lit ls --format yaml`, parsed once [LAW:parse-dont-validate]: each ticket's own words, by its id. Every scalar is
    read as the text lit wrote (CBaseLoader), so none is taken for a number, a time, or a truth value."""
    try:
        documents: list[object] = list(load_all(raw, Loader=CBaseLoader))
    except YAMLError as error:
        raise Rejected(f"lit's yaml does not parse: {error}") from None
    written = [Payload.of(document, "a ticket lit wrote as yaml") for document in documents]
    return {ticket.text("id"): Words(ticket.text("title"), ticket.text("description")) for ticket in written}


@dataclass(frozen=True)
class Epic:
    """An unfinished epic of the backlog, as lit lists it. It has no status of its own in lit, only the one its tickets
    add up to, which puts it in the backlog and is said as nothing."""

    id: str
    title: str
    topic: str
    # The parent lit ranks it inside, as a ticket's is.
    parent: str | None
    kind: ClassVar[str] = "epic"
    status: ClassVar[None] = None


@dataclass(frozen=True)
class Ticket:
    """An unfinished ticket of the backlog that is not an epic, as lit lists it: of lit's type `kind`, in its status."""

    id: str
    title: str
    kind: str
    # The parent lit ranks it inside, held in the backlog or outside it (`Backlog.above`); None for one lit ranks among
    # the roots, which a ticket whose parent lit deleted is.
    parent: str | None
    status: Unfinished


@dataclass(frozen=True)
class Issue:
    """A ticket as lit's export holds it, whatever its state: what a reader of the workspace's history reads of it."""

    id: str
    title: str
    description: str
    kind: str
    topic: str
    # None for an epic: lit exports no status for one, since an epic's state is its children's.
    status: Status | None
    labels: frozenset[str]
    # The ticket lit closed this one into, as a duplicate of it or superseded by it; None for one it closed into none.
    redirect_target: str | None
    # When lit closed it; None for a ticket open or in progress, and for an epic.
    closed_at: datetime | None


@dataclass(frozen=True)
class Comment:
    by: str
    at: datetime
    body: str


# The side of another ticket a ticket is ranked on, as lit's own flag for it names it.
Side = Literal["above", "below"]


@dataclass(frozen=True)
class Place:
    """Where a ticket is ranked: directly above or directly below another of its frame."""

    side: Side
    target: str

    def __str__(self) -> str:
        return f"{self.side} {self.target}"


@dataclass(frozen=True)
class Move:
    """A rank lit carries out as asked: a ticket put next to another ticket lit ranks it among. Made by `Backlog.move`."""

    ticket: str
    place: Place

    def __str__(self) -> str:
        return f"{self.ticket} {self.place}"


@dataclass(frozen=True)
class Standing:
    """Where a ticket stands among its topic's levels: the epic it is inside, and the level that epic is its topic's
    epic for, None where it is none of them."""

    epic: str
    level: Level | None


@dataclass(frozen=True)
class NewEpic:
    """A topic's epic for a level that lit holds none of yet: made inside the parent of the ticket's epic, and put at
    `place`, so the topic's levels stay in their order."""

    topic: str
    title: str
    parent: str | None
    place: Place


@dataclass(frozen=True)
class Leveling:
    """A ticket moved into its topic's epic for a level: one lit holds, by its id, or one it is to make first. Made by
    `Backlog.leveling`."""

    ticket: str
    level: Level
    epic: str | NewEpic


@dataclass(frozen=True)
class Backlog:
    """Every unfinished ticket and epic lit lists for one project, in the order lit lists them [LAW:one-source-of-truth]:
    its tree walked, each ticket followed directly by what lit holds inside it, siblings in rank order. So the tickets
    lit ranks inside one parent, or among the roots, are in rank order; one inside an epic lit lists not, closed or
    archived, is where that epic would be, and one inside a ticket lit deleted is among the roots at its own rank, as
    lit holds a deleted ticket no parent. Nothing finished is in it: lit's listing holds no closed ticket, and no epic
    whose every ticket is closed."""

    tickets: Mapping[str, Epic | Ticket]
    # Each parent a ticket here is ranked inside that the backlog does not hold, as lit lists it: closed, or archived.
    outside: Mapping[str, Listed]

    def above(self, id: str) -> Epic | Ticket | Listed | None:
        """[LAW:one-source-of-truth] the parent lit ranks `id` inside, the one way it is read off the ticket: one the
        backlog holds, or one lit keeps outside it; None for a ticket lit ranks among the roots."""
        match self.tickets[id].parent:
            case None:
                return None
            case parent if parent in self.tickets:
                return self.tickets[parent]
            case parent:
                return self.outside[parent]

    @cached_property
    def children(self) -> Mapping[str, tuple[str, ...]]:
        """Each parent's children in the backlog, in rank order: the tree is made of these, and a ticket inside a parent
        lit closed or archived is a root of it."""
        children: dict[str, tuple[str, ...]] = {}
        for id in self.tickets:  # each frame in rank order, so each parent's children are too
            match self.above(id):
                case Epic(id=parent) | Ticket(id=parent):
                    children[parent] = (*children.get(parent, ()), id)
                case Listed() | None:
                    pass
        return children

    def frame(self, id: str) -> tuple[str, ...]:
        """Every ticket lit ranks `id` among, itself included, in rank order: those inside the same parent, or the roots."""
        return tuple(other for other, ticket in self.tickets.items() if ticket.parent == self.tickets[id].parent)

    def move(self, ticket: str, place: Place) -> Move:
        """`ticket` put at `place`, as a move lit carries out as asked; raises Rejected naming why it is not one.

        [LAW:single-enforcer] the one check of a move: lit refuses no rank across frames, it ranks the parent instead and
        exits 0, so a move it would carry out otherwise is never asked of it.
        """
        for id in (ticket, place.target):
            if id not in self.tickets:
                raise Rejected(f"the backlog has no ticket {id}")
        if ticket == place.target:
            raise Rejected(f"{ticket} cannot be ranked next to itself")
        if place.target not in self.frame(ticket):
            raise Rejected(
                f"{ticket} and {place.target} are not inside the same parent, and lit ranks a ticket only among those inside its own"
            )
        return Move(ticket, place)

    def landed(self, move: Move) -> bool:
        """Whether this backlog has `move` as lit was asked to make it: the ticket directly above or below its target, in
        the frame they share."""
        if move.ticket not in self.tickets:
            return False
        frame = self.frame(move.ticket)
        if move.place.target not in frame:
            return False
        at = frame.index(move.place.target)
        match move.place.side:
            case "above":
                return frame[at - 1 : at] == (move.ticket,)
            case "below":
                return frame[at + 1 : at + 2] == (move.ticket,)

    def level_of(self, epic: Epic) -> Level | None:
        """The level an epic is its topic's epic for, read off its exact title; None for an epic of no level."""
        return next((level for level in LEVELS if epic.title == level_title(epic.topic, level)), None)

    def level_epics(self, topic: str, frame: str | None) -> Mapping[Level, str]:
        """`topic`'s epic for each level it has one for inside `frame` (None for the roots): the epic the backlog holds
        and lit ranks there of that topic titled exactly so, the first ranked where there are more.

        [LAW:one-source-of-truth] the one way a level's epic is found: by its frame, title, and topic in lit, read fresh.
        A press never makes a second epic for a level the backlog holds in the frame: one emptied, every ticket moved out
        of it, is open in lit, and is used again. One whose every ticket is closed is finished work, and one lit archived
        is put away: lit lists neither, so a press makes another epic for the level.
        """
        epics: dict[Level, str] = {}
        for id, ticket in self.tickets.items():  # each frame in rank order, so the first ranked is kept
            if (
                isinstance(ticket, Epic)
                and ticket.topic == topic
                and ticket.parent == frame
                and (level := self.level_of(ticket)) is not None
            ):
                epics.setdefault(level, id)
        return epics

    def leveled(self, id: str) -> Epic | None:
        """The epic among whose topic's levels a ticket stands; None for one no level holds: an epic, a ticket inside no
        epic the backlog holds, or one whose epic lit ranks inside anything but the roots or an epic the backlog holds.
        A level's epic is found and made inside its epic's frame, and lit files a ticket only inside an epic, so none is
        made inside a ticket; and none inside work lit closed or put away (archived), which the tree does not draw."""
        match self.tickets[id], self.above(id):
            case Ticket(), Epic() as epic if isinstance(self.above(epic.id), Epic | None):
                return epic
            case _:
                return None

    def standing(self, id: str) -> Standing | None:
        """Where a ticket stands among its topic's levels, read off the title and topic of the epic it is inside; None
        for one no level holds (`leveled`)."""
        epic = self.leveled(id)
        return None if epic is None else Standing(epic.id, self.level_of(epic))

    def leveling(self, ticket: str, level: Level) -> Leveling:
        """`ticket` moved into its epic's topic's epic for `level`, in the frame of its epic; raises Rejected naming why
        it cannot be.

        [LAW:single-enforcer] the one check of a leveling, as `move` is of a rank. Where lit holds no epic for the level
        there, one is made, and ranked so the topic's levels stay in their order, high over normal over low: directly
        above the first of its epics for a lower level, or else directly below the last for a higher one, or else beside
        the ticket's epic itself, above it for high and below it otherwise.
        """
        # A closed ticket is not in the backlog, so it is put at no level.
        if ticket not in self.tickets:
            raise Rejected(f"the backlog has no ticket {ticket}")
        match self.leveled(ticket):
            case None:
                raise Rejected(
                    f"{ticket} is an epic, inside no epic the backlog holds, or inside an epic lit ranks under neither the roots nor an epic the backlog holds, so it has no level"
                )
            case Epic() as epic if self.level_of(epic) == level:
                raise Rejected(f"{ticket} is already in {epic.id}, its topic's {level} epic")
            case Epic() as epic:
                pass
        topic, parent, frame = epic.topic, epic.parent, self.frame(epic.id)
        epics = self.level_epics(topic, parent)
        # The topic's level epics beside the ticket's epic, in rank order, each by how far down the levels it is.
        ladder = sorted(((id, LEVELS.index(at)) for at, id in epics.items()), key=lambda rung: frame.index(rung[0]))
        rung = LEVELS.index(level)
        place = (
            next((Place("above", id) for id, at in ladder if at > rung), None)
            or next((Place("below", id) for id, at in reversed(ladder) if at < rung), None)
            or Place("above" if level == "high" else "below", epic.id)
        )
        found = epics.get(level)
        return Leveling(
            ticket, level, NewEpic(topic, level_title(topic, level), parent, place) if found is None else found
        )

    def roots(self) -> tuple[str, ...]:
        """What the backlog is made of: every ticket under no parent the backlog holds, in the order lit lists them.

        Epics and loose tickets, and a follow-up filed under a ticket already closed, which stands on its own rather
        than vanishing with the parent the tree no longer shows.
        """
        return tuple(id for id in self.tickets if not isinstance(self.above(id), Epic | Ticket))


def backlog_of(listing: Sequence[Listed], parents: Mapping[str, Listed]) -> Backlog:
    """The backlog lit listed as `listing`, each ticket inside the parent lit ranks it in: one the listing holds, or one
    of `parents`, the parents it names and does not list, as lit lists them, unless lit deleted it.

    Raises Rejected for a ticket in `listing` that is not unfinished.
    """
    outside = {id: parent for id, parent in parents.items() if parent.state.retention != "deleted"}
    framing = {row.id for row in listing} | outside.keys()
    return Backlog({row.id: _ticket(row, row.parent if row.parent in framing else None) for row in listing}, outside)


def _ticket(row: Listed, parent: str | None) -> Epic | Ticket:
    """[LAW:parse-dont-validate] a row of lit's listing as the backlog holds it: the one place a listed row's type is read
    for whether the backlog holds it as an epic."""
    match row.state:
        case State(status=status, retention=None) if status in UNFINISHED:
            return (
                Epic(row.id, row.title, row.topic, parent)
                if row.kind == "epic"
                else Ticket(row.id, row.title, row.kind, parent, status)
            )
        case state:
            raise Rejected(
                f"lit listed {row.id} as {state}, and its listing holds only {' and '.join(UNFINISHED)} tickets"
            )


@dataclass(frozen=True)
class Described(Backlog):
    """A backlog with each of its tickets' own words, read by their ids once lit listed them: what its summaries are
    made of. Made by `read_described`, which has lit describe every ticket the backlog holds."""

    descriptions: Mapping[str, str]

    @classmethod
    def of(cls, backlog: Backlog, words: Mapping[str, Words]) -> "Described":
        """[LAW:one-source-of-truth] `backlog` with the words lit wrote of each of its tickets: each ticket's place is the
        listing's, and its title and description are the one document of its words, so it has one title, the one its
        summary is made of."""
        return cls(
            {id: replace(ticket, title=words[id].title) for id, ticket in backlog.tickets.items()},
            backlog.outside,
            {id: words[id].description for id in backlog.tickets},
        )

    def text(self, id: str) -> str:
        """What a ticket says, and so what its summary is made of and keyed by."""
        return f"{self.tickets[id].title}\n\n{self.descriptions[id]}"

    def thing(self) -> Thing:
        """The backlog as a thing to be said: its roots, each over its children."""

        def of(id: str) -> Thing:
            return Thing(id, self.text(id), tuple(of(child) for child in self.children.get(id, ())))

        # The backlog has no text of its own: it is what it holds.
        return Thing(BACKLOG, "", tuple(of(id) for id in self.roots()))


async def read_backlog(lit: Lit, project: Path) -> Backlog | Untracked:
    """The backlog `lit` lists for `project`, or that it has none (no lit workspace, or the directory is gone); raises
    LitFailed when lit cannot say, and Rejected when what it said does not parse.

    [LAW:one-source-of-truth] one listing says which tickets the backlog holds, in what order, and where each is; the
    state of each parent it names and does not list is read by id after it, which frames its tickets' rank unless lit
    deleted it. So what lit is asked for costs what the backlog holds, never what the workspace held before it.
    """
    return await tracked(project, _backlog(lit, project))


async def read_described(lit: Lit, project: Path) -> Described | Untracked:
    """The backlog `lit` lists for `project`, as `read_backlog`, with the words of each of its tickets; raises as it
    does. The words are asked for by the ids lit listed, so a write between the reads moves no ticket into or out of the
    backlog."""
    return await tracked(project, _described(lit, project))


async def _backlog(lit: Lit, project: Path) -> Backlog:
    listed = await _lit(lit, project, "ls", "--sort", "rank:asc", "--columns", ",".join(COLUMNS), runs_as=Inherited())
    listing = await asyncio.to_thread(parse_listing, listed)
    held = {row.id for row in listing}
    # [LAW:no-ambient-temporal-coupling] each read after the listing waits on the one before, so a read that fails
    # leaves no lit of its own running after it, and is the read's one failure.
    return backlog_of(
        listing, await lookup(lit, project, {row.parent for row in listing if row.parent is not None} - held)
    )


async def _described(lit: Lit, project: Path) -> Described:
    backlog = await _backlog(lit, project)
    return Described.of(backlog, await read_words(lit, project, backlog.tickets.keys()))


async def lookup(lit: Lit, project: Path, ids: Collection[str]) -> Mapping[str, Listed]:
    """Each of `ids` lit keeps, as its listing writes it, whatever its state: closed, archived or deleted included. An
    id lit keeps no ticket of, it leaves out. Raises LitFailed when lit fails, and Rejected when what it said does not
    parse; made inside `tracked`, as every read of a backlog is."""
    return {
        row.id: row
        for row in parse_listing(
            await _listing(lit, project, "--ids", ids, *EVERY_STATE, "--columns", ",".join(COLUMNS))
        )
    }


async def read_words(lit: Lit, project: Path, ids: Collection[str]) -> Mapping[str, Words]:
    """The words of each of `ids`, by its id, whatever became of the ticket since it was listed. Raises LitFailed when
    lit fails, and Rejected when what it said does not parse or leaves out any of them; made inside `tracked`, as every
    read of a backlog is."""
    written = await _listing(lit, project, "--ids", ids, *EVERY_STATE, "--format", "yaml")
    # Off the loop: the yaml of the largest backlog here takes 20 ms to parse, which the voice pipeline would hear.
    words = await asyncio.to_thread(parse_words, written)
    if unwritten := set(ids) - words.keys():
        raise Rejected(f"lit wrote no words of {', '.join(sorted(unwritten))} when asked for each by its id")
    return words


async def read_done(lit: Lit, project: Path, backlog: Backlog, parents: Collection[str]) -> Mapping[str, int]:
    """How many children of each of `parents` lit closed and lists, none `backlog` holds among them: the work done
    beneath it. A closed child lit archived is put away and counts for none, as it counts for none of its epic's state.
    Raises LitFailed when lit fails, and Rejected when what it said does not parse, or names a parent it was not asked
    about; made inside `tracked`, as every read of a backlog is.

    [LAW:one-source-of-truth] the backlog's listing says which children are unfinished, so a child closed since it was
    listed is counted as the backlog holds it, open, and never as both.
    """
    listed = await _listing(lit, project, "--parent", parents, "--status", "closed", "--columns", ",".join(CLOSED))
    closed = [_cells(line, CLOSED) for line in _lines(listed)]
    if stray := {child["parent"] for child in closed} - set(parents):
        raise Rejected(
            f"lit listed closed children of {', '.join(sorted(stray))}, and was asked about {', '.join(sorted(parents))}"
        )
    done = Counter(child["parent"] for child in closed if child["id"] not in backlog.tickets)
    return {parent: done[parent] for parent in parents}


def ticket_id(named: str) -> str:
    """[LAW:single-enforcer] `named` as the id of one ticket, checked where an id comes from outside lit's own listings,
    which hold no other: lit is asked for tickets by a comma-separated list of ids, so one is never empty and holds no
    comma. Raises Rejected naming why it is no id."""
    if not named or "," in named:
        raise Rejected(f"{named!r} is no ticket id: an id is never empty and holds no comma")
    return named


async def _listing(lit: Lit, project: Path, chosen: str, ids: Collection[str], *shape: str) -> bytes:
    """What lit's listing writes, as `shape` asks, of the tickets `chosen` (`--ids` or `--parent`) names by `ids`, each
    one of lit's own or parsed by `ticket_id`; raises LitFailed when lit fails."""
    # [LAW:dataflow-not-control-flow] exception: lit refuses a list with no ids in it, so a listing of none is not asked of lit.
    if not ids:
        return b""
    return await _lit(lit, project, "ls", chosen, ",".join(sorted(ids)), *shape, runs_as=Inherited())


async def tracked[T](project: Path, reading: Awaitable[T]) -> T | Untracked:
    """What `reading` read of lit in `project`, or that lit holds no backlog there, whichever of its lit runs found so: no
    workspace, or the directory gone. Raises LitFailed when lit fails otherwise.

    [LAW:single-enforcer] the one place a read's failure is told from there being nothing there to read: every read of
    a backlog is made inside it, the backlog tools' whole answers included.
    """
    try:
        return await reading
    except LitFailed as failed:
        match failed.failure:
            case ProjectGone():
                return Untracked(project, gone=True)
            case Reasoned(reason=reason) if reason in NO_WORKSPACE:
                return Untracked(project)
            case _:
                raise


@dataclass(frozen=True)
class Workspace:
    """Everything lit keeps for one project, as its export writes it: every ticket it keeps, and what was said on each,
    for the readers of what no listing holds: comments, and when and into what a ticket was closed."""

    # Every ticket lit keeps that it has not archived, closed ones included, in rank order.
    unarchived: Mapping[str, Issue]
    # Every ticket lit keeps, in rank order: an archived ticket still says what it said, and what it was closed into.
    kept: Mapping[str, Issue]
    # What was said on each ticket in the export, a deleted one's included, oldest first.
    comments: Mapping[str, tuple[Comment, ...]]


async def read_workspace(lit: Lit, project: Path) -> Workspace | Untracked:
    """The workspace `lit` keeps for `project`, or that it has none; raises LitFailed when lit cannot say, and Rejected
    when what it said does not parse. It is the whole export, so it costs everything the workspace ever held.

    [LAW:escape-local-minima] exception: lit writes what was said on a ticket, and when and into what it was closed, in
    structure only in its export, so its readers fail past the bytes hands reads of lit; kept until lit has a read of
    them by id (promptctl-warnings-tow5.2cq, then promptctl-warnings-tow5.f84).
    """
    return await tracked(project, _workspace(lit, project))


async def _workspace(lit: Lit, project: Path) -> Workspace:
    exported = await _lit(lit, project, "export", runs_as=Inherited())
    # Off the loop: the largest export takes tens of milliseconds to parse, which the voice pipeline would hear.
    return await asyncio.to_thread(parse_export, exported)


async def rank(lit: Lit, project: Path, move: Move, runs_as: Signer) -> str:
    """Have lit in `project` make `move` in the environment it runs in for `runs_as`, unsigned, and what lit said of what
    it ranked; raises LitFailed when it fails. lit records no one for a rank, and takes no `--by` for it.

    lit's words are the one account of a rank it made otherwise than asked: it says it ranked the parent instead.
    """
    return await _said(lit, project, "rank", move.ticket, f"--{move.place.side}", move.place.target, runs_as=runs_as)


async def make_epic(lit: Lit, project: Path, new: NewEpic, by: Signer) -> str:
    """Have lit in `project` make `new`, at the bottom of its frame, signed `by`, and what lit said; raises LitFailed when it fails. It is found after by its frame, title, and topic, as every level's epic is (`Backlog.level_epics`)."""
    return await _signed(
        lit,
        project,
        "new",
        "--type",
        "epic",
        "--topic",
        new.topic,
        "--title",
        new.title,
        *(() if new.parent is None else ("--parent", new.parent)),
        by=by,
    )


async def adopt(lit: Lit, project: Path, ticket: str, epic: str, by: Signer) -> str:
    """Have lit in `project` move `ticket` inside `epic`, keeping its id, signed `by`, and what lit said; raises LitFailed when it fails."""
    return await _signed(lit, project, "parent", "set", "--child", ticket, "--parent", epic, by=by)


async def file_ticket(
    lit: Lit, project: Path, epic: str, topic: str, title: str, description: str, label: str, by: Signer
) -> str:
    """Have lit in `project` file a bug under `epic`, at the top of it, carrying `label`, signed `by`; the id of the
    ticket it filed, the first word lit says. Raises LitFailed when it fails, or says no id."""
    filed = await _signed(
        lit,
        project,
        "new",
        "--type",
        "bug",
        "--parent",
        epic,
        "--topic",
        topic,
        "--title",
        title,
        "--labels",
        label,
        "--top",
        "--description",
        description,
        by=by,
    )
    said = filed.split()
    if not said:
        raise LitFailed(f"lit new in {project} exited 0 and said no ticket's id", NoTicketId())
    return said[0]


async def comment(lit: Lit, project: Path, ticket: str, body: str, by: Signer) -> str:
    """Have lit in `project` add a comment to `ticket`, signed `by`, and what lit said; raises LitFailed when it fails."""
    return await _signed(lit, project, "comment", "add", ticket, "--body", body, by=by)


async def _signed(lit: Lit, project: Path, *arguments: str, by: Signer) -> str:
    """What lit said, as `_said`, of a write it records as `by`'s: signed with `by`'s name, in their environment."""
    return await _said(lit, project, *arguments, *by.signature, runs_as=by)


async def _said(lit: Lit, project: Path, *arguments: str, runs_as: Signer) -> str:
    """What lit run as `_lit` runs it said, as text: a write's own account of what it wrote."""
    return (await _lit(lit, project, *arguments, runs_as=runs_as)).decode(errors="replace").strip()


async def _lit(lit: Lit, project: Path, *arguments: str, runs_as: Signer) -> bytes:
    """What `lit` run in `project` with `arguments`, in the environment it runs in for `runs_as`, wrote out; raises
    LitFailed when it never ran, did not answer, exited non-zero, or failed once it was running.

    [LAW:single-enforcer] the one place hands runs lit, under one bound, and reads its failure.
    """
    command = f"lit {arguments[0]}"
    # lit runs as the span of its own `child.run` event, inside the work it is run for (links docs/events.md,
    # TRACEPARENT): its line in its events file, which holds a refusal's reason, names that span as its parent.
    traced = child.Traced(runs_as.runs_in(lit.environment), wide.begun(lit.children.clock))
    ran = await lit.children.run("lit", *arguments, limit=LIT_TIMEOUT_SECONDS, cwd=project, env=traced)
    match ran:
        case child.Ran(ending=waitstatus.Exited(code=0), out=out):
            return out.data
        case child.Ran(ending=waitstatus.Exited()):
            # Off the loop: the events file grows to 8 MiB before lit rotates it.
            match await asyncio.to_thread(_recorded, traced.began.span, events_file(traced.environment, project)):
                case Reasoned(reason=reason) as reasoned:
                    raise LitFailed(f"{command} in {project} {child.said(ran)} ({reason})", reasoned)
                case Unexplained(why=why) as unexplained:
                    raise LitFailed(f"{command} in {project} {child.said(ran)}; {why}", unexplained)
        case child.Ran() | child.Unreaped() | child.Lost():
            raise LitFailed(f"{command} in {project} {child.said(ran)}", Unexited())
        case child.NeverStarted(error=error):
            # The start names the path it could not use: the project directory as given, where the chdir failed, not lit.
            if error.errno == errno.ENOENT and str(error.filename) == str(project):
                raise LitFailed(f"{project} no longer exists", ProjectGone()) from error
            raise LitFailed(f"lit could not be started in {project}: {error}", Unlaunched()) from error


def events_file(environment: Mapping[str, str], cwd: Path) -> Path | Unexplained:
    """lit's events file for a run in `cwd` in `environment`, where lit keeps it (links internal/config/config.go
    StateDir): under a non-empty XDG_STATE_HOME, else under a non-empty HOME's .local/state, each taken from the
    directory lit runs in where it is relative. With neither, lit keeps no line, and says so on its stderr.

    [LAW:one-source-of-truth] hands' one copy of lit's rule, which the fakes of lit write by too, and the contract in
    tests/litcontract.py holds to lit."""
    match environment.get("XDG_STATE_HOME", ""), environment.get("HOME", ""):
        case "", "":
            return Unexplained("lit had no XDG_STATE_HOME or HOME to keep its events line under")
        case "", str(home):
            state = cwd / home / ".local" / "state"
        case str(xdg), _:
            state = cwd / xdg
    return state / "links-issue-tracker" / "events.jsonl"


def rotated(events: Path) -> Path:
    """Where lit moves its events file past 8 MiB (links docs/events.md), so a run's line may be found there since."""
    return events.with_name(f"{events.name}.1")


def _recorded(span: Span, events: Path | Unexplained) -> Reasoned | Unexplained:
    """The reason lit recorded for its run as `span`, on that run's line of its events file, or why hands has none.

    lit rotates the file to `.1` past 8 MiB, which a run since may have done, so both are searched, the newest line
    first, and a file that cannot be read stops no search of the other. A worker lit spawns has a line in the trace
    too, under the run's own span, so the run's line is the one whose parent is `span`. A line that does not parse,
    or whose fields are not lit's, cannot be shown to be the run's, so it is passed over, and counted.
    """
    if isinstance(events, Unexplained):
        return events
    looked: list[str] = []
    for path in (events, rotated(events)):
        torn = 0
        try:
            for line in newest_first(path):
                if span.span_id not in line:
                    continue
                try:
                    event = Payload.parse(line.encode())
                    run_s = (event.optional_text("trace_id"), event.optional_text("parent_span_id")) == (
                        span.trace_id,
                        span.span_id,
                    )
                    reason = event.optional_text("reason") if run_s else None
                except Rejected:
                    torn += 1
                    continue
                if run_s:
                    return (
                        Reasoned(reason)
                        if reason
                        else Unexplained(f"lit's line for {span.traceparent} in {path} names no reason")
                    )
        except OSError as error:
            looked.append(f"{path} could not be read: {error}")
            continue
        looked.append(f"{path} holds no line for it" + (f", past {torn} it could not read as lit's" if torn else ""))
    return Unexplained(f"lit wrote no line hands could read for {span.traceparent}: {'; '.join(looked)}")


def parse_export(raw: bytes) -> Workspace:
    """`lit export`'s JSON, parsed once [LAW:parse-dont-validate]: each ticket lit keeps, and what was said on it."""
    export = Payload.parse(raw)
    if (version := export.integer("version")) not in EXPORT_VERSIONS:
        raise Rejected(
            f"lit export is version {version}, and hands reads versions {', '.join(map(str, EXPORT_VERSIONS))}"
        )
    every = [Payload.of(entry, "an issue") for entry in export.items("issues")]
    labels: dict[str, frozenset[str]] = {}
    for label in (Payload.of(entry, "a label") for entry in export.items("labels")):
        labels[label.text("issue_id")] = labels.get(label.text("issue_id"), frozenset()) | {label.text("name")}
    issues = sorted(
        (issue for issue in every if issue.optional_text("deleted_at") is None), key=lambda issue: issue.text("rank")
    )
    kept = {issue.text("id"): _issue(issue, labels.get(issue.text("id"), frozenset())) for issue in issues}
    unarchived = {
        issue.text("id"): kept[issue.text("id")] for issue in issues if issue.optional_text("archived_at") is None
    }
    comments: dict[str, tuple[Comment, ...]] = {}
    said = (Payload.of(entry, "a comment") for entry in export.items("comments"))
    # [LAW:parse-dont-validate] in the order said, by time: lit writes a time's fraction of a second with its trailing
    # zeros dropped, so the text of two times in one second sorts unlike the times.
    for comment, on in sorted(
        (
            (Comment(entry.text("created_by"), _time(entry, "created_at"), entry.text("body")), entry.text("issue_id"))
            for entry in said
        ),
        key=lambda pair: pair[0].at,
    ):
        comments[on] = (*comments.get(on, ()), comment)
    return Workspace(unarchived, kept, comments)


def _issue(issue: Payload, labels: frozenset[str]) -> Issue:
    status = _status(issue.optional_text("status"))
    return Issue(
        issue.text("id"),
        issue.text("title"),
        issue.text("description"),
        issue.text("issue_type"),
        issue.text("topic"),
        status,
        labels,
        issue.optional_text("redirect_target"),
        _closed_at(issue) if status == "closed" else None,
    )


def _closed_at(issue: Payload) -> datetime:
    """When lit closed a closed ticket, which lit exports for every one."""
    return _time(issue, "closed_at")


def _time(exported: Payload, field: str) -> datetime:
    """[LAW:parse-dont-validate] the time lit exported as `field`; raises Rejected where it is none."""
    try:
        return datetime.fromisoformat(exported.text(field))
    except ValueError as error:
        raise Rejected(f"{field} should be a time: {error}") from None


def _status(status: str | None) -> Status | None:
    if status is None:
        return None
    parsed: Status = one_of(status, STATUSES, "a ticket's status is one of")
    return parsed
