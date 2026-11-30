"""The one task that says what the summary store is asked for, off the voice path: backlogs and finished turns of sessions.

A backlog pass reads the backlog fresh, finds what has no summary under its current content, and asks the
summariser for those, a batch at a time, leaves before the parents that are keyed by their summaries. A turns pass
asks for the turns a reading of a session found without a summary. Every pass is one unit of work, and its event says what it
found, asked, said, and failed on.
"""

import itertools
from collections.abc import Collection, Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from hands.clock import Clock
from hands.core.summaries import Due, Thing, answered, page
from hands.sessions.audit import Record
from hands.sessions.backlog import BACKLOG, Lit, LitFailed, Untracked, read_described
from hands.sessions.payload import Rejected
from hands.sessions.wide import Fact, WideEvent, annotate, begun, count, fail, unit
from hands.voice.summaries import Backlog, SummaryStore, Turns
from hands.voice.summary import Summariser, SummaryFailed

# How many things one summariser call is asked for: a few calls for a whole backlog, each reply short enough to finish.
BATCH = 20

# How much of one thing's text the summariser is shown. A ticket's median is 1.3 KB; the long tail is design notes
# whose first pages say what the ticket is.
TEXT_LIMIT = 4000

# The time a slim Claude Code takes to write BATCH lines of about thirty words each.
SUMMARIES_TIMEOUT_SECONDS = 180.0


async def keep_summarising(clock: Clock, store: SummaryStore, summarise: Summariser, record: Record, lit: Lit) -> None:
    """Say each wanted backlog and each session's wanted turns, one at a time, until cancelled."""
    while True:
        match await store.wanted():
            case Backlog(project=project):
                await summarise_backlog(clock, lit, project, store, summarise, record)
            case Turns() as turns:
                await summarise_turns(clock, turns, store, summarise, record)


@dataclass
class _Missed:
    """What one pass's replies gave no summary for, and what each call that failed raised."""

    left_out: list[str] = field(default_factory=list[str])
    errors: list[str] = field(default_factory=list[str])


# What every pass counts of the calls it makes, after the counts of its own.
CALL_COUNTS = ("said", "calls", "failed_calls", "stray")
# [LAW:one-source-of-truth] the name a backlog pass's event goes by, which the terminal layer tells it by.
BACKLOG_PASS = "summary.backlog"
# What a backlog pass counts of its work items alone, the tickets and epics, leaving out the backlog's own summary.
ITEM_COUNTS = ("items", "items_said", "items_known", "items_missing")
# Where the backlog's own summary stands once a pass ends.
Overview = Literal["said", "known", "missing", "none"]


@contextmanager
def _pass(clock: Clock, event: str, record: Record, counts: tuple[str, ...], **facts: Fact) -> Generator[_Missed]:
    """Run the body as one pass, a unit of work whose event carries what its replies left out and its calls raised,
    written as the body ends however it ends, so a pass cut short still says what it had."""
    with unit(event, record, begun(clock), (*counts, *CALL_COUNTS)):
        annotate(**facts)
        missed = _Missed()
        try:
            yield missed
        finally:
            annotate(left_out=tuple(missed.left_out), errors=tuple(missed.errors))


async def _say(
    due: Sequence[Due], store: SummaryStore, summarise: Summariser, missed: _Missed, batch: int
) -> list[str]:
    """Ask the summariser for a summary for each of `due`, a batch at a time, keep what comes back, and say which."""
    said: list[str] = []
    for asked in itertools.batched(due, batch):
        count(calls=1)
        try:
            reply = await summarise(page(asked, TEXT_LIMIT))
        except SummaryFailed as error:
            count(failed_calls=1)
            missed.errors.append(f"{type(error).__name__}: {error}")
            # [LAW:no-silent-failure] a call that failed fails its pass, so the pass is read as an error; the pass goes on
            # to its other batches.
            fail(f"the summariser failed on {len(asked)} things: {type(error).__name__}: {error}")
            continue
        answer = answered(reply, asked)
        store.keep(answer.said)
        said.extend(asking.id for asking in asked if asking.digest in answer.said)
        count(said=len(answer.said), stray=len(answer.stray))
        missed.left_out.extend(answer.missing)
    return said


async def summarise_turns(
    clock: Clock, turns: Turns, store: SummaryStore, summarise: Summariser, record: Record, batch: int = BATCH
) -> None:
    """Make a summary for each turn asked for, as one unit of work."""
    # [LAW:nothing-unseen] `known` is what was said since the turns were queued, `asked` what this pass asked for; a
    # pass that found everything said is one of zeros.
    with _pass(clock, "summary.turns", record, ("known", "asked"), session=turns.session) as missed:
        # A turn is let go of as it is taken, so a read while it is being said queues it again: this pass runs after
        # both, and asks only for what still has no summary.
        missing = [due for due in turns.due if store.known(due.digest) is None]
        count(known=len(turns.due) - len(missing), asked=len(missing))
        await _say(missing, store, summarise, missed, batch)


async def summarise_backlog(
    clock: Clock,
    lit: Lit,
    project: Path,
    store: SummaryStore,
    summarise: Summariser,
    record: Record,
    batch: int = BATCH,
) -> None:
    """Make every summary the backlog `lit` holds for `project` is missing under its current content, as
    one unit of work."""
    # [LAW:nothing-unseen] `missing` is what is still without a summary when the pass ends: what the summariser failed
    # on or left out, and the parents above them. `left_out` names what a reply gave no summary for, and `stray`
    # counts the reply lines that named nothing asked, so a model that skips items reads apart from one whose calls
    # failed. The `items` counts are the same of the work items alone, the tickets and epics, and `overview` is the
    # backlog's own summary: what the terminal is told of the pass.
    with _pass(
        clock, BACKLOG_PASS, record, ("things", "known", "missing", "rounds", *ITEM_COUNTS), project=project
    ) as missed:
        try:
            backlog = await read_described(lit, project)
        except (LitFailed, Rejected) as error:
            # [LAW:no-silent-failure] a project hands cannot read fails its pass, saying why.
            fail(f"cannot read the backlog, so none of it is summarised: {error}")
            return
        # [LAW:nothing-unseen] a directory lit has no workspace in, or one removed (a worktree cleaned up), has nothing to
        # say, and its event says that is why.
        match backlog:
            case Untracked(gone=gone):
                annotate(tracked=False, gone=gone)
                return
            case _:
                annotate(tracked=True, gone=False)
        thing = backlog.thing()
        first = store.reckon(thing)
        count(things=len(first.said) + len(first.due) + first.waiting, known=len(first.said))
        reckoning = first
        made: list[str] = []
        # A round says what is due; the parents it unblocks are due in the next. A round that says nothing ends the
        # pass, since another would ask the same again.
        while reckoning.due:
            count(rounds=1)
            said = await _say(reckoning.due, store, summarise, missed, batch)
            if not said:
                break
            made.extend(said)
            reckoning = store.reckon(thing)
        count(missing=len(reckoning.due) + reckoning.waiting)
        items = _work_items(thing)
        said_items = items & reckoning.said.keys()
        count(
            items=len(items),
            items_said=len(items & set(made)),
            items_known=len(said_items - set(made)),
            items_missing=len(items - said_items),
        )
        annotate(overview=_overview(items, made, reckoning.said.keys()))


def _work_items(backlog: Thing) -> frozenset[str]:
    """The ids of the tickets and epics in a backlog, at every depth: the backlog's own summary is no work item."""
    return frozenset(id for part in backlog.parts for id in (part.id, *_work_items(part)))


def _overview(items: frozenset[str], made: Sequence[str], said: Collection[str]) -> Overview:
    """Where the backlog's own summary stands after a pass: made by it, kept from before, still missing, or none at all,
    for a backlog with nothing in it."""
    if not items:
        return "none"
    if BACKLOG in made:
        return "said"
    return "known" if BACKLOG in said else "missing"


def told(event: WideEvent) -> str:
    """The terminal's line for a pass that finished counting a tracked backlog, the one shape whose event says where its
    overview stands, read off its event alone: the work items its replies
    summarised, and the backlog's overview if they did; those with a summary it did not make; and what is still missing one.
    A pass that had nothing to ask says the backlog was already fully summarised."""
    project, counts, overview = event.facts["project"], event.counts, event.facts["overview"]
    if not counts["rounds"]:
        return f"the backlog of {project} is already fully summarised: {_work(counts['items_known'])}"
    missing = [
        *([_work(counts["items_missing"])] if counts["items_missing"] else []),
        *(["the backlog's overview"] if overview == "missing" else []),
    ]
    return "".join(
        (
            f"summarised {_work(counts['items_said'])}",
            " and the backlog's overview" if overview == "said" else "",
            f" for {project}",
            f", {counts['items_known']} already were" if counts["items_known"] else "",
            f"; {' and '.join(missing)} still missing a summary" if missing else "",
        )
    )


def _work(items: int) -> str:
    return f"{items} work item" if items == 1 else f"{items} work items"
