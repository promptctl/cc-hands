"""The brain's context, kept from the proxy: old tool results sent as a line, and compaction steered to what a voice
session needs.

Each line is asked as a side question once the turn its result came in has ended, a /btw forked from the brain's newest
main turn (`hands.brain.asides`): never typed into the brain, whose input is the user's. A line is used from the first
main turn whose batch takes its result, and on every request after that shares the brain's history: a fork of the
brain's and its compaction too, so each of them shares the main turn's cached prefix.
"""

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, replace
from typing import Protocol

from loguru import logger

from hands.brain.asides import AsideFailed, TimeLimit
from hands.clock import Clock
from hands.core.context import Result, aged, key, line, question, results
from hands.core.summaries import Digest
from hands.core.wire import (
    COMPACTION_OPENING,
    Change,
    Compaction,
    Exchanged,
    Fork,
    MainTurn,
    Observed,
    Reached,
    Route,
    Send,
    Sent,
    Steer,
    Stub,
    Synthesize,
    Synthetic,
    Written,
    tool_answers,
)
from hands.sessions.audit import Record
from hands.sessions.proxy import Listener
from hands.sessions.wide import annotate, begun, count, unit

# Turns a result goes whole before it goes as a line, and how many turns' results go at once.
EVERY = 5
# How long the summary an old result goes as is waited on, from its turn, however long it waited for it: one reply,
# with thinking. Nothing waits on a line but the batch it is for.
LINE_TIME = TimeLimit(120.0)

# What the brain's compaction is asked for instead of Claude Code's summary of a coding session. The first paragraph
# keeps the form Claude Code reads the summary back in (services/compact/prompt.ts): text only, an <analysis> block,
# then a <summary> block. Claude Code's own closing reminder, and any instructions it was given, follow it.
VOICE_COMPACTION = f"""{COMPACTION_OPENING}

- Do NOT use Read, Bash, Grep, Glob, Skill, or ANY other tool.
- You already have all the context you need in the conversation above.
- Tool calls will be REJECTED and will waste your only turn — you will fail the task.
- Your entire response must be plain text: an <analysis> block followed by a <summary> block.

You are the voice between a person and the Claude Code sessions they run. This summary replaces the conversation so
far, and you will go on talking with them from it alone. In <analysis>, go through the conversation in order and note
what matters below. Then write <summary> with these sections, in plain sentences:

1. Sessions: each session by its name, what it is working on, and how it last stood.
2. In flight: anything being drafted with the person — a message to a session, a ticket, a prompt — word for word as it
   now stands, and what it is waiting on.
3. Decisions: what the person decided or asked for, and whether each is done.
4. Promised: what you told the person you would do and have not done yet.

Leave out what tools returned that is already said above, and anything the person would not ask about again."""


class Store(Protocol):
    def known(self, digest: Digest) -> str | None: ...

    def keep(self, said: Mapping[Digest, str]) -> None: ...


@dataclass(frozen=True)
class _SummaryRequest:
    call: str
    tool: str
    digest: Digest
    prompt: str


class Keeper:
    """The changes hands makes to the brain's history on the way out, and the side questions that make them possible."""

    def __init__(
        self, clock: Clock, ask: Callable[[str], Awaitable[str]], store: Store, every: int, record: Record
    ) -> None:
        self._clock = clock
        # What answers a side question.
        self._ask = ask
        self._store = store
        self._every = every
        self._record = record
        # [LAW:one-source-of-truth] what each old result goes as, decided once, when its batch is reached: its line, or
        # None when no summary had been said of it by then. Never revisited, so the history stays byte-identical
        # between batches whatever the store learns later.
        self._decided: dict[str, str | None] = {}
        # [LAW:carrying-cost] A summary holds its excerpt and key while waiting. The original result belongs to the request.
        self._pending: dict[str, _SummaryRequest] = {}
        # Every call whose result has been heard, so each is looked up in the store once.
        self._heard: set[str] = set()
        self._asking: asyncio.Queue[_SummaryRequest] = asyncio.Queue()

    def changes(self, sent: Sent) -> tuple[Change, ...]:
        """What a request of the brain's goes with: its old results as lines, and a compaction its steered prompt. Every
        request it is asked of is the brain's (Kept), of whichever conversation the brain is in: a call's id is its own
        across them, so a /resume back stubs what it stubbed before."""
        match sent.kind:
            case MainTurn():
                # [LAW:single-enforcer] only the brain's own loop moves the boundary: a fork carries its question as one
                # more prompt, and counting it would stub a batch early and break the prefix it shares.
                self._decide(aged(sent.body, self._every))
                return self._stubs(sent.body)
            case Fork():
                return self._stubs(sent.body)
            case Compaction():
                return (*self._stubs(sent.body), Steer(VOICE_COMPACTION))
            case _:
                return ()

    def hear(self, observed: Observed) -> None:
        match observed:
            case Sent(kind=MainTurn(), body=body):
                fresh = [result for result in results(body) if result.call not in self._heard]
                self._heard.update(result.call for result in fresh)
                for result in fresh:
                    digest = key(result)
                    if self._store.known(digest) is None:
                        self._pending[result.call] = _SummaryRequest(result.call, result.tool, digest, question(result))
            # A turn a move cut off leaves its results still pending a summary, to be asked for as the next main turn ends, in the conversation
            # the brain moved to.
            case Exchanged(kind=MainTurn(), reply=Synthetic()):
                self._turn_ended()
            case Exchanged(kind=MainTurn(), reply=Reached(body=Written(message=message))) if (
                message.stop_reason != "tool_use"
            ):
                self._turn_ended()
            case _:
                pass

    async def keep_asking(self) -> None:
        """Asks for a summary for each pending result as its turn ends, one at a time, for as long as the brain runs."""
        while True:
            queued = await self._asking.get()
            try:
                said = await self._ask(queued.prompt)
            except AsideFailed as error:
                # [LAW:no-silent-failure] the result goes whole once its batch is reached, and this says why.
                logger.error(f"no summary for {queued.tool} call {queued.call}: {error}")
                continue
            # One line, however the model broke it.
            self._store.keep({queued.digest: " ".join(said.split())})

    def _turn_ended(self) -> None:
        for request in self._pending.values():
            self._asking.put_nowait(request)
        self._pending.clear()

    def _decide(self, old: tuple[Result, ...]) -> None:
        fresh = [result for result in old if result.call not in self._decided]
        if fresh:
            # [LAW:nothing-unseen] a batch reached is one unit of work, its lookups in the store included: the calls whose
            # results go as a line from now on, and those that go whole because no summary had been said of them by then.
            with unit("context.stubbing", self._record, begun(self._clock), ("stubbed", "whole")):
                for result in fresh:
                    said = self._store.known(key(result))
                    self._decided[result.call] = None if said is None else line(result, said)
                stubbed = tuple(result.call for result in fresh if self._decided[result.call] is not None)
                whole = tuple(result.call for result in fresh if self._decided[result.call] is None)
                annotate(stubbed=stubbed, whole=whole)
                count(stubbed=len(stubbed), whole=len(whole))

    def _stubs(self, body: object) -> tuple[Change, ...]:
        return tuple(
            Stub(answer.call, said)
            for answer in tool_answers(body)
            if (said := self._decided.get(answer.call)) is not None
        )


class Hearing(Protocol):
    def hear(self, observed: Observed) -> None: ...


class Asking(Hearing, Protocol):
    """What answers hands' side questions, as the wire sees it: a question's own request is its part."""

    def own(self, sent: Sent) -> Send | None: ...


class Kept:
    """The brain's listener on the wire: the stage's route, or a side question's for its own request, with the keeper's
    changes made before the route's own, and each exchange heard too by whatever else reads it: the brain, and what
    answers hands' side questions.

    Every exchange on the proxy is taken as the brain's, whatever session it names, as a /clear or a /resume moves it:
    only the brain reaches the API through it."""

    def __init__(self, stage: Listener, keeper: Keeper, asides: Asking, *others: Hearing) -> None:
        self._stage = stage
        self._keeper = keeper
        self._asides = asides
        self._readers = (stage, keeper, *others, asides)

    def route(self, sent: Sent) -> Route:
        # The keeper's first: a history it cannot read fails the whole route before the stage has counted the request.
        kept = self._keeper.changes(sent)
        # [LAW:single-enforcer] a side question's own request is routed by the question alone: the stage's routes are for
        # what Claude Code sends, and never made for it.
        match self._asides.own(sent) or self._stage.route(sent):
            # [LAW:one-source-of-truth] the Send as it was routed, every field carried, with the keeper's changes first.
            case Send() as send:
                return replace(send, changes=(*kept, *send.changes))
            case Synthesize() as synthetic:
                return synthetic

    def hear(self, observed: Observed) -> None:
        for reader in self._readers:
            reader.hear(observed)
