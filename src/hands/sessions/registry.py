"""The one owner of the session registry."""

import asyncio
from asyncio import wait
from collections import Counter
from collections.abc import Awaitable, Callable, Coroutine, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import Literal, get_args

from loguru import logger

from hands.clock import Clock, stamp
from hands.core import drafts, keyboard
from hands.core.drafts import DraftOutcome, DraftRequest
from hands.core.effects import (
    AfterEnd,
    Audit,
    AuditRecord,
    Compare,
    Decision,
    DraftTyping,
    Effect,
    Heard,
    Holding,
    HoldingBehind,
    HookReply,
    Input,
    MaybeTyped,
    Narrate,
    NoneBehind,
    NotTyped,
    Overtaken,
    Progress,
    QueuedBehind,
    Reply,
    Repository,
    Resumed,
    SessionGone,
    Snapshot,
    Story,
    Submission,
    Submitted,
    Summarise,
    Tell,
    Text,
    Type,
    Typed,
    Unbaselined,
    Unfiled,
    Unmatched,
    Unregistered,
    Unsettled,
    Withdraw,
)
from hands.core.events import (
    Abandoned,
    Dequeued,
    Died,
    Ended,
    Event,
    Joined,
    MovedOn,
    PermissionRequested,
    Removed,
    Stopped,
    Tick,
    ToolFinished,
    Unqueuing,
)
from hands.core.keyboard import KeyboardOutcome, KeyboardRequest
from hands.core.permissions import Answer, Answered, Delivery, NotWaiting, Outcome, Undelivered, answer
from hands.core.reach import SessionEnded
from hands.core.reducer import reduce
from hands.core.session import (
    Gone,
    Instant,
    Known,
    Membership,
    PendingDraft,
    PromptId,
    Registry,
    RequestId,
    Session,
    SessionId,
    followed,
    status_stamp,
)
from hands.core.status import Stamp
from hands.core.tmux import Keyboard, NotInTmux, Pane, PaneUnread
from hands.sessions import wide
from hands.sessions.audit import QueueSubmission, Record, Typing, TypingConfirmed, TypingFailed, TypingUnconfirmed
from hands.sessions.codex import Conversations, OpenChat, is_chat
from hands.sessions.delta import Changes, NoChanges
from hands.sessions.hostaction import Action, SendPrompt
from hands.sessions.hostaction import Outcome as ActionOutcome
from hands.sessions.hostaction import apply as apply_directed
from hands.sessions.names import Decided, Unnamed
from hands.sessions.overlays import Watches
from hands.sessions.terminals import PreparePrompt, SubmitPrompt, Unconfirmed, Untyped
from hands.sessions.transcript import NameRead
from hands.sessions.wide import Begun, annotate, begun, continuing, count, here, since, unit

# How late a settled burst of a session's progress can be heard: the period `Sessions.keep_time` is run at.
TICK_SECONDS = 1.0

# How a Stop's hook ended: decided inside the hold, let go at it with Claude Code going on undecided, or released
# undecided by shutdown, with nothing left to go on to.
StopHeld = Literal["decided", "let go", "released"]

# Every kind of effect the core decides, each counted on the event of what called for it, 0 for one it did not.
EFFECT_KINDS = tuple(kind.__name__ for kind in get_args(Effect))


@dataclass(frozen=True)
class _SessionName:
    membership: Membership
    generation: int
    read: NameRead


@dataclass(frozen=True)
class Performed:
    """An effect an applied event called for and how its performing went: "ok"; "failed", with why; "cancelled" partway;
    or "not performed", because one of its session's effects decided before it failed first, or the daemon stopped
    before its turn. `duration_ms` is how long it took, None for one never begun."""

    effect: Effect
    outcome: wide.Outcome | Literal["not performed"]
    duration_ms: float | None
    error: str | None


def _refusal(reason: str) -> SubmitPrompt:
    async def refused() -> None:
        raise Untyped(reason)

    return refused


async def unread(pids: Sequence[int]) -> list[Keyboard]:
    """No pane read for any of `pids`: what a Sessions told of no tmux answers."""
    return [PaneUnread("this daemon reads no tmux panes")] * len(pids)


async def untyped(typed: Type[Input]) -> None:
    """Nothing typed into `typed`'s session: what a Sessions told of no terminals answers."""
    raise Untyped(f"this daemon types into no session, so nothing was typed into {typed.session}")


@dataclass(frozen=True)
class Listing[S: Known]:
    session: S
    name: str | None  # the session's name as it stands (Names.current), absent until it has one


# [LAW:single-enforcer] how long a Stop is waited on for the transcript to say whose Stop it is: past the second the
# reducer waits for that record (UNTOLD), and a tail read after it. Past this the Stop tells its turn once decided.
STOP_HOLD_SECONDS = 1.5

# The names of a registry whose sessions hands decides none for: each is listed by the name Claude Code holds.
NONE_DECIDED: Decided = Unnamed()


class Sessions:
    """Applies events, draft and keyboard requests, and answers to waiting sessions through the core, performs their effects, and answers who is running."""

    def __init__(
        self,
        clock: Clock,
        record: Record,
        *,
        typist: Callable[[Type[Input]], Awaitable[None]],
        keyboards: Callable[[Sequence[int]], Awaitable[list[Keyboard]]],
        desktop: Conversations | None = None,
        prepare_prompt: PreparePrompt | None = None,
        changes: Changes | None = None,
        stop_hold: float = STOP_HOLD_SECONDS,
        names: Decided = NONE_DECIDED,
        story_sink: Callable[[Story], None] | None = None,
        heard_sink: Callable[[Heard], None] | None = None,
        submitted_sink: Callable[[Submitted], None] = lambda _submitted: None,
        changed: Callable[[], None] = lambda: None,
    ) -> None:
        # [LAW:no-shared-mutable-globals] the registry is replaced only here, one event or request at a time.
        self._registry = Registry(sessions={}, drafts={})
        # [LAW:effects-at-boundaries] the one clock: hooks, answers, and ticks are all stamped from it, and its wall clock
        # is the one Claude Code stamps its statuses and records with [LAW:one-source-of-truth]: a Stop is heard on it and
        # a transcript read through on it, and the two are compared.
        self.desktop = desktop
        self._clock = clock
        self._stop_hold = stop_hold
        # [LAW:single-enforcer] every event and every effect passes through here, so here is where each becomes a wide event.
        self._record = record
        # What a turn did to the repository it ran in. A daemon given none tells every turn by its steps alone.
        self._changes = changes or NoChanges()
        # What types a Type into its session, or raises Untyped: `untyped`, for a registry that types into none.
        self._typist = typist
        self._prepare_prompt = prepare_prompt
        # [LAW:no-ambient-temporal-coupling] Own a pane's draft dispatch through its outcome, including capture and receipt.
        self._sending_drafts: set[tuple[Path, str]] = set()
        # The tmux pane whose keys reach each of a list of processes, which a session's writer is chosen by: `unread`, for
        # a registry that reads none, so nothing it is not told to type into is typed into.
        self._keyboards = keyboards
        # The names hands decided and has not yet given, which every listing names its session by. A daemon given none
        # has decided none.
        self._names = names
        # The last title observation for each membership, brought by the Reader.
        self._titles: dict[SessionId, _SessionName] = {}
        self._read_title: Callable[[SessionId], Awaitable[None]] | None = None
        # A blocking hook's connection waits on its future; only a Reply effect resolves one, until shutdown lets them all go.
        self._waiting: dict[RequestId, asyncio.Future[HookReply]] = {}
        # A spooled hook has a separate writer between deciding a reply and handing it to Claude.
        self._deliveries: dict[RequestId, asyncio.Future[bool]] = {}
        self._released = False
        self._stops_released = False
        # Stop responses outlive a reducer Reply when their caller also needs an ordered drain.
        self._stop_releases: dict[RequestId, Callable[[], None]] = {}
        self._heard: asyncio.Queue[Heard] = asyncio.Queue()
        # Apart from what is heard: a summary takes seconds of model time, which must not hold up a permission request.
        self.watches = Watches()
        self._completed: dict[SessionId, Summarise] = {}
        self._story: asyncio.Queue[Story] = asyncio.Queue()
        # [LAW:effects-at-boundaries] where each is handed as it is performed, in the order its session's effects were
        # decided: by default onto the queues `story` and `heard` read, for the narrator and the speech that say them.
        self._story_sink = story_sink or self._story.put_nowait
        self._heard_sink = heard_sink or self._heard.put_nowait
        self._submitted_sink = submitted_sink
        # Told after every change to the registry, as it is made: whoever reports how the sessions stand reads them
        # again then, as `live` holds them.
        self._changed = changed
        # Each session's latest performing still under way: what the next of that session's waits on.
        self._performing: dict[SessionId, asyncio.Task[None]] = {}
        # What was heard where nothing waits on it, still being performed.
        self._hearing: set[asyncio.Future[None]] = set()

    @property
    def clock(self) -> Clock:
        return self._clock

    def now(self) -> Instant:
        return self._clock.now()

    def stamp(self) -> Stamp:
        return stamp(self._clock)

    def apply(self, event: Event) -> "asyncio.Future[None]":
        """The event decided now, as it is called, and its effects being performed: done once they all are.

        Shielded: the event is in the registry already, so a caller that gives up never costs it its effects."""
        return asyncio.shield(self._decided(event))

    def hear(self, event: Event) -> None:
        """Apply an event heard where nothing waits on it: decided now, in the order it was heard, and performed after."""
        hearing = self._decided(event)
        self._hearing.add(hearing)
        hearing.add_done_callback(self._performed)

    async def drained(self, session: SessionId) -> None:
        """Returns once nothing decided for `session` is still being performed, so what the registry holds of it now its
        sinks have been handed. [LAW:no-ambient-temporal-coupling] a reader of the registry that hears the session's
        effects too reads it after them, never ahead: what was decided while it waited is waited on as well."""
        while (performing := self._performing.get(session)) is not None and not performing.done():
            await asyncio.wait({performing})

    def _became(self, after: Registry) -> bool:
        """[LAW:single-enforcer] the registry replaced by `after`, by every path that changes it, and whether that changed
        it: each change is told as it is made, and a tick that settled nothing tells no one."""
        changed = after is not self._registry and after != self._registry
        self._registry = after
        if changed:
            self._changed()
        return changed

    def _performed(self, hearing: asyncio.Future[None]) -> None:
        self._hearing.discard(hearing)
        if not hearing.cancelled() and (error := hearing.exception()) is not None:
            # [LAW:no-silent-failure] nothing awaits it to raise to, so it is said here; an effect that failed is named on
            # its applied event as well.
            logger.error(f"performing what was heard failed: {type(error).__name__}: {error}")

    def _decided(self, event: Event) -> asyncio.Future[None]:
        """The event reduced now, and its effects scheduled, under the event of its applying."""
        after, effects = reduce(self._registry, event)
        # [LAW:no-ambient-temporal-coupling] An accepted Stop can already answer a question while its
        # Compare waits. Publish the same story the narrator will read, before notifying any observer.
        if isinstance(event, Joined | Ended | Died | MovedOn):
            session = event.session if isinstance(event, Ended) else event.membership.id
            current = after.sessions.get(session)
            previous = self._completed.get(session)
            if previous and (not isinstance(current, Session) or previous.generation != current.generation):
                del self._completed[session]
        for index, effect in enumerate(effects):
            if isinstance(effect, Summarise):
                owner = after.sessions[effect.session]
                story = replace(effect, answer_id=self._clock.uuid(), watch=self.watches.revision(effect.session))
                effects[index] = story
                if isinstance(owner, Session) and owner.generation == story.generation:
                    self._completed[effect.session] = story
        changed = self._became(after)
        performed = _unperformed(effects)
        # Begun now, as it is decided, in the context of whatever unit of work applied it: inside a hook post's, it is that
        # post's child.
        applying = begun(self._clock)
        # [LAW:no-ambient-temporal-coupling] the effects are scheduled as they are decided, before the applying opens its
        # unit, so they are started inside its span: what an effect opens, such as a repository baseline, is its child, and
        # the applying is timed from before any of them ran.
        with continuing(applying.span):
            scheduled = self._scheduled(performed)
        if _is_no_op(changed, effects):
            return scheduled
        return asyncio.ensure_future(self._applied(event, performed, scheduled, applying))

    async def _applied(
        self, applied: Event | Answer, performed: list[Performed], performing: Awaitable[None], applying: Begun
    ) -> None:
        # [LAW:nothing-unseen] one event for each event or answer the registry applies, open until every effect it
        # called for is performed: what was applied, each effect with its outcome and time, and the effects counted by
        # kind. [LAW:one-source-of-truth] it is the one record of them; no line beside it repeats an effect.
        with unit("applied", self._record, applying, EFFECT_KINDS):
            annotate(applied=applied)
            try:
                await performing
            finally:
                annotate(effects=tuple(performed))
                count(**Counter(type(each.effect).__name__ for each in performed))

    def _scheduled(self, performed: list[Performed]) -> asyncio.Future[None]:
        """The effects being performed, each session's once what was decided before them of that session is.

        [LAW:no-ambient-temporal-coupling] one session's effects are performed in the order they were decided, and no
        session's wait on another's: the turn queued behind a turn is baselined before that turn's Stop hook lets Claude
        Code go on to run it, and a turn is told before its session is said to be gone.
        """
        grouped: dict[SessionId | None, list[int]] = {}
        for index, each in enumerate(performed):
            grouped.setdefault(_ordered_by(each.effect), []).append(index)
        # Each chain started now, as it is decided, never once the applying first runs.
        return asyncio.ensure_future(
            _all([self._chained(session, performed, group) for session, group in grouped.items()])
        )

    def _chained(self, session: SessionId | None, performed: list[Performed], indices: list[int]) -> asyncio.Task[None]:
        after = None if session is None else self._performing.get(session)
        performing = asyncio.create_task(self._perform_after(after, performed, indices))
        if session is not None:
            self._performing[session] = performing
            performing.add_done_callback(
                lambda done: self._performing.pop(session) if self._performing.get(session) is done else None
            )
        return performing

    async def _perform_after(
        self, after: asyncio.Task[None] | None, performed: list[Performed], indices: list[int]
    ) -> None:
        if after is not None:
            # Only its order matters here: how it went is its own caller's to hear.
            await asyncio.wait({after})
        await self._perform_all(performed, indices)

    def stop(
        self,
        event: Stopped,
        *,
        prepare: Callable[[], Awaitable[None]] | None = None,
        admitted: Callable[[], None] = lambda: None,
        started: Callable[[asyncio.Future[None]], None] | None = None,
        after: Callable[[], Awaitable[None]] | None = None,
    ) -> Coroutine[object, object, StopHeld]:
        """Bound the hook from dispatch while the session keeps the work in effect order."""

        async def stopping() -> StopHeld:
            request = event.request
            assert request is not None  # The Reader gives the wait the request from the parsed hook.
            deadline = self._clock.now() + self._stop_hold
            loop = asyncio.get_running_loop()
            waiting: asyncio.Future[HookReply] = loop.create_future()
            released: asyncio.Future[None] = loop.create_future()
            self._waiting[request] = waiting
            if self._stops_released:
                released.set_result(None)
                waiting.set_result(Withdraw())

            in_model = False
            left = False

            def abandon() -> None:
                self.hear(Abandoned(event.session, request, self._clock.now()))

            def apply_stop() -> asyncio.Future[None]:
                nonlocal in_model
                holding = not left and not released.done() and self._clock.now() < deadline
                applying = self.apply(event if holding else replace(event, request=None))
                in_model = holding
                return applying

            def let_go() -> None:
                nonlocal left
                left = True
                if in_model:
                    abandon()
                if not waiting.done():
                    waiting.set_result(Withdraw())

            # The no-preparation entry point can decide synchronously, as apply always does.
            initial = apply_stop() if prepare is None else None

            async def process() -> None:
                try:
                    if prepare is not None:
                        await prepare()
                    applying = initial if initial is not None else apply_stop()
                finally:
                    admitted()
                # [LAW:no-ambient-temporal-coupling] the response timeout does not cancel these ordered effects or their drain.
                await applying
                await waiting
                if after is not None:
                    await after()

            work = asyncio.ensure_future(process())
            self._hearing.add(work)

            def release_response() -> None:
                if not work.done() and not released.done() and (after is not None or not waiting.done()):
                    released.set_result(None)
                    logger.info(f"shutting down: Stop request {request} is let go")
                if not waiting.done():
                    waiting.set_result(Withdraw())

            self._stop_releases[request] = release_response
            if started is not None:
                started(work)
            try:
                try:
                    async with self._clock.timeout(max(0, deadline - self._clock.now())):
                        await wait({work, released}, return_when=asyncio.FIRST_COMPLETED)
                except TimeoutError:
                    let_go()
                    return "released" if released.done() else "let go"
                if released.done():
                    let_go()
                    return "released"
                work.result()
                if self._clock.now() >= deadline:
                    let_go()
                    return "let go"
                return "decided"
            except asyncio.CancelledError:
                let_go()
                raise
            finally:
                if left:
                    work.add_done_callback(self._performed)
                else:
                    self._hearing.discard(work)
                del self._waiting[request]
                del self._stop_releases[request]

        return stopping()

    def hold(
        self, event: PermissionRequested, *, delivered: asyncio.Future[bool] | None = None
    ) -> "asyncio.Future[HookReply]":
        """Hold a permission request in the model now, as it is called, and return the future its hook is answered
        through: resolved only by the reply the model decides for it, an answer or a withdrawal, never with an error;
        cancelled by whoever hears that its hook is gone (hands.sessions.hearing), and by nothing else.

        [LAW:no-ambient-temporal-coupling] the future is registered before the event is decided, so no reply can be
        decided before there is somewhere for it to go; and the event is decided in this call, so the request is held
        from the moment its hook arrives, whatever runs next. What performing the rest of what it decided raises is the
        registry's to say, as for any event heard where nothing waits on it (`hear`)."""
        waiting: asyncio.Future[HookReply] = asyncio.get_running_loop().create_future()
        if self._released:
            # A hook heard as shutdown began would otherwise wait with nothing left to answer it.
            waiting.set_result(Withdraw())
            return waiting
        self._waiting[event.request] = waiting
        if delivered is not None:
            self._deliveries[event.request] = delivered
        waiting.add_done_callback(lambda _: self._forget(event.request, waiting))
        try:
            self.hear(event)
        except BaseException:
            # The model never held it, so nothing will answer it: it waits no more, and the caller hears why.
            waiting.cancel()
            raise
        return waiting

    def _forget(self, request: RequestId, waiting: "asyncio.Future[HookReply]") -> None:
        if self._waiting.get(request) is waiting:
            del self._waiting[request]
            _ = self._deliveries.pop(request, None)

    async def waited(self, event: PermissionRequested, replying: "asyncio.Future[HookReply]") -> HookReply:
        """The reply a held request's hook is answered with, waited on by what answers its hook."""
        try:
            return await replying
        except asyncio.CancelledError:
            # The hook is gone: the user answered No or Esc at the dialog, which kills the hook, or Claude Code gave
            # up on it, or exited, as the brain's hook's connection closing or a working session's `unheard` record
            # says. No reply can reach it now, so the session stops waiting on that dialog, and a voice answer after
            # this is told the request is gone.
            # [LAW:no-silent-failure] a reply decided in the instant before the close was logged as sent; this says it was not.
            match replying.result() if replying.done() and not replying.cancelled() else None:
                case None | Withdraw():
                    # Nothing was decided, or only a withdrawal, which prints nothing either way.
                    lost = ""
                case decision:
                    lost = f"; its reply {decision} was never delivered"
            logger.info(f"the hook for session {event.session} request {event.request} closed{lost}")
            await self.apply(Abandoned(event.session, event.request, self._clock.now()))
            raise

    def release_stops(self) -> None:
        """Release open Stop responses when their terminal or listener shuts down."""
        self._stops_released = True
        for release in self._stop_releases.values():
            release()

    def release_waiting(self) -> None:
        """At listener shutdown, leave dialogs to their sessions and release open Stop responses."""
        self._released = True
        self.release_stops()
        for request, waiting in self._waiting.items():
            if not waiting.done():
                logger.info(f"shutting down: request {request} is left to its session's dialog")
                waiting.set_result(Withdraw())

    def deliver(self, request: RequestId, decision: Decision) -> Awaitable[Delivery]:
        """Decide synchronously and confirm the handoff to the waiting hook before telling the listener."""
        receipt = self._deliveries.get(request)
        outcome = self.answer(request, decision)

        async def confirmed() -> Delivery:
            if isinstance(outcome, Answered) and receipt is not None and not await asyncio.shield(receipt):
                return Undelivered(outcome.session)
            return outcome

        return confirmed()

    def answer(self, request: RequestId, decision: Decision) -> Outcome:
        """Decide now. The brain's own permission channel takes the decision directly."""
        answered = Answer(request, decision)
        after, outcome, reply = answer(self._registry, answered)
        _ = self._became(after)
        match reply:
            case None:
                # NotWaiting or Unfit: nothing changed and nothing is sent, so no event (`_is_no_op`); the tool call that
                # gave it says what came of it.
                pass
            case Reply(session=session, request=held, reply=sent):
                # The session waits for this reply. Never enqueue it behind the session's other effects.
                applying = begun(self._clock)
                failure = self._reply(session, held, sent)
                if failure is not None:
                    outcome = NotWaiting(held)
                performed: list[Performed] = []
                receipt = self._deliveries.get(held)

                async def finished() -> None:
                    # [LAW:one-source-of-truth] Recall and speech use the same completed write.
                    error = failure
                    if error is None and receipt is not None and not await asyncio.shield(receipt):
                        error = "The hook did not receive the answer."
                    performed.append(
                        Performed(reply, "ok" if error is None else "failed", since(self._clock, applying.began), error)
                    )

                handoff: Awaitable[None] = finished()
                self._hearing.add(
                    recording := asyncio.ensure_future(self._applied(answered, performed, handoff, applying))
                )
                recording.add_done_callback(self._performed)
        return outcome

    async def directed(self, action: Action) -> ActionOutcome:
        with unit("host.action", self._record, begun(self._clock)):
            annotate(connection=action.connection, number=action.number, session=action.session)
            generation = self.generation(action.session)
            if generation is None or str(generation) != action.membership:
                result = ActionOutcome("unwritten", "The session on this host changed after the proposal was read.")
            elif action.session in self.chats and not isinstance(action.operation, SendPrompt):
                result = ActionOutcome("unwritten", "Use Codex Desktop for this action.")
            else:
                result = await apply_directed(self, action)
            annotate(status=result.status)
            return result

    @property
    def pending_drafts(self) -> Mapping[SessionId, PendingDraft]:
        """The current reviewable versions. Each edit replaces an entry."""
        return MappingProxyType(self._registry.drafts)

    async def draft(self, request: DraftRequest, *, reviewed: Callable[[], bool] = lambda: True) -> DraftOutcome:
        """Apply an edit, or submit the authorized prompt to its terminal or Desktop chat."""
        id = request.session
        if self.desktop is not None and is_chat(id):
            before = self.generation(id)
            if isinstance(request, drafts.SendDraft):
                # Discovery yields. Recheck both the owner and the exact read-back version before claiming it.
                if not await self.desktop.refresh():
                    return drafts.DestinationUnavailable(id)
                if before != self.generation(id):
                    return SessionEnded(id)
            after, decision = drafts.review(self._registry, request, before)
            if not isinstance(decision, str):
                _ = self._became(after)
                return decision
            if not reviewed():
                return drafts.DifferentDraft(id)
            _ = self._became(after)
            chat = self.chats[id].chat
            if isinstance(request, drafts.SendDraft) and isinstance(request.authorization, drafts.Reviewed):
                attempt, label = request.authorization.attempt, request.authorization.label
            else:
                attempt, label = self._clock.uuid(), chat.label
            effect = QueueSubmission(id, Text(decision), attempt, label)
            self._record(Typing(effect, here()))
            try:
                result = await self.desktop.submit(chat, decision)
            except BaseException as error:
                self._record(TypingUnconfirmed(effect, f"Stopped before Codex confirmed the queue entry: {error!r}"))
                raise
            match result:
                case drafts.Queued():
                    self._record(TypingConfirmed(effect))
                case NotTyped(reason=why):
                    self._record(TypingFailed(effect, why))
                case MaybeTyped(reason=why):
                    self._record(TypingUnconfirmed(effect, why))
            return result
        match request:
            case drafts.SendDraft(session=session, authorization=authorized):
                pane = await self._pane(session)
                if isinstance(pane, SessionEnded):
                    return pane
                decidable: drafts.Decidable = drafts.Sending(session, pane, authorized)
            case drafts.StageDraft() | drafts.AmendDraft() | drafts.DiscardDraft():
                decidable = request
        after, decided = drafts.decide(self._registry, decidable)
        submit: SubmitPrompt | None = None
        if isinstance(decided, Submission):
            member = self.membership(decided.session)
            try:
                if self._prepare_prompt is None:
                    raise Untyped("This terminal cannot confirm a draft.")
                submit = await self._prepare_prompt(decided)
            except Untyped as error:
                submit = _refusal(str(error))
            # [LAW:no-ambient-temporal-coupling] Screen reads yielded the loop. Decide
            # again against the current registry, then claim this version before dispatch.
            if isinstance(decided.writer, Pane) and isinstance(decidable, drafts.Sending):
                latest = await self._pane(decided.session)
                if isinstance(latest, SessionEnded):
                    return latest
                decidable = replace(decidable, pane=latest)
            after, current = drafts.decide(self._registry, decidable)
            if not isinstance(current, Type):
                return current
            if current != decided or self.membership(current.session) != member:
                return SessionEnded(current.session)
            if not reviewed():
                return drafts.DifferentDraft(current.session)
        _ = self._became(after)
        if not isinstance(decided, Type):
            return decided
        effect = decided
        # tmux keeps the same socket and pane id when a pane moves to another window or session.
        target = (
            (effect.writer.socket, effect.writer.id)
            if isinstance(effect, DraftTyping) and isinstance(effect.writer, Pane)
            else None
        )
        version = (
            decidable.authorization.version
            if target is not None and isinstance(decidable, drafts.Sending)
            and isinstance(decidable.authorization, drafts.Reviewed)
            else None
        )
        if target is not None:
            if target in self._sending_drafts:
                reason = "Wait for the previous draft send in this tmux pane"
                if version is not None:
                    return drafts.DraftKept(effect.session, effect.input, reason)
                return NotTyped(effect.session, effect.input, reason)
            self._sending_drafts.add(target)
        try:
            delivery = await self._type(effect, submit)
        except BaseException:
            # An interrupted write may already have arrived.
            self._consume_draft(effect.session, version)
            raise
        finally:
            if target is not None:
                self._sending_drafts.remove(target)

        if isinstance(delivery, NotTyped):
            if version is not None and self._registry.drafts.get(effect.session) is version:
                return drafts.DraftKept(effect.session, effect.input, delivery.reason)
        else:
            self._consume_draft(effect.session, version)
        return delivery

    def _consume_draft(self, session: SessionId, version: PendingDraft | None) -> None:
        # A new edit staged during the attempt belongs to a later review, even if the words match.
        if version is not None and self._registry.drafts.get(session) is version:
            _ = self._became(self._registry.unstage(session))

    async def keyboard(self, request: KeyboardRequest) -> KeyboardOutcome:
        """Apply a command or an interrupt. It is typed into its session, and the outcome is whether that was done."""
        pane = await self._pane(request.session)
        if isinstance(pane, SessionEnded):
            return pane
        match keyboard.decide(self._registry, request, pane):
            case Type() as effect:
                return await self._type(effect)
            case outcome:
                return outcome

    async def _pane(self, session: SessionId) -> Keyboard | SessionEnded:
        """The tmux pane whose keys reach the session now, read before a request to type into it is decided."""
        match self._registry.sessions.get(session):
            case None:
                # A session the registry does not know is answered as unknown before its pane is looked at.
                return NotInTmux()
            case known:
                [pane] = await self._keyboards([known.membership.pid])
                current = self._registry.sessions.get(session)
                if current is None or current.generation != known.generation or current.membership != known.membership:
                    return SessionEnded(session)
                return pane

    async def _type[I: Input](self, effect: Type[I], submit: SubmitPrompt | None = None) -> Typed[I] | NotTyped[I] | MaybeTyped[I]:
        # [LAW:single-enforcer] everything typed into a session passes here, so every one is in the log before it is typed,
        # joined to the event of the tool call that typed it by its span.
        self._record(Typing(effect, here()))
        try:
            if submit is not None:
                await submit()
            else:
                await self._typist(effect)
        except Untyped as error:
            # [LAW:no-silent-failure] said, with what was to be typed, on the line that pairs with the Typing before it.
            self._record(TypingFailed(effect, str(error)))
            return NotTyped(effect.session, effect.input, str(error))
        except Unconfirmed as error:
            self._record(TypingUnconfirmed(effect, str(error)))
            return MaybeTyped(effect.session, effect.input, str(error))
        except BaseException as error:
            # Stopped while typing, by a cancel or a fault: what reached the session is unknown, and its Typing line is
            # ended so before the stop goes on.
            self._record(
                TypingUnconfirmed(effect, f"the typing was stopped before its writer said whether it typed: {error!r}")
            )
            raise
        self._record(TypingConfirmed(effect))
        return Typed(effect.session, effect.input)

    async def keep_time(self, period: float) -> None:
        """Tell the reducer the time once a period, until cancelled. The period is how late a settled burst of progress can be heard."""
        while True:
            await self._clock.sleep(period)
            await self.apply(Tick(self._clock.now()))

    def completed(self, session: SessionId) -> Summarise | None:
        """The latest completed turn of this live session, independent of its current work."""
        return self._completed.get(session)

    def owns(self, story: Summarise) -> bool:
        """An ended session can still tell its final turn. Its replacement owns another transcript."""
        owner = self._registry.sessions.get(story.session)
        return owner is not None and owner.generation == story.generation

    async def story(self) -> Story:
        """The next turn a session finished or the next session gone, in the order they happened."""
        return await self._story.get()

    async def heard(self) -> Heard:
        """The next thing a session has to say to the user, in the order the reducer decided it."""
        return await self._heard.get()

    @property
    def chats(self) -> Mapping[SessionId, OpenChat]:
        return self.desktop.open if self.desktop is not None else {}

    def generation(self, id: SessionId) -> int | None:
        if chat := self.chats.get(id):
            return chat.generation
        live = self.live_session(id)
        return live.generation if live is not None else None

    def live_count(self) -> int:
        """How many sessions have not ended, without reading their transcripts."""
        return len(self._registry.live()) + len(self.chats)

    def live_members(self) -> list[Membership]:
        """The membership of every session that has not ended, without reading their transcripts."""
        return [session.membership for session in self._registry.live()]

    def status_read(self, session: SessionId) -> bool:
        """Whether Claude Code's status of the session has been read, so whether a turn of it runs is known."""
        live = self.live_session(session)
        return live is not None and status_stamp(live.state) is not None

    def live_sessions(self) -> dict[SessionId, Session]:
        """Every session that has not ended, as the registry holds it now, by id."""
        return {session.membership.id: session for session in self._registry.live()}

    def live_ids(self) -> list[SessionId]:
        """Every session that has not ended, by id."""
        return [session.membership.id for session in self._registry.live()]

    def live_session(self, session: SessionId) -> Session | None:
        """The session as the registry holds it now, or None once it has ended or if it never joined."""
        match self._registry.sessions.get(session):
            case Gone() | None:
                return None
            case Session() as live:
                return live

    def followed(self, session: SessionId) -> Callable[[PromptId], bool]:
        """Whether hands followed the live session's turn an id names, its turn or a turn before it going by it, as the
        registry holds it now: [LAW:no-ambient-temporal-coupling] a session held is never changed, so what is applied
        after this is not in what it says, from whatever thread it is asked."""
        live = self.live_session(session)
        return lambda prompt: live is not None and followed(live, prompt)

    def live(self) -> list[Listing[Session]]:
        return [self._listing(session) for session in self._registry.live()]

    def membership(self, session: SessionId) -> Membership | None:
        """Where any session the registry has heard of works, ended or not: a session's last turn is told after it ends."""
        known = self._registry.sessions.get(session)
        return None if known is None else known.membership

    def listing(self, session: SessionId) -> Listing[Known] | None:
        """Any session the registry has heard of, ended or not; None for one it never has."""
        known = self._registry.sessions.get(session)
        return None if known is None else self._listing(known)

    def attach_title_reader(self, read: Callable[[SessionId], Awaitable[None]]) -> None:
        """Connect the Reader that owns the transcript cursor for this registry."""
        self._read_title = read

    def refresh_title(self, session: SessionId) -> Awaitable[None]:
        """Check the title of one selected session at a guarded action boundary."""
        if self._read_title is not None:
            return self._read_title(session)
        done: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        done.set_result(None)
        return done

    def title_read(self, observed: Session, read: NameRead) -> None:
        """Publish a transcript title only for the membership the Reader observed."""
        id = observed.membership.id
        current = self.live_session(id)
        if current is None or current.membership != observed.membership or current.generation != observed.generation:
            return
        before = self._name_read(current)
        if read.file_id is None:
            read = replace(read, name=before.name)
        if read.file_id is not None or read.unread != before.unread:
            for fault in read.unread:
                # [LAW:no-silent-failure] a title failure is said as it begins or changes, independently of listings.
                logger.error(f"cannot read the name of session {id} from {current.membership.transcript}: {fault}")
        self._titles[id] = _SessionName(current.membership, current.generation, read)
        if (read.name, read.file_id) != (before.name, before.file_id):
            self._changed()

    def _name_read(self, session: Known) -> NameRead:
        observed = self._titles.get(session.membership.id)
        if observed is None or observed.generation != session.generation:
            return NameRead(None)
        if observed.membership != session.membership:
            # EnterWorktree can move a transcript without restarting the session. Keep its last title,
            # but do not use the old path's file identity to validate a pending name for the new path.
            return NameRead(observed.read.name)
        return observed.read

    def _listing[S: Known](self, session: S) -> Listing[S]:
        return Listing(session, self._names.listed(session.membership.id, self._name_read(session)))

    async def _perform_all(self, performed: list[Performed], indices: list[int]) -> None:
        """Perform the effects at `indices` in order, each written back into `performed` as it ends; the first to fail
        raises, and those after it stay not performed."""
        # [LAW:no-shared-mutable-globals] `performed` is owned by the one applying that made it: each effect's slot is
        # written by the one chain that performs it, and read by the applying once every chain has ended.
        for index in indices:
            effect = performed[index].effect
            began = self._clock.now()
            try:
                await self._perform(effect)
            except asyncio.CancelledError:
                performed[index] = Performed(effect, "cancelled", since(self._clock, began), None)
                raise
            except Exception as error:
                performed[index] = Performed(
                    effect, "failed", since(self._clock, began), f"{type(error).__name__}: {error}"
                )
                raise
            performed[index] = Performed(effect, "ok", since(self._clock, began), None)

    async def _perform(self, effect: Effect) -> None:
        match effect:
            case Audit(record=record):
                logger.log(*_audited(record))
            case Reply(session=session, request=request, reply=reply):
                _ = self._reply(session, request, reply)
            case Narrate() | Progress() | Tell():
                self._heard_sink(effect)
            case Summarise() | SessionGone():
                self._story_sink(effect)
            case Submitted():
                self._submitted_sink(effect)
            case Snapshot() | Compare():
                # [LAW:no-silent-failure] what a repository says about a turn is best effort, and may never
                # cost the turn the thing it was read for. Both reads are guarded here rather than each
                # guarded where it is called [LAW:single-enforcer], because it is one promise: a baseline may not
                # fail the prompt hook that is waiting on it, and a reading may not cost the turn the
                # Summarise queued behind it, which is what has the turn spoken at all.
                try:
                    await self._repository(effect)
                except Exception as error:
                    logger.error(
                        f"what the repository of session {effect.session} says could not be read: {type(error).__name__}: {error}"
                    )

    async def _repository(self, effect: Repository) -> None:
        match effect:
            case Snapshot(session=session, cwd=cwd):
                await self._changes.snapshot(session, cwd)
            case Compare(session=session, again=again):
                await self._changes.compare(session, again)

    def _reply(self, session: SessionId, request: RequestId, reply: HookReply) -> str | None:
        waiting = self._waiting.get(request)
        match waiting:
            case None:
                # Most often Claude Code's own timeout killed the hook, and its handler has since forgotten the request.
                why = "no hook is waiting on it"
            case _ if waiting.cancelled():
                # A closed connection cancels the future at once; the handler forgets the request only when it next runs.
                why = "its hook has closed"
            case _ if waiting.done():
                why = f"its hook was already given {waiting.result()}"
            case _:
                logger.info(f"replying to session {session} request {request}: {reply}")
                waiting.set_result(reply)
                return None
        # [LAW:no-silent-failure] said with its cause, in the words the hook's own close uses for a reply it never got.
        logger.warning(f"reply {reply} for session {session} request {request} was never delivered: {why}")
        return why


def _unperformed(effects: list[Effect]) -> list[Performed]:
    return [Performed(effect, "not performed", None, None) for effect in effects]


def _is_no_op(changed: bool, effects: list[Effect]) -> bool:
    """Whether what the registry applied changed nothing and called for nothing, as a quiet tick or an answer to a request
    no session waits on: no unit of work, so no event, where the ticker alone would leave one every second. An answer that
    did nothing is said on the event of the tool call that gave it."""
    return not effects and not changed


async def _all(performing: list[asyncio.Task[None]]) -> None:
    """Every one of `performing` ended, however each ended; then the first to fail raises."""
    for ended in await asyncio.gather(*performing, return_exceptions=True):
        if isinstance(ended, BaseException):
            raise ended


def _ordered_by(effect: Effect) -> SessionId | None:
    """The session whose order the effect keeps; None for one that waits on nothing: a line, or what is heard."""
    match effect:
        case (
            Reply(session=session)
            | Summarise(session=session)
            | SessionGone(session=session)
            | Snapshot(session=session)
            | Compare(session=session)
            | Submitted(session=session)
        ):
            return session
        case Audit() | Narrate() | Progress() | Tell():
            return None


def _taken(taken: Unqueuing) -> str:
    match taken:
        case Dequeued():
            return "the oldest, dequeued, as a notification is into the turn its own prompt opened, or a message queued before the turn"
        case Removed(content=content):
            return f"{content[:80]!r}"


def _audited(record: AuditRecord) -> tuple[str, str]:
    match record:
        case Unregistered(event=ToolFinished() as event):
            # Every tool call of a session with no membership file lands here, as its prompts and stops do, which already warn.
            return "DEBUG", f"ToolFinished for session {event.session}, which never joined"
        case Unregistered(event=event):
            return "WARNING", f"{type(event).__name__} for session {event.session}, which never joined"
        case AfterEnd(event=event):
            return "WARNING", f"{type(event).__name__} for session {event.session}, which had already ended"
        case Unmatched(session=session, prompt=prompt):
            return (
                "INFO",
                f"Stop of turn {prompt} in session {session} ended nothing: its turn was told, or no record read through it names its id",
            )
        case Holding(session=session, prompt=prompt):
            return "DEBUG", f"Stop of turn {prompt} in session {session} is held until a record names its id"
        case HoldingBehind(session=session, prompt=prompt, waiting=waiting):
            return (
                "DEBUG",
                f"Stop of turn {prompt} in session {session} told it, and is held until the transcript is read through its firing: {waiting} message(s) waited behind the turn",
            )
        case Unsettled(session=session, prompt=prompt):
            return (
                "INFO",
                f"Stop of turn {prompt} in session {session} ended nothing: its session ended or started again before a record named its id",
            )
        case Overtaken(session=session, agents=agents):
            return (
                "DEBUG",
                f"subagents {sorted(agents)} of session {session} were launched in the background before Claude Code last set it idle, so they are not out",
            )
        case Unfiled(session=session, taken=taken):
            return (
                "DEBUG",
                f"Claude Code took a message out of its queue in session {session} that none filed under its turn is: {_taken(taken)}",
            )
        case Resumed(session=session, prompt=prompt):
            return (
                "INFO",
                f"turn {prompt} in session {session} is open again: Claude Code set the session going after its idle with no Stop of it heard, so its own end, or a record written since that idle, says which turn runs",
            )
        case QueuedBehind(session=session, prompt=prompt, waiting=waiting):
            return (
                "INFO",
                f"Stop of turn {prompt} in session {session} left {waiting} message(s) waiting in Claude Code's queue: the turn they run as is baselined",
            )
        case NoneBehind(session=session, prompt=prompt):
            return (
                "INFO",
                f"Stop of turn {prompt} in session {session}, held for the words waiting behind it, is let go unbaselined: Claude Code's queue records took them all out before it fired",
            )
        case Unbaselined(session=session, waiting=waiting):
            return (
                "INFO",
                f"{waiting} message(s) waited behind the last turn of session {session} and no baseline is taken for them: a prompt opened a turn first, or the session ended or started again before its Stop was decided",
            )
