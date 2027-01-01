"""How each hook a session spooled is heard: the session's file kept as the hook says, its event applied to the model,
and a permission request held until it is answered, through the FIFO its hook waits on.

Nothing here answers Claude Code but a permission request: every other hook returned as it spooled its record. What a
session spooled before hands started is past (`Hearing.past`): its file is kept by it, and a dialog it put up stands
alone, as it has since, so its hook is let go.
"""

import asyncio
import fcntl
import os
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from hands.clock import Clock
from hands.core.effects import HookReply
from hands.core.events import Abandoned, Prompted, Stopped
from hands.core.session import Membership, RequestId, SessionId
from hands.sessions.appended import Position
from hands.sessions.audit import Record
from hands.sessions.home import Home
from hands.sessions.hooks import Hook, PermissionHook, hook_output, parse_display, parse_hook
from hands.sessions.membership import record_hook
from hands.sessions.names import Finished, Naming
from hands.sessions.payload import Rejected
from hands.sessions.processes import Processes
from hands.sessions.reader import HookReader, Reader
from hands.sessions.registry import Sessions
from hands.sessions.spool import ASKING, HEARING, REPLIES, Heard, Unheard, answer, withdraw_titles
from hands.sessions.spoolreader import DirectoryChanges, Read, Torn, catch_up, follow
from hands.sessions.wide import Begun, annotate, begun, count, fail, unit
from hands.threads import settles_off_loop

# The counts of the event of catching up: every line folded, the ones that were no record, and the permission hooks of
# them still waiting that were let go.
_CAUGHT_UP = ("records", "torn", "let_go")


@dataclass(frozen=True)
class _Held:
    """A permission request held, by the FIFO its hook waits on: the future its reply is decided on, and the task that
    hands the reply to the hook."""

    replying: "asyncio.Future[HookReply]"
    answering: "asyncio.Task[bool]"


@dataclass(frozen=True)
class _QueuedHook:
    previous: asyncio.Future[None] | None
    prepared: asyncio.Future[None]

    def ready(self) -> Awaitable[None]:
        self.prepared.set_result(None)
        return self.prepared if self.previous is None else asyncio.shield(self.previous)


class _LiveHooks(Protocol):
    def live(self, read: Read, written_at: float) -> Awaitable[None]: ...


class Hearing:
    """The one taker of what sessions spool, live and past.

    While `undelivered` says why what is heard here goes no further, each hook's event says so; the session is told
    nothing, as no hook waits on hands.
    """

    def __init__(
        self,
        processes: Processes,
        home: Home,
        sessions: Sessions,
        names: Naming,
        record: Record,
        reader: Reader,
        undelivered: Callable[[], str | None],
        submitted: Callable[[Prompted, Position], None] | None = None,
    ) -> None:
        self._processes = processes
        self._home = home
        self._sessions = sessions
        self._names = names
        self._record = record
        self._reader = reader
        self._undelivered = undelivered
        self._submitted = submitted
        # [LAW:no-shared-mutable-globals] each permission request held, by the FIFO its hook waits on, until its answer
        # reaches the hook or the hook is gone: added as the request is heard (`_heard`), and taken out by the task
        # answering it as it ends, only while it is still that task's (`_answered`).
        self._held: dict[Path, _Held] = {}
        self._ordered: dict[SessionId, asyncio.Future[None]] = {}

    def past(self, read: Read, written_at: float) -> None:
        """A line spooled before hands started: the session's file kept as it says, and a dialog it put up let stand.
        Counted on the event of catching up, which is open as this is called, off the event loop."""
        count(records=1)
        match read:
            case Torn(path=path, error=error):
                count(torn=1)
                # [LAW:no-silent-failure] said on the event of catching up, and passed.
                fail(f"a line of {path} is no record, and is passed: {error}")
            case Unheard():
                # Its hook is gone, and its request with it.
                pass
            case Heard() as heard:
                try:
                    _ = self._record_membership(heard, written_at)
                except Rejected as error:
                    # [LAW:no-silent-failure] a hook that names no session hands can keep is said, and passed.
                    fail(f"a spooled hook from before hands started names no session hands can keep: {error}")
                # A hook still waiting on it is let go as catching up ends (`_let_go_earlier`).

    async def receive(self, read: Read, written_at: float) -> asyncio.Future[None] | None:
        """Hear a record now, or return the ordered receipt the spool must keep behind its checkpoint."""
        session_id = read.hook.fields.get("session_id") if isinstance(read, Heard) else None
        name = read.hook.fields.get("hook_event_name") if isinstance(read, Heard) else None
        is_stop = name in ("Stop", "StopFailure")
        if isinstance(session_id, str) and name != "PermissionRequest":
            session = SessionId(session_id)
            previous = self._ordered.get(session)
            if previous is not None or self._reader.pending_stops(session):
                queued = _QueuedHook(previous, asyncio.get_running_loop().create_future())

                async def deliver() -> None:
                    try:
                        await self.live(read, written_at, queued=queued)
                        if is_stop and (receipt := self._reader.stop_receipt(session)) is not None:
                            await receipt
                    finally:
                        if not queued.prepared.done():
                            queued.prepared.set_result(None)

                delivery: Awaitable[None] = deliver()
                ordering = asyncio.ensure_future(delivery)
                self._ordered[session] = ordering

                def remove(done: asyncio.Future[None]) -> None:
                    if self._ordered.get(session) is done:
                        del self._ordered[session]

                ordering.add_done_callback(remove)
                try:
                    # Membership and the parsed hook are captured in file order before a later
                    # permission request can pass the queued hook's model admission.
                    await asyncio.shield(queued.prepared)
                except asyncio.CancelledError:
                    _ = ordering.cancel()
                    await asyncio.gather(ordering, return_exceptions=True)
                    raise
                return ordering

        listening: _LiveHooks = self
        await listening.live(read, written_at)
        if is_stop and isinstance(session_id, str):
            return self._reader.stop_receipt(SessionId(session_id))
        return None

    async def live(self, read: Read, written_at: float, *, queued: _QueuedHook | None = None) -> None:
        """Apply a spooled hook and record how it was heard."""
        # [LAW:nothing-unseen] one event for each line heard.
        with unit("hook", self._record, begun(self._sessions.clock)):
            match read:
                case Torn(path=path, error=error, line=line):
                    # [LAW:no-silent-failure] a line a killed hook left torn, or one whose payload was no JSON: said,
                    # and passed, since every record after it is whole.
                    fail(f"a line of {path} is no record, and is passed: {error}: {line!r}")
                case Unheard(reply=reply):
                    annotate(hook="unheard", reply=str(reply))
                    match self._held.get(reply):
                        case None:
                            # Answered and let go already, or held before hands started.
                            annotate(held=False)
                        case held:
                            # The user answered No or Esc at the dialog, which kills the hook, or the session exited:
                            # the request is gone, and a voice answer after this is told so (Sessions.waited). Its reply
                            # is cancelled, not its task, which may not have begun: a task cancelled before it begins
                            # never runs what it would do on being cancelled.
                            annotate(held=True)
                            _ = held.replying.cancel()
                case Heard() as heard:
                    try:
                        await self._heard(heard, written_at, queued)
                    except Rejected as error:
                        fail(f"rejected hook: {error}")
                        # A request hands will not hold is let go, its dialog standing: [LAW:single-enforcer] `_let_go`
                        # lets go of every hook heard live that hands holds no question for, as `_let_go_earlier` lets
                        # go of every hook an earlier hands left waiting.
                        annotate(let_go=await asyncio.to_thread(_let_go, heard))
            match self._undelivered():
                case None:
                    pass
                case why:
                    # [LAW:dataflow-not-control-flow] applied all the same: the host's registry holds it, and the hub
                    # reads it in the next snapshot once it is reached again.
                    annotate(undelivered=why)

    def _record_membership(self, heard: Heard, written_at: float) -> Membership:
        """Admit the same hook for membership and the live registry, including when replaying the spool."""
        event = heard.hook.text("hook_event_name")
        named = _named(heard)
        if heard.incarnation is not None or event == "SessionEnd":
            marker = self._home.spool / f".{named.id}.{named.pid}.naming"
            try:
                current = marker.read_text().strip()
            except FileNotFoundError:
                pass  # No modern owner is registered, including when replaying legacy hooks.
            except (OSError, UnicodeError) as error:
                raise Rejected(f"cannot identify the current owner of {named.id}: {error}") from error
            else:
                if current != heard.incarnation:
                    raise Rejected(f"{event} belongs to an earlier incarnation of {named.id}")
        record_hook(self._processes, self._home, event, named, written_at)
        return named

    async def _heard(self, heard: Heard, written_at: float, queued: _QueuedHook | None) -> None:
        event = heard.hook.text("hook_event_name")
        annotate(hook=event, session=heard.hook.session_id())
        # [LAW:effects-at-boundaries] the membership files are read and written off the event loop.
        named = await asyncio.to_thread(self._record_membership, heard, written_at)
        match event:
            case "MessageDisplay":
                displayed = parse_display(heard.hook, at=self._sessions.now())
                if queued is not None:
                    await queued.ready()
                await self._reader.hooked(Hook(event, displayed.session, None, displayed))
                return
            case _:
                pass
        said = parse_hook(
            heard.hook,
            home=self._home,
            at=self._sessions.now(),
            heard=self._sessions.stamp(),
            request=RequestId(self._sessions.clock.uuid()),
        )
        if queued is not None:
            await queued.ready()
        match said:
            case PermissionHook():
                match heard.reply:
                    case None:
                        # [LAW:no-silent-failure] the hook made no FIFO to wait on, so nothing hands decides could reach
                        # it: its dialog alone answers, and hands does not hold a question it cannot answer.
                        fail(f"permission request of session {said.session} came with nowhere to answer it")
                    case reply:
                        # Held as it is read, before the session's next record is heard (Reader.asked), and waited on
                        # beside them.
                        delivered: asyncio.Future[bool] = asyncio.get_running_loop().create_future()
                        replying = self._reader.asked(said, delivered=delivered)
                        answering = asyncio.create_task(
                            self._asked(said, reply, replying, begun(self._sessions.clock)),
                            name=f"the answer to {reply.name}",
                        )
                        pending = self._held[reply] = _Held(replying, answering)

                        def done(task: asyncio.Task[bool]) -> None:
                            # Includes cancellation before the writer started and a failed FIFO open.
                            delivered.set_result(not task.cancelled() and task.exception() is None and task.result())
                            self._answered(reply, pending)

                        answering.add_done_callback(done)
            case said:
                if (
                    self._submitted is not None
                    and isinstance(said.happened, Prompted)
                    and (current := self._sessions.live_session(named.id)) is not None
                    and current.membership.pid == named.pid
                ):
                    self._submitted(said.happened, heard.start)
                match said.happened:
                    case Stopped() as stopped:
                        deferred = False

                        async def name_finished_turn() -> None:
                            live = self._sessions.live_session(stopped.session)
                            if stopped.closing is None or live is None or live.membership != named:
                                return
                            turn = Finished(named, stopped.closing, heard.incarnation, live.generation, heard.at_stop)
                            if deferred:
                                # The hook event was emitted at its deadline. Late naming has its own event.
                                with unit("hook.stop.naming", self._record, begun(self._sessions.clock)):
                                    annotate(session=stopped.session)
                                    self._names.finished(turn)
                            else:
                                self._names.finished(turn)

                        finishing: Callable[[], Awaitable[None]] = name_finished_turn
                        reader: HookReader = self._reader
                        try:
                            held = await reader.hooked(said, after_stop=finishing)
                            annotate(stop=held)
                        finally:
                            deferred = True
                    case Prompted() as prompted if heard.title is not None:
                        await self._reader.hooked(said)
                        await self._names.taken(prompted.session, named.transcript, heard.title)
                    case _:
                        await self._reader.hooked(said)

    async def _asked(
        self, said: PermissionHook, reply: Path, replying: "asyncio.Future[HookReply]", began: Begun
    ) -> bool:
        """Wait for a held request's reply, and hand it to the hook waiting on `reply`."""
        # [LAW:nothing-unseen] one event for each request held, as long as hands held it.
        with unit("permission", self._record, began):
            annotate(session=said.session, tool=said.tool, reply=str(reply))
            decided = await self._sessions.waited(said.asked, replying)
            annotate(decided=decided)
            if not await asyncio.to_thread(answer, reply, hook_output(decided)):
                # [LAW:no-silent-failure] the hook was killed in the instant before its answer reached it.
                fail(f"the hook of request {said.asked.request} was gone before its reply {decided} reached it")
                await self._sessions.apply(Abandoned(said.session, said.asked.request, self._sessions.clock.now()))
                return False
            return True

    def ended(self, path: Path) -> None:
        """A session's file gone while hands read it: pruned by the script, a week unwritten."""
        # [LAW:nothing-unseen] one event for each file gone, whatever of it was read.
        with unit("spool.pruned", self._record, begun(self._sessions.clock)):
            annotate(file=str(path))

    def _answered(self, reply: Path, held: _Held) -> None:
        # A FIFO's name is its hook's pid's, which a later hook of the session may have again once this one is gone.
        if self._held.get(reply) is held:
            del self._held[reply]

    @property
    def record(self) -> Record:
        return self._record

    @property
    def clock(self) -> Clock:
        return self._sessions.clock

    async def release(self) -> None:
        """At shutdown, let every waiting hook go undecided, its session's own dialog standing, once each has heard so.
        What answering one raised is on its `permission` event."""
        self._sessions.release_waiting()
        _ = await asyncio.gather(*(held.answering for held in self._held.values()), return_exceptions=True)


def _let_go(heard: Heard) -> bool:
    """Let a PermissionRequest hook hands holds no question for go, printing nothing, so its dialog stands: whether one
    was still waiting."""
    return heard.reply is not None and answer(heard.reply, None)


def _named(heard: Heard) -> Membership:
    """The session as the hook names it."""
    return Membership(
        id=heard.hook.session_id(),
        pid=heard.pid,
        cwd=Path(heard.hook.text("cwd")),
        transcript=Path(heard.hook.text("transcript_path")),
        fritter=heard.fritter,
    )


@dataclass(frozen=True)
class Following:
    """The spool heard (`hear`): the task hearing it, which ends only by being cancelled, and once what the spool held
    as it began is folded in."""

    task: "asyncio.Task[None]"
    _caught_up: asyncio.Event

    async def caught_up(self) -> None:
        """Return once what the spool held as the hearing began is folded in; raise what ended the hearing first."""
        caught = asyncio.ensure_future(self._caught_up.wait())
        try:
            _ = await asyncio.wait({caught, self.task}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            _ = caught.cancel()
        if not self._caught_up.is_set():
            # [LAW:no-silent-failure] it ends only by being cancelled.
            self.task.result()
            raise AssertionError("the spool's hearing ended")


def hear(home: Home, hearing: Hearing) -> Following:
    """Hear every session's spooled hooks until cancelled: what the spool held as this begins folded in first, as one
    `spool.caught_up` event; and as it ends, let every hook waiting on hands go with its dialog standing.

    [LAW:single-enforcer] the one owner of the names left in the spool for a prompt across runs: what hands decided
    lives only as long as it runs, so a name left by an earlier run is taken back as this one begins, and this one's as
    it ends.
    """
    caught_up = asyncio.Event()
    return Following(asyncio.create_task(_hear(home, hearing, caught_up), name="the spool's hearing"), caught_up)


class SpoolHeard(Exception):
    """Another hands hears this spool already: two would each read it on from the other's positions."""


async def _hear(home: Home, hearing: Hearing, caught_up: asyncio.Event) -> None:
    home.spool.mkdir(parents=True, exist_ok=True)
    # [LAW:single-enforcer] the hearing lock, held for as long as this hears the spool and let go by the kernel however
    # it ends, is what a PermissionRequest hook asks to know whether anything will answer it. Hooks ask one at a time
    # under the asking lock (hands.sessions.hookconfig.script), and it is under that lock that this takes the hearing
    # lock: with no hook asking, the hearing lock held is another hands'. The asking lock is held on through catching up
    # (`_heard_while_locked`), so a hook first finds this hands as what it has not heard yet is all live.
    asking = await _taken(home.spool / ASKING)
    try:
        hearing_lock = _hearing_taken(home.spool)
    except BaseException:
        os.close(asking)
        raise
    try:
        await _heard_while_locked(home, hearing, caught_up, asking)
    finally:
        os.close(hearing_lock)


def _hearing_taken(spool: Path) -> int:
    """A descriptor of the spool's hearing lock, holding it; SpoolHeard where another hands holds it."""
    hearing_lock = os.open(spool / HEARING, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(hearing_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        os.close(hearing_lock)
        raise SpoolHeard(f"another hands hears {spool} already") from error
    except BaseException:
        os.close(hearing_lock)
        raise
    return hearing_lock


def _let_go_earlier(spool: Path) -> int:
    """Let go every PermissionRequest hook waiting in the spool, printing nothing, so its dialog stands: how many were
    still waiting."""
    return sum(answer(reply, None) for reply in spool.glob(f"*{REPLIES}"))


async def _taken(lock: Path) -> int:
    """A descriptor of `lock` holding its exclusive lock, opened and waited for on a thread of its own.

    [LAW:single-enforcer] the descriptor is the waiting thread's until it is handed over: to the caller, or, where the
    caller was cancelled as it waited, to the lock's own taking, which lets it go as soon as it is held. So no one
    closes it under the wait, however often the caller is cancelled."""
    taking = settles_off_loop(lambda: _lock(lock), f"taking {lock}")
    try:
        return await asyncio.shield(taking)
    except asyncio.CancelledError:
        taking.add_done_callback(_released)
        raise


def _lock(lock: Path) -> int:
    descriptor = os.open(lock, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
    except BaseException:
        os.close(descriptor)
        raise
    return descriptor


def _released(taking: asyncio.Future[int]) -> None:
    # A lock that could not be taken holds nothing to let go; the hearing it was for has ended, and says so.
    if taking.exception() is None:
        os.close(taking.result())


async def _heard_while_locked(home: Home, hearing: Hearing, caught_up: asyncio.Event, asking: int) -> None:
    """Hear the spool, the asking lock held until what it held as this began is folded, and closed then."""
    try:
        withdraw_titles(home.spool)
        # [LAW:no-ambient-temporal-coupling] watching before the spool is first read, so nothing appended between goes
        # unseen.
        changes = DirectoryChanges(home.spool)
    except BaseException:
        os.close(asking)
        raise
    try:
        try:
            # [LAW:nothing-unseen] one event for catching up: how much was folded, and what of it could not be.
            with unit("spool.caught_up", hearing.record, begun(hearing.clock), _CAUGHT_UP):
                positions = await catch_up(home.spool, hearing.past)
                # [LAW:no-ambient-temporal-coupling] no hook has asked this hands yet, as it holds the asking lock, so
                # every hook waiting in the spool waits on an earlier one, which can never answer it: each is let go.
                count(let_go=await asyncio.to_thread(_let_go_earlier, home.spool))
                annotate(files=len(positions))
        finally:
            # Past ends here: a hook that asks from now on finds this hands, and its request is heard live.
            os.close(asking)
        caught_up.set()
        await follow(home.spool, changes, positions, hearing.receive, hearing.ended)
    finally:
        changes.close()
        await hearing.release()
        withdraw_titles(home.spool)
