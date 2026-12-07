"""How each hook a session spooled is heard: the session's file kept as the hook says, its event applied to the model,
and a permission request held until it is answered, through the FIFO its hook waits on.

Nothing here answers Claude Code but a permission request: every other hook returned as it spooled its record. What a
session spooled before hands started is past (`Hearing.past`): its file is kept by it, and a dialog it put up stands
alone, as it has since, so its hook is let go.
"""

import asyncio
from collections.abc import Callable
from pathlib import Path

from loguru import logger

from hands.clock import Clock
from hands.core.effects import HookReply
from hands.core.events import Abandoned, Prompted, Stopped
from hands.core.session import Membership, RequestId, SessionId
from hands.sessions.audit import Record
from hands.sessions.home import Home
from hands.sessions.hooks import PermissionHook, hook_output, parse_display, parse_hook
from hands.sessions.membership import record_hook
from hands.sessions.names import Finished, Names, Naming
from hands.sessions.payload import Rejected
from hands.sessions.processes import Processes
from hands.sessions.reader import READ_SECONDS, Reader
from hands.sessions.registry import Sessions
from hands.sessions.spool import Heard, Spooled, Unheard, answer, withdraw_titles
from hands.sessions.spoolreader import DirectoryChanges, follow
from hands.sessions.wide import Begun, annotate, begun, fail, unit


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
    ) -> None:
        self._processes = processes
        self._home = home
        self._sessions = sessions
        self._names = names
        self._record = record
        self._reader = reader
        self._undelivered = undelivered
        # [LAW:no-shared-mutable-globals] each permission request held, by the FIFO its hook waits on, until its answer
        # reaches the hook or the hook is gone: written by `_asked` alone.
        self._waiting: dict[Path, asyncio.Task[None]] = {}

    def past(self, spooled: Spooled, written_at: float) -> None:
        """A record spooled before hands started: the session's file kept as it says, and a dialog it put up let stand."""
        match spooled:
            case Unheard():
                # Its hook is gone, and its request with it.
                pass
            case Heard() as heard:
                try:
                    record_hook(
                        self._processes, self._home, heard.hook.text("hook_event_name"), _named(heard), written_at
                    )
                except Rejected as error:
                    # [LAW:no-silent-failure] a hook that names no session hands can keep is said, and passed.
                    logger.error(f"a spooled hook from before hands started names no session hands can keep: {error}")
                if heard.reply is not None:
                    # Its dialog has stood alone since; a hook still waiting on it prints nothing, and goes.
                    _ = answer(heard.reply, None)

    async def live(self, spooled: Spooled, written_at: float) -> None:
        """A record spooled as its hook ran, heard to the end before the session's next."""
        # [LAW:nothing-unseen] one event for each record heard.
        with unit("hook", self._record, begun(self._sessions.clock)):
            match spooled:
                case Unheard(reply=reply):
                    annotate(hook="unheard", reply=str(reply))
                    match self._waiting.get(reply):
                        case None:
                            # Answered and let go already, or held before hands started.
                            annotate(held=False)
                        case waiting:
                            # The user answered No or Esc at the dialog, which kills the hook, or the session exited:
                            # the request is gone, and a voice answer after this is told so (Sessions.waited).
                            annotate(held=True)
                            _ = waiting.cancel()
                case Heard() as heard:
                    try:
                        await self._heard(heard, written_at)
                    except Rejected as error:
                        fail(f"rejected hook: {error}")
            match self._undelivered():
                case None:
                    pass
                case why:
                    # [LAW:dataflow-not-control-flow] applied all the same: the host's registry holds it, and the hub
                    # reads it in the next snapshot once it is reached again.
                    annotate(undelivered=why)

    async def _heard(self, heard: Heard, written_at: float) -> None:
        event = heard.hook.text("hook_event_name")
        annotate(hook=event, session=heard.hook.session_id())
        record_hook(self._processes, self._home, event, _named(heard), written_at)
        match event:
            case "MessageDisplay":
                await self._sessions.apply(parse_display(heard.hook, at=self._sessions.now()))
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
                        replying = self._reader.asked(said)
                        self._waiting[reply] = asyncio.create_task(
                            self._asked(said, reply, replying, begun(self._sessions.clock)),
                            name=f"the answer to {reply.name}",
                        )
            case said:
                held = await self._reader.hooked(said)
                match said.happened:
                    case Stopped() as stopped:
                        annotate(stop=held)
                        match (stopped.closing, self._sessions.membership(stopped.session)):
                            case (str() as closing, Membership() as membership):
                                self._names.finished(Finished(membership, closing))
                            case _:
                                # A turn that closed on no reply has nothing to name it by, and a session that never
                                # joined has no transcript to read its name from; either keeps the name it has.
                                pass
                    case Prompted() as prompted if heard.given is not None:
                        self._names.given(prompted.session, heard.given)
                    case _:
                        pass

    async def _asked(
        self, said: PermissionHook, reply: Path, replying: "asyncio.Future[HookReply]", began: Begun
    ) -> None:
        """Wait for a held request's reply, and hand it to the hook waiting on `reply`."""
        # [LAW:nothing-unseen] one event for each request held, as long as hands held it.
        try:
            with unit("permission", self._record, began):
                annotate(session=said.session, tool=said.tool, reply=str(reply))
                decided = await self._sessions.waited(said.asked, replying)
                annotate(decided=decided)
                if not await asyncio.to_thread(answer, reply, hook_output(decided)):
                    # [LAW:no-silent-failure] the hook was killed in the instant before its answer reached it.
                    fail(f"the hook of request {said.asked.request} was gone before its reply {decided} reached it")
                    await self._sessions.apply(Abandoned(said.session, said.asked.request, self._sessions.clock.now()))
        finally:
            del self._waiting[reply]

    @property
    def record(self) -> Record:
        return self._record

    @property
    def clock(self) -> Clock:
        return self._sessions.clock

    def membership(self, session: SessionId) -> Membership | None:
        return self._sessions.membership(session)

    async def release(self) -> None:
        """At shutdown, let every waiting hook go undecided, its session's own dialog standing, once each has heard so."""
        self._sessions.release_waiting()
        await asyncio.gather(*self._waiting.values(), return_exceptions=True)


def _named(heard: Heard) -> Membership:
    """The session as the hook names it."""
    return Membership(
        id=heard.hook.session_id(),
        pid=heard.pid,
        cwd=Path(heard.hook.text("cwd")),
        transcript=Path(heard.hook.text("transcript_path")),
        fritter=heard.fritter,
    )


async def hear(home: Home, hearing: Hearing, names: Names | None, caught_up: asyncio.Event) -> None:
    """Hear every session's spooled hooks until cancelled, `caught_up` set once what the spool held as this began is
    folded in; and as it ends, let every hook waiting on hands go with its dialog standing.

    [LAW:single-enforcer] the one owner of the names left in the spool for a prompt (`names`, None where none is ever
    left): what hands decided lives only as long as it runs, so a name left by an earlier run is taken back as this one
    begins, and this one's as it ends.
    """
    home.spool.mkdir(parents=True, exist_ok=True)
    withdraw_titles(home.spool)
    # [LAW:no-ambient-temporal-coupling] watching before the spool is first read, so nothing appended between goes unseen.
    changes = DirectoryChanges(home.spool)
    try:
        async with asyncio.TaskGroup() as group:
            _ = group.create_task(
                follow(home.spool, changes, hearing.past, hearing.live, caught_up), name="the spool's reader"
            )
            if names is not None:
                _ = group.create_task(
                    names.keep_current(hearing.membership, hearing.record, hearing.clock, READ_SECONDS),
                    name="the names left for a prompt",
                )
    finally:
        changes.close()
        await hearing.release()
        withdraw_titles(home.spool)
