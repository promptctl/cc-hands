"""What Claude Code says of every live session, read for the one model of a Claude Code turn: its status, then its
transcript, once a period, and through now before a turn's hook is applied, so the hook is decided on what Claude Code
had said by then on every channel."""

import asyncio
from collections.abc import Awaitable, Callable

from loguru import logger

from hands.core.effects import HookReply
from hands.core.events import Event, Prompted, Stopped
from hands.core.session import Membership, SessionId
from hands.sessions.hooks import Hook, PermissionHook
from hands.sessions.registry import Sessions, StopHeld
from hands.sessions.statusfile import Statuses
from hands.sessions.tail import Tails
from hands.sessions.transcript import NameRead

# How late Claude Code setting a session's status is heard, and how late a record it has written becomes a step of the
# turn it belongs to: what a turn narrated while it runs waits on, and a turn stopped at the keyboard. A Stop reads the
# rest of its own transcript before telling the turn, so a Stop waits on neither. The status file is a few hundred bytes a
# session.
READ_SECONDS = 0.1


class Reader:
    """[LAW:single-enforcer] the one reader of Claude Code's statuses and transcripts for a registry: every read of them,
    on the period or through now, is this one's, so no two are under way at once and each is decided in the order read.

    `apply` decides an event as it is called, and its future is done once what that called for is performed
    (Sessions.apply)."""

    def __init__(self, sessions: Sessions, tails: Tails, apply: Callable[[Event], "asyncio.Future[None]"]) -> None:
        self._sessions = sessions
        self._tails = tails
        self._apply = apply
        self._statuses = Statuses(sessions.now)
        self._reading = asyncio.Lock()
        sessions.attach_title_reader(self.refresh_title)

    def refresh_title(self, session: SessionId) -> Awaitable[None]:
        async def observing() -> None:
            observed = self._sessions.live_session(session)
            if observed is None:
                return

            def current() -> bool:
                live = self._sessions.live_session(session)
                return live is not None and live.generation == observed.generation and live.membership == observed.membership

            read = await self._tails.title_now(observed.membership, current)
            if read is not None:
                self._sessions.title_read(observed, read)

        return observing()

    async def read(self) -> None:
        """Every live session read through now, with nothing waiting on what it decided being performed: each says how
        it failed as it ends, as Sessions says what was heard where nothing waits on it."""
        for performing in await self._read():
            performing.add_done_callback(_said)

    async def _read(self) -> list["asyncio.Future[None]"]:
        """Every live session's status, then its transcript, read through now, and what each says decided as it is read:
        the performing of each, in the order read.

        [LAW:no-ambient-temporal-coupling] the status first: a transcript is read only once a status says whether a turn
        runs (Tails.catch_up), so the turn it is in when hands begins following it lands on a status that decides that.
        What it decided is performed outside the reading, so no session's read waits on another's effects: a repository
        compared for one never holds up another's hook.
        """
        async with self._reading:
            performing = [
                self._apply(reported)
                for reported in self._statuses.read(self._sessions.live_ids(), self._sessions.live_session)
            ]
            before = self._sessions.live_sessions()

            def title_read(member: Membership, read: NameRead) -> None:
                # [LAW:no-ambient-temporal-coupling] The transcript worker yields the loop while it reads.
                # Keep the membership and generation that owned the path when the read began.
                if (observed := before.get(member.id)) is not None and observed.membership == member:
                    self._sessions.title_read(observed, read)

            performing += [self._apply(transcribed) for transcribed in await self._tails.catch_up(title_read=title_read)]
        return performing

    async def hooked(self, hook: Hook) -> StopHeld | None:
        """A session's hook applied: where its transcript is, then what it says, a turn's prompt or Stop once Claude Code
        is read through now; how a Stop was held. [LAW:single-enforcer] the one way a hook reaches the model, a working
        session's and the brain's alike.

        [LAW:no-ambient-temporal-coupling] with only the period, a Stop that comes before any status was read is held for
        no record (reducer `_stopping`) and ends nothing, and a Stop naming an id only the transcript says yet is decided
        before it is read: any turn Claude Code writes faster than a period would be. What the read decided is performed
        before the hook's own effects, in its session's order.
        """
        match hook.joining:
            case None:
                pass
            case joining:
                await self._apply(joining)
        match hook.happened:
            case Stopped() as stopped:
                await self.read()
                return await self._sessions.stop(stopped)
            case Prompted() as prompted:
                await self.read()
                await self._apply(prompted)
            case happened:
                await self._apply(happened)
        return None

    def asked(self, hook: PermissionHook, *, delivered: asyncio.Future[bool] | None = None) -> "asyncio.Future[HookReply]":
        """A permission request held in the model now, in this call, with the session it is of joined first: the future
        its hook is answered through (Sessions.hold). [LAW:single-enforcer] the one way a permission request reaches the
        model, a working session's and the brain's alike.

        [LAW:no-ambient-temporal-coupling] nothing is awaited before it is held, so a dialog is held from the moment its
        hook arrives, never behind hooks still being applied or a read of Claude Code through now."""
        match hook.joining:
            case None:
                pass
            case joining:
                self._apply(joining).add_done_callback(_said)
        return self._sessions.hold(hook.asked, delivered=delivered)

    async def keep_reading(self, period: float) -> None:
        """Read once a period, and wait out what each read decided before the next, until cancelled.
        [LAW:no-silent-failure] the first of it that failed is raised."""
        while True:
            performing = await self._read()
            if performing:
                await asyncio.wait(performing)
            for performed in performing:
                performed.result()
            await self._sessions.clock.sleep(period)


def _said(performed: "asyncio.Future[None]") -> None:
    if not performed.cancelled() and (error := performed.exception()) is not None:
        # [LAW:no-silent-failure] nothing awaits it to raise to, so it is said here; an effect that failed is named on its
        # applied event as well.
        logger.error(f"performing what a read through now decided failed: {type(error).__name__}: {error}")
