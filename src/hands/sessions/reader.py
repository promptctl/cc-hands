"""What Claude Code says of every live session, read for the one model of a Claude Code turn: its status, then its
transcript, once a period, and through now before a turn's hook is applied, so the hook is decided on what Claude Code
had said by then on every channel."""

import asyncio
from collections.abc import Awaitable, Callable
from typing import Protocol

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


class _Reads(Protocol):
    def read(self) -> Awaitable[None]: ...


class HookReader(Protocol):
    def hooked(self, hook: Hook, *, after_stop: Callable[[], Awaitable[None]] | None = None) -> Awaitable[StopHeld | None]: ...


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
        self._admitting: dict[SessionId, asyncio.Future[None]] = {}
        self._stop_work: dict[SessionId, set[asyncio.Future[None]]] = {}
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

    async def hooked(self, hook: Hook, *, after_stop: Callable[[], Awaitable[None]] | None = None) -> StopHeld | None:
        """Read a prompt or Stop through its transcript edge before applying it."""
        reading: _Reads = self
        previous = self._admitting.get(hook.session)
        if isinstance(hook.happened, Stopped):
            admitted: asyncio.Future[None] = asyncio.get_running_loop().create_future()
            self._admitting[hook.session] = admitted

            async def prepare() -> None:
                await self._joined_after(hook, previous)
                await reading.read()

            def admitted_stop() -> None:
                if self._admitting.get(hook.session) is admitted:
                    del self._admitting[hook.session]
                admitted.set_result(None)

            def started(work: asyncio.Future[None]) -> None:
                pending = self._stop_work.setdefault(hook.session, set())
                pending.add(work)

                def finished(done: asyncio.Future[None]) -> None:
                    pending.remove(done)
                    if not pending:
                        del self._stop_work[hook.session]

                work.add_done_callback(finished)

            prepare_stop: Callable[[], Awaitable[None]] = prepare
            return await self._sessions.stop(
                hook.happened, prepare=prepare_stop, admitted=admitted_stop, started=started, after=after_stop,
            )

        await self._joined_after(hook, previous)
        if isinstance(hook.happened, Prompted):
            await reading.read()
        await self._apply(hook.happened)
        return None

    def _joined_after(self, hook: Hook, previous: asyncio.Future[None] | None) -> Awaitable[None]:
        async def joined() -> None:
            # A Stop's hook may have returned before its Reader work finished. Keep admission order without waiting
            # on that Stop's effects here: once the reducer has it, Sessions already owns their ordering.
            if previous is not None:
                await asyncio.shield(previous)
            if hook.joining is not None:
                await self._apply(hook.joining)

        return joined()

    def pending_stops(self, session: SessionId) -> tuple[asyncio.Future[None], ...]:
        """All Stops that still own admission or effects. A later one can finish first."""
        return tuple(work for work in self._stop_work.get(session, ()) if not work.done())

    def stop_receipt(self, session: SessionId) -> asyncio.Future[None] | None:
        pending = self.pending_stops(session)
        if not pending:
            return None

        async def finished() -> None:
            # Losing a spool reader's wait never cancels a Stop's owned processing.
            _ = await asyncio.gather(*(asyncio.shield(work) for work in pending))

        waiting: Awaitable[None] = finished()
        return asyncio.ensure_future(waiting)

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
