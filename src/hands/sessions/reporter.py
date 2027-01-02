"""What a host's registry tells its hub: a snapshot as each connection opens, then each session that changed since what
that connection was last sent; and, for a host agent, the connections themselves, made again whenever one ends.

[LAW:dataflow-not-control-flow] what is sent is what differs between how the sessions stand now and what this connection
was last sent, so a change is never queued: a slow connection is sent the latest of a session once, and a new connection
starts from a snapshot of now, never from what an old one left unsent.
"""

import asyncio
from collections.abc import Awaitable, Callable, Coroutine
from dataclasses import dataclass
from typing import Protocol

from hands.clock import Clock
from hands.core.session import Session, SessionId
from hands.sessions import hostaction, hoststart
from hands.sessions.audit import Record
from hands.sessions.channel import Directed, Ended, HostEnd, Launches, NamesSessions
from hands.sessions.delivery import (
    Admitted,
    Attempt,
    Connecting,
    Delivery,
    HubRestarting,
    HubStopped,
    NoAnswer,
    NotAdmitted,
    Unreached,
    delivered,
)
from hands.sessions.hostdetail import MAX_READS, Detail, HostBusy, ReadRequest, read_detail
from hands.sessions.hostnaming import HostNames
from hands.sessions.hostreport import (
    CloseCode,
    Closed,
    Closing,
    HostMessage,
    HostSession,
    HostSnapshot,
    SessionEnded,
    SessionUpdate,
    encoded,
    host_session,
)
from hands.sessions.payload import Payload, Rejected
from hands.sessions.registry import Sessions
from hands.sessions.wide import annotate, begun, fail, unit
from hands.tasks import cancel_and_wait

# How soon an attempt follows one that failed, doubling to RETRY_MOST_SECONDS while they keep failing.
RETRY_SECONDS = 1.0
RETRY_MOST_SECONDS = 30.0


@dataclass(frozen=True)
class Reported:
    """How a connection a host reported on ended, and on how many of its sessions it left the hub behind: each that
    stands otherwise than the hub was last told, or that the hub was never told of, or told is live and has ended."""

    closed: Closed
    behind: int


class _Publication:
    """The choices on one connection and the report that can change them."""

    def __init__(self, channel: HostEnd) -> None:
        self._channel = channel
        self.sent: dict[SessionId, HostSession] = {}
        self._sending: tuple[set[SessionId], asyncio.Future[None]] | None = None

    def send(self, report: HostMessage) -> Awaitable[None]:
        async def sending() -> None:
            removed: SessionId | None = None
            updates: dict[SessionId, HostSession]
            match report:
                case HostSnapshot(sessions):
                    updates = {session.id: session for session in sessions}
                case SessionUpdate(session):
                    updates = {session.id: session}
                case SessionEnded(removed):
                    updates = {}
            affected = {
                sid for sid, session in updates.items()
                if (previous := self.sent.get(sid)) is None or not previous.same_choice(session)
            }
            if removed is not None:
                affected.add(removed)

            # [LAW:no-ambient-temporal-coupling] The hub can receive a frame while the transport's send still waits.
            settled: asyncio.Future[None] = asyncio.get_running_loop().create_future()
            self._sending = (affected, settled)
            try:
                await self._channel.send(encoded(report))
                self.sent.update(updates)
                if removed is not None:
                    del self.sent[removed]
            finally:
                self._sending = None
                settled.set_result(None)

        return sending()

    def offered(self, session: SessionId) -> Awaitable[HostSession | None]:
        async def readable() -> HostSession | None:
            while (sending := self._sending) is not None and session in sending[0]:
                await asyncio.shield(sending[1])
            return self.sent.get(session)

        return readable()


class Updates(Protocol):
    def publish(self, publication: _Publication) -> Awaitable[None]: ...
    def updates(self, publication: _Publication) -> Awaitable[None]: ...


def local_standing(sessions: Sessions) -> dict[SessionId, HostSession]:
    """Every live session as its host reports it now."""
    result = {listing.session.membership.id: host_session(listing.session, listing.name) for listing in sessions.live()}
    result.update((id, entry.report()) for id, entry in sessions.chats.items())
    return result


class Reporter:
    """Tells a hub how each of one registry's sessions stands, on one connection at a time."""

    def __init__(
        self,
        sessions: Sessions,
        changed: asyncio.Event,
        clock: Clock,
        period: float,
        starter: hoststart.Starter | None = None,
        names: HostNames | None = None,
    ) -> None:
        self._sessions = sessions
        # Set by the registry as it changes (Sessions' `changed`): each is read again then.
        self._changed = changed
        self._clock = clock
        # How often they are checked again with no change told.
        self._period = period
        self._starter = starter
        self._names = names
        self._publishing = asyncio.Lock()

    def standing(self) -> dict[SessionId, HostSession]:
        return local_standing(self._sessions)

    async def report(self, channel: HostEnd) -> Reported:
        """Report on `channel` until it ends."""
        publication = _Publication(channel)
        ongoing: Updates = self

        async def read(session: SessionId) -> Detail:
            offered = await publication.offered(session)

            def current(sid: SessionId) -> Session | None:
                # The selected transcript is refreshed on both sides of the awaited detail read.
                listing = self._sessions.listing(sid)
                if listing is None or not isinstance(listing.session, Session) or offered is None:
                    return None
                if offered.same_choice(host_session(listing.session, listing.name)):
                    return listing.session
                return None

            if offered and self._sessions.desktop and session in self._sessions.chats:
                detail, _ = await self._sessions.desktop.detail(offered)
            else:
                detail = await read_detail(current, session, refresh=self._sessions.refresh_title)
            if detail.kind == "gone":
                # The hub must hear the replacement choices before it receives this refusal.
                await ongoing.publish(publication)
            return detail

        sending = asyncio.ensure_future(self._send(channel, publication))
        reader: Callable[[SessionId], Awaitable[Detail]] = read
        ending = asyncio.ensure_future(listening(channel, reader, self._act, self._starter, self._names))
        try:
            await asyncio.wait({sending, ending}, return_when=asyncio.FIRST_COMPLETED)
            if sending.done() and not isinstance(sending.exception(), Ended):
                # [LAW:no-silent-failure] the sending never ends but on the connection's end: anything else is raised.
                sending.result()
            closed = await ending
        finally:
            await cancel_and_wait(sending, ending)
        now, sent = self.standing(), publication.sent
        return Reported(closed, sum(1 for session in now.keys() | sent.keys() if now.get(session) != sent.get(session)))

    def _act(self, action: hostaction.Action) -> Coroutine[object, object, hostaction.Outcome]:
        return self._sessions.directed(action)

    async def _send(self, channel: HostEnd, publication: _Publication) -> None:
        async with self._publishing:
            await publication.send(HostSnapshot(tuple(self.standing().values())))
        ongoing: Updates = self
        if self._names is not None and isinstance(channel, NamesSessions) and channel.naming_scope:
            async with self._names.connected(channel.naming_scope, channel):
                await ongoing.updates(publication)
        else:
            await ongoing.updates(publication)

    async def updates(self, publication: _Publication) -> None:
        while True:
            await self._woken()
            await self.publish(publication)

    async def publish(self, publication: _Publication) -> None:
        # Serialize the comparison and its delta with any refresh a read requested.
        async with self._publishing:
            now = self.standing()
            for session, stands in now.items():
                if publication.sent.get(session) != stands:
                    await publication.send(SessionUpdate(stands))
            for session in [session for session in publication.sent if session not in now]:
                await publication.send(SessionEnded(session))

    async def _woken(self) -> None:
        try:
            async with self._clock.timeout(self._period):
                await self._changed.wait()
        except TimeoutError:
            pass
        # Cleared before the sessions are read, so a change made while they are is read on the next waking.
        self._changed.clear()


async def listening(
    channel: HostEnd,
    read: Callable[[SessionId], Awaitable[Detail]],
    perform: Callable[[hostaction.Action], Coroutine[object, object, hostaction.Outcome]] | None = None,
    starter: hoststart.Starter | None = None,
    names: HostNames | None = None,
) -> Closed:
    actions = (
        hostaction.ReceivedActions(channel.action_scope, perform)
        if isinstance(channel, Directed) and channel.action_scope and perform is not None
        else None
    )

    def perform_start(request: hoststart.Request) -> Coroutine[object, object, hoststart.Resolution | hoststart.Result]:
        return request.perform(starter)

    launches = (
        hostaction.Received[hoststart.Request, hoststart.Resolution | hoststart.Result](
            channel.launch_scope, perform_start, hoststart.NoStart, hoststart.PossibleStart
        )
        if isinstance(channel, Launches) and channel.launch_scope
        else None
    )
    delivering: set[asyncio.Future[hostaction.Outcome]] = set()
    starting: set[asyncio.Future[hoststart.Resolution | hoststart.Result]] = set()
    tasks: set[asyncio.Task[None]] = set()

    async def answer(request: ReadRequest) -> None:
        try:
            # A stale read sends a corrected inventory on this same connection before its answer.
            detail = await read(request.session)
            await channel.send(request.answer(detail))
        except Ended:
            # The hub has already settled this connection's pending reads.
            return

    async def deliver[T](
        encode: Callable[[T], str], receipt: asyncio.Future[T], pending: set[asyncio.Future[T]]
    ) -> None:
        try:
            await channel.send(encode(await receipt))
        except Ended:
            return
        finally:
            pending.discard(receipt)

    async with asyncio.TaskGroup() as group:

        def send_once[T](
            encode: Callable[[T], str], receipt: asyncio.Future[T], pending: set[asyncio.Future[T]]
        ) -> str | None:
            if receipt.done():
                return encode(receipt.result())
            if receipt not in pending:
                pending.add(receipt)
                delivery: Coroutine[object, object, None] = deliver(encode, receipt, pending)
                _ = group.create_task(delivery)
            return None

        def heard(frame: str) -> str | None:
            fields = Payload.parse(frame.encode())
            kind = fields.text("kind")
            if kind == "name_decision" and names is not None and isinstance(channel, NamesSessions) and channel.naming_scope:
                names.answer(fields)
                return None
            if kind == "act" and actions is not None:
                action = hostaction.Action.parse(fields)
                return send_once(action.answer, actions.receive(action, group), delivering)
            if kind in ("resolve_project", "start_project") and launches is not None:
                launch = hoststart.Request.parse(fields)
                return send_once(launch.answer, launches.receive(launch, group), starting)
            if kind != "read_detail":
                raise Rejected(
                    "this connection accepts only session detail requests"
                    if actions is None
                    else "unknown host request"
                )
            request = ReadRequest.from_fields(fields)
            if len(tasks) >= MAX_READS:
                return request.answer(HostBusy())
            work: Coroutine[object, object, None] = answer(request)
            task = group.create_task(work)
            tasks.add(task)
            task.add_done_callback(tasks.discard)
            return None

        try:
            return await channel.ended(heard)
        except Rejected as fault:
            closing = Closing(CloseCode.INVALID_FRAME_PAYLOAD_DATA, str(fault))
            await channel.close(closing)
            return await channel.ended()
        finally:
            for receipt in (*delivering, *starting):
                _ = receipt.cancel()
            for task in tasks:
                _ = task.cancel()


class Delivering:
    """[LAW:one-source-of-truth] the one owner of where this host's delivery stands: each attempt to reach the hub,
    and each connection's end, moves it (`delivered`)."""

    def __init__(self, clock: Clock, start: Delivery) -> None:
        self._clock = clock
        self._now = start

    @property
    def now(self) -> Delivery:
        return self._now

    def saw(self, attempt: Attempt) -> None:
        self._now = delivered(self._now, attempt, self._clock.wall())


# A connection to the hub, made under the id this host mints for it, or why there is none.
type Connect = Callable[[str], Awaitable[HostEnd | NotAdmitted | NoAnswer]]


async def keep_reporting(
    connect: Connect, reporter: Reporter, delivering: Delivering, clock: Clock, record: Record
) -> None:
    """Reach the hub and report to it, again whenever a connection ends, until cancelled."""
    wait = RETRY_SECONDS
    while True:
        # [LAW:nothing-unseen] one event for each attempt, open for as long as its connection: the id the hub's own
        # event of it carries too, how it ended, and how far behind it left the hub.
        with unit("host.connection", record, begun(clock)):
            connection = clock.uuid()
            annotate(connection=connection)
            before = delivering.now
            seen = await _attempted(connect, connection, reporter, delivering)
            delivering.saw(seen)
            annotate(delivery=delivering.now)
            match before, delivering.now:
                # Said as the hub stops being reached, and again as why changes, rather than at every attempt after.
                case Unreached(why=was), Unreached(why=why) if was == why:
                    pass
                case _, Unreached(why=why):
                    fail(why)
                case _:
                    pass
        match seen, delivering.now:
            case Closed(), Connecting() | HubStopped() | HubRestarting():
                # A connection that stood until the network dropped it, or that the hub ended as it stops or starts
                # again: the next is made soon, and backs off only as attempts fail.
                wait = RETRY_SECONDS
            case _:
                # Any other end is a failure, backed off as one: a hub that admits each connection and drops it, or
                # refuses what comes on it, is reached for less and less often, as one that refuses it at once is.
                pass
        # [LAW:dataflow-not-control-flow] every attempt is followed by a wait, so a hub that ends each connection as it
        # admits it is not reached for in a spin.
        await clock.sleep(wait)
        wait = min(wait * 2, RETRY_MOST_SECONDS)


async def _attempted(connect: Connect, connection: str, reporter: Reporter, delivering: Delivering) -> Attempt:
    channel = await connect(connection)
    if isinstance(channel, NotAdmitted | NoAnswer):
        return channel
    delivering.saw(Admitted())
    try:
        reported = await reporter.report(channel)
    except asyncio.CancelledError:
        # [LAW:no-silent-failure] the hub hears this host's agent stop, rather than finding its connection dead.
        await channel.close(Closing(CloseCode.GOING_AWAY, "the host's agent stopped"))
        raise
    except Exception as error:
        await channel.close(
            Closing(CloseCode.INTERNAL_ERROR, f"the host's agent failed: {type(error).__name__}: {error}")
        )
        raise
    annotate(closed=reported.closed, behind=reported.behind)
    return reported.closed
