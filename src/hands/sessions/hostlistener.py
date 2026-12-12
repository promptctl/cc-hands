"""The hub's side of its hosts' connections: which host each one is, the order what it reported was heard in, and the
one consumer every report goes to.

[LAW:single-enforcer] the one admission of a host (`admits`), at a connection's opening, and the one judge, every
period after, of whether it is still enrolled. [LAW:one-type-per-behavior] the hub's own host reports through here too,
read the same way, so every session the hub knows of reached it by one path.
"""

import asyncio
import re
from collections import Counter
from collections.abc import Callable, Coroutine
from dataclasses import dataclass, field
from datetime import datetime
from typing import NewType, Protocol

from hands.clock import Clock
from hands.core.bearer import bears
from hands.core.session import SessionId
from hands.sessions import hostaction, hoststart
from hands.sessions.audit import Record
from hands.sessions.channel import Directed, NamesSessions, Ended, HubEnd, Launches, SendsRequests
from hands.sessions.enrollment import CONNECTION_HEADER, Enrollment, NotEnrolled, Token, UnreadEnrollment
from hands.sessions.hostnaming import naming_request, reply_to_name
from hands.voice.summary import Summariser
from hands.sessions.hostdetail import MAX_READS, Detail, HostBusy, ReadRequest, answer_from
from hands.sessions.hostreport import (
    CloseCode,
    Closed,
    Closing,
    HostMessage,
    HostName,
    HostSnapshot,
    SessionEnded,
    SessionUpdate,
    closed_by,
    dropped,
    failed,
    faulted,
    host_name,
    report_from,
    standing_kind,
)
from hands.sessions.payload import Payload, Rejected
from hands.sessions.startsession import Project
from hands.sessions.wide import annotate, begun, count, fail, unit

# A connection's id, as a host mints it (Clock.uuid) and names it by in CONNECTION_HEADER.
ConnectionId = NewType("ConnectionId", str)
_CONNECTION = re.compile(r"[0-9a-f]{32}")


@dataclass(frozen=True, order=True)
class HostOrder:
    """[LAW:one-source-of-truth] when a report was heard, as the hub orders them: by its connection, then its place in
    that connection. Of two reports of one session, the later in this order is the current one, whichever was read
    first."""

    epoch: int  # the connection's place among those this hub has accepted since it started, its own host's among them
    n: int  # the report's place in its connection, its snapshot first


@dataclass(frozen=True)
class HostReport:
    """A message a host sent, as the hub heard it: from which host, in what order, and when on the hub's own clock."""

    host: HostName
    order: HostOrder
    heard: datetime
    message: HostMessage


class HostReports(Protocol):
    """Where the hub's Listener hands what its hosts report."""

    def reported(self, report: HostReport) -> None: ...

    def lost(self, host: HostName, epoch: int, closed: Closed) -> None:
        """The host's connection of `epoch` ended, and how: nothing it holds is reported again but on a later epoch."""
        ...

    def withdrawn(self, host: HostName, epoch: int) -> None:
        """The enrollment that admitted this host through this epoch no longer holds."""
        ...


@dataclass(frozen=True)
class Enrolled:
    """A connection the hub admits from a host enrolled at it: from `host`, on `token`, which it is open for as long as
    the host stays enrolled on, under the id the host named it by."""

    host: HostName
    token: Token
    connection: ConnectionId


@dataclass(frozen=True)
class Own:
    """The connection of the hub's own host, in this process: admitted by being the hub."""

    host: HostName


Admission = Enrolled | Own


@dataclass(frozen=True)
class Malformed:
    """A request no host's connection is opened by, and what is wrong with it."""

    why: str


@dataclass(frozen=True)
class Unenrolled:
    """No host is enrolled at this hub as the request names, on the token it carries; and which of the two it is."""

    why: str


@dataclass(frozen=True)
class Unread:
    """The hub cannot read its enrollment of the host the request names, and why."""

    why: str


Refusal = Malformed | Unenrolled | Unread


@dataclass
class _Open:
    epoch: int
    channel: HubEnd
    pending: dict[ReadRequest, asyncio.Future[Detail | HostBusy | None]] = field(default_factory=dict)

    naming: asyncio.Task[None] | None = None
    issued: int = 0
    actions: dict[tuple[str, int, SessionId], asyncio.Future[hostaction.Outcome | None]] = field(default_factory=dict)

    projects: dict[tuple[str, int], asyncio.Future[hoststart.Result | Project | None]] = field(
        default_factory=dict
    )

    def end_requests(self) -> None:
        if self.naming is not None:
            _ = self.naming.cancel()
        for receipt in (*self.actions.values(), *self.projects.values()):
            if not receipt.done():
                receipt.set_result(None)
        for answer in self.pending.values():
            if not answer.done():
                answer.set_result(None)


@dataclass(frozen=True)
class Unavailable:
    why: str


class Listener:
    def __init__(
        self,
        own: HostName,
        enrolled: Callable[[HostName], Enrollment],
        reports: HostReports,
        clock: Clock,
        record: Record,
    ) -> None:
        # The hub's own host's name: never one a host is admitted under.
        self._own = own
        # Each host's enrollment now, as the hub's store holds it.
        self._enrolled = enrolled
        self._reports = reports
        self._clock = clock
        self._record = record
        # [LAW:one-source-of-truth] the one counter of the connections accepted, so no two share an epoch.
        self._accepted = 0
        self._open: dict[HostName, _Open] = {}
        # Keep watching an enrollment while its last reported sessions are visible, including after disconnect.
        self._watching: dict[HostName, tuple[int, Token]] = {}
        # How the hub ended, once it has: every connection open then is closed with it, and any served after.
        self._ending: Closing | None = None
        self.name: Summariser | None = None

    def admits(self, host: str, authorization: str, connection: str) -> Enrolled | Refusal:
        """Whether a connection asked for as `host`, carrying `authorization`, under the id `connection`, is admitted.

        [LAW:nothing-unseen] a refusal is an event of its own, which says why: what the refused host is told says less."""
        admission = self._admission(host, authorization, connection)
        match admission:
            case Enrolled():
                pass
            case Malformed(why=why) | Unenrolled(why=why):
                with unit("host.connection", self._record, begun(self._clock)):
                    annotate(host=host, connection=connection, refused=why)
            case Unread(why=why):
                # The hub's own fault, which refuses its host as it would a stranger: failed, so it is seen as one.
                with unit("host.connection", self._record, begun(self._clock)):
                    annotate(host=host, connection=connection)
                    fail(why)
        return admission

    def _admission(self, host: str, authorization: str, connection: str) -> Enrolled | Refusal:
        try:
            name = host_name(host)
        except Rejected as error:
            return Malformed(str(error))
        if not _CONNECTION.fullmatch(connection):
            return Malformed(f"a host names each connection in {CONNECTION_HEADER}, by 32 lowercase hex digits")
        if name == self._own:
            return Unenrolled(f"{name} is this hub's own name, which no host is admitted under")
        match self._enrolled(name):
            case NotEnrolled():
                return Unenrolled(f"no host is enrolled at this hub as {name}")
            case UnreadEnrollment(why=why):
                return Unread(f"this hub cannot read its enrollment of {name}: {why}")
            case token:
                if not authorization:
                    return Unenrolled("the request carries no Authorization")
                if not bears(authorization, token):
                    return Unenrolled(f"{name} is enrolled at this hub on another token")
                return Enrolled(name, token, ConnectionId(connection))

    async def serve(self, enrolled: Enrolled, channel: HubEnd) -> None:
        """Read what an admitted host reports on `channel` until the connection ends."""
        # The WebSocket upgrade yields after admission. Recheck before publishing or replacing any host state.
        if (closing := self._enrollment_end(enrolled.host, enrolled.token)) is not None:
            with unit("host.connection", self._record, begun(self._clock)):
                annotate(host=enrolled.host, connection=enrolled.connection, closed=closed_by(closing))
                if closing.code == CloseCode.INTERNAL_ERROR:
                    fail(closing.reason)
                await channel.close(closing)
            return
        await self._serve(enrolled, enrolled.connection, channel)

    async def serve_own(self, channel: HubEnd) -> None:
        """Read what the hub's own host reports on `channel`, the one in this process, until the connection ends."""
        await self._serve(Own(self._own), "own", channel)

    def admitted_at(self, host: HostName, epoch: int) -> bool:
        if host == self._own:
            return True
        watched = self._watching.get(host)
        return watched is not None and watched[0] == epoch and self._enrollment_end(host, watched[1]) is None

    async def read_at(self, host: HostName, session: SessionId, epoch: int) -> Detail | Unavailable:
        """Read on the exact connection that supplied the observation."""
        held = self._open.get(host)
        if held is None or held.epoch != epoch or not self.admitted_at(host, epoch) or self._ending is not None:
            return Unavailable("The reporting connection is unavailable.")
        channel = held.channel
        if not isinstance(channel, SendsRequests) or not channel.detail_supported:
            return Unavailable("This host reports sessions but its version cannot read their detail.")
        if len(held.pending) >= MAX_READS:
            return Unavailable("This host is already answering its maximum number of reads.")
        request = ReadRequest(self._clock.uuid(), session)
        answer: asyncio.Future[Detail | HostBusy | None] = asyncio.get_running_loop().create_future()
        held.pending[request] = answer
        try:
            async with self._clock.timeout(10.0):
                await channel.request(request.frame())
                detail = await answer
        except TimeoutError:
            return Unavailable("The host did not answer the read in time.")
        except (Ended, ConnectionError):
            return Unavailable("The connection ended before the host answered.")
        finally:
            del held.pending[request]
        if self._ending is not None or self._open.get(host) is not held or not self.admitted_at(host, epoch):
            return Unavailable("The reporting connection changed during the read.")
        if isinstance(detail, HostBusy):
            return Unavailable("This host is still serving earlier detail reads. Try again shortly.")
        return detail if detail is not None else Unavailable("The connection ended during the read.")

    async def act_at(
        self, host: HostName, session: SessionId, epoch: int, operation: hostaction.Operation, membership: str
    ) -> hostaction.Outcome:
        """Issue once on the connection the person authorized, and report what is known about the effect."""
        held = self._open.get(host)
        if held is None or held.epoch != epoch or self._ending is not None or not self.admitted_at(host, epoch):
            return hostaction.Outcome("unwritten", "The authorized host connection is no longer available.")
        channel = held.channel
        if not isinstance(channel, SendsRequests) or not isinstance(channel, Directed) or not channel.action_scope:
            return hostaction.Outcome("unwritten", "This host does not support directed actions.")
        if len(held.actions) >= hostaction.MAX_ACTIONS:
            return hostaction.Outcome("unwritten", "This host is already handling its maximum number of actions.")
        held.issued += 1
        action = hostaction.Action(channel.action_scope, held.issued, session, operation, membership)
        key = action.connection, action.number, action.session
        receipt: asyncio.Future[hostaction.Outcome | None] = asyncio.get_running_loop().create_future()
        held.actions[key] = receipt
        try:
            async with self._clock.timeout(10.0):
                await channel.request(action.frame())
                result = await receipt
                if result is not None:
                    return result
        except Ended:
            return hostaction.Outcome("unwritten", "The connection had already ended before dispatch.")
        except (TimeoutError, ConnectionError):
            pass
        finally:
            del held.actions[key]
        return hostaction.Outcome("possibly_written", "No receipt arrived. The action may have taken effect.")

    async def resolve_at(self, host: HostName, name: str) -> hoststart.Target | hoststart.NoStart:
        held = self._launch_link(host)
        if held is None or not isinstance(held.channel, Launches) or not held.channel.launch_scope:
            return hoststart.NoStart("That host is offline or its version cannot start sessions.")
        scope = held.channel.launch_scope
        result = await _project_request(self._clock, held, scope, name)
        if (
            isinstance(result, Project)
            and self._open.get(host) is held
            and self.admitted_at(host, held.epoch)
        ):
            return hoststart.Target(host, held.epoch, scope, result)
        if isinstance(result, hoststart.NoStart):
            return result
        return hoststart.NoStart("The host did not confirm the project on its current connection.")

    async def start_at(self, target: hoststart.Target, model: str | None) -> hoststart.Result:
        held = self._launch_link(target.host)
        if held is None or held.epoch != target.epoch:
            return hoststart.NoStart("The confirmed host connection ended. Select the project again.")
        result = await _project_request(self._clock, held, target.scope, hoststart.OpenProject(target.project, model))
        if isinstance(result, Project):
            return hoststart.PossibleStart("The host did not supply a launch receipt.")
        return result

    def _launch_link(self, host: HostName) -> _Open | None:
        held = self._open.get(host)
        if held is None or self._ending is not None or not self.admitted_at(host, held.epoch):
            return None
        return held

    async def keep_admitting(self, period: float) -> None:
        """Close each connection whose host is no longer enrolled on the token it was admitted on, a period at most after
        its enrollment was removed or made again, whether or not it is sending; until cancelled."""
        while True:
            await self._clock.sleep(period)
            for host in tuple(self._watching):
                epoch, token = self._watching[host]
                held = self._open.get(host)
                closing = self._enrollment_end(host, token)
                if closing is None:
                    continue
                if closing.code == CloseCode.UNENROLLED:
                    self._reports.withdrawn(host, epoch)
                    del self._watching[host]
                elif held is None:
                    with unit("host.enrollment", self._record, begun(self._clock)):
                        annotate(host=host, epoch=epoch)
                        fail(closing.reason)
                if held is not None:
                    await held.channel.close(closing)

    def _enrollment_end(self, host: HostName, token: Token) -> Closing | None:
        match self._enrolled(host):
            case UnreadEnrollment(why=why):
                return Closing(CloseCode.INTERNAL_ERROR, f"the hub cannot read this host's enrollment: {why}")
            case now if now != token:
                return Closing(CloseCode.UNENROLLED, "this host's enrollment was removed or made again")
            case _:
                return None

    async def close_all(self, closing: Closing) -> None:
        """End every connection with `closing`, as the hub ends, and any served from now on."""
        self._ending = closing
        for held in list(self._open.values()):
            held.end_requests()
            await held.channel.close(closing)

    async def _serve(self, admission: Admission, connection: str, channel: HubEnd) -> None:
        host = admission.host
        self._accepted += 1
        held = _Open(self._accepted, channel)
        if isinstance(admission, Enrolled):
            watched = self._watching.get(host)
            if watched is not None and watched[1] != admission.token:
                self._reports.withdrawn(host, watched[0])
            self._watching[host] = (held.epoch, admission.token)
        replaced = self._open.get(host)
        self._open[host] = held
        # [LAW:nothing-unseen] one event for each connection, open for as long as it is: the host, the id the host's own
        # event of it carries, its epoch, how it ended, and how many reports it carried.
        with unit("host.connection", self._record, begun(self._clock), ("reports",)):
            annotate(host=host, connection=connection, epoch=held.epoch)
            # What a connection whose reading is cancelled is lost as: it ended with no close read.
            closed = dropped("the hub stopped reading this connection")
            try:
                if replaced is not None:
                    # A host makes one connection at a time: an earlier one still open is one it already gave up on.
                    annotate(replaced=replaced.epoch)
                    replaced.end_requests()
                    await replaced.channel.close(
                        Closing(CloseCode.REPLACED, "a later connection from this host replaced this one")
                    )
                if self._ending is not None:
                    # [LAW:no-ambient-temporal-coupling] a connection served as the hub ends is closed as every other is.
                    await channel.close(self._ending)
                closed = await self._read(host, held)
                if faulted(closed):
                    # [LAW:nothing-unseen] one reading of how it ended decides the event's outcome, whoever closed it:
                    # its own reading, the enrollment sweep, or its host.
                    fail(closed.reason)
            except Exception as error:
                # [LAW:no-silent-failure] the hub's own failure, told to its host and raised on: a host that heard its
                # connection drop would take it for the network's, and make it again for the hub to fail on again.
                closing = failed(error)
                await channel.close(closing)
                closed = closed_by(closing)
                raise
            finally:
                held.end_requests()
                if self._open.get(host) is held:
                    del self._open[host]
                annotate(closed=closed)
                # [LAW:single-enforcer] told here, however the reading ended, so no connection's end goes untold.
                self._reports.lost(host, held.epoch, closed)

    async def _read(self, host: HostName, held: _Open) -> Closed:
        epoch, channel = held.epoch, held.channel
        n = 0
        while not isinstance(frame := await channel.receive(), Closed):
            try:
                if isinstance(frame, bytes):
                    raise Rejected("a host's frames are text")
                fields = Payload.parse(frame.encode())
                if (
                    fields.text("kind") == "detail"
                    and n > 0
                    and isinstance(channel, SendsRequests)
                    and channel.detail_supported
                ):
                    request, result = answer_from(fields)
                    answer = held.pending.get(request)
                    if answer is not None and not answer.done():
                        answer.set_result(result)
                    continue
                if (
                    fields.text("kind") == "action_receipt"
                    and n > 0
                    and isinstance(channel, Directed)
                    and channel.action_scope
                ):
                    key = hostaction.identity(fields)
                    outcome = hostaction.outcome_from(fields)
                    receipt = held.actions.get(key)
                    if receipt is not None and not receipt.done():
                        receipt.set_result(outcome)
                    continue
                if (
                    fields.text("kind") == "project_receipt"
                    and n > 0
                    and isinstance(channel, Launches)
                    and channel.launch_scope
                ):
                    project_key = hostaction.sequence(fields)
                    launch_result = hoststart.receipt(fields)
                    project_answer = held.projects.get(project_key)
                    if project_answer is not None and not project_answer.done():
                        project_answer.set_result(launch_result)
                    continue
                if (fields.text("kind") == "judge_name" and n > 0 and isinstance(channel, NamesSessions)
                    and channel.naming_scope and isinstance(channel, SendsRequests)):
                    request, context = naming_request(fields, channel.naming_scope)
                    def admitted() -> bool:
                        return self._open.get(host) is held and self.admitted_at(host, epoch)

                    if held.naming is not None and not held.naming.done():
                        # The previous decision may outlive the host's deadline. Keep its reporting link live.
                        refused: Coroutine[object, object, None] = reply_to_name(
                            None, channel.naming_scope, request, context, admitted, channel.request
                        )
                        await refused
                        continue
                    naming: Coroutine[object, object, None] = reply_to_name(
                        self.name, channel.naming_scope, request, context, admitted, channel.request
                    )
                    held.naming = asyncio.create_task(naming)
                    continue
                message = report_from(fields)
                if n == 0 and not isinstance(message, HostSnapshot):
                    raise Rejected("a connection's first message is a snapshot")
            except Rejected as fault:
                # [LAW:parse-dont-validate] a frame not in the wire's shape is never read in part: the host's last
                # snapshot, and what came validly after it, stand.
                closing = Closing(CloseCode.INVALID_FRAME_PAYLOAD_DATA, str(fault))
                await channel.close(closing)
                return closed_by(closing)
            report = HostReport(host, HostOrder(epoch, n), self._clock.wall(), message)
            with unit("host.report", self._record, begun(self._clock)):
                annotate(host=host, epoch=epoch, n=n, **_said(message))
                self._reports.reported(report)
            count(reports=1)
            n += 1
        return frame


def _said(message: HostMessage) -> dict[str, str | int | None]:
    # [LAW:nothing-unseen] what each report said, by session and standing: never a token, nor where a session works.
    match message:
        case HostSnapshot(sessions=sessions):
            return {
                "kind": "snapshot",
                "sessions": len(sessions),
                **{
                    f"standing.{kind}": number
                    for kind, number in Counter(standing_kind(each.standing) for each in sessions).items()
                },
            }
        case SessionUpdate(session=session):
            return {"kind": "update", "session": session.id, "standing": standing_kind(session.standing)}
        case SessionEnded(session=session):
            return {"kind": "ended", "session": session}


async def _project_request(
    clock: Clock, held: _Open, scope: str, operation: str | hoststart.OpenProject
) -> hoststart.Result | Project:
    channel = held.channel
    if not isinstance(channel, SendsRequests) or not isinstance(channel, Launches) or channel.launch_scope != scope:
        return hoststart.NoStart("The confirmed host connection is unavailable.")
    if len(held.projects) >= hostaction.MAX_ACTIONS:
        return hoststart.NoStart("This host is already handling its maximum number of project requests.")
    held.issued += 1
    request = hoststart.Request(scope, held.issued, operation)
    key = scope, request.number
    answer: asyncio.Future[hoststart.Result | Project | None] = asyncio.get_running_loop().create_future()
    held.projects[key] = answer
    try:
        async with clock.timeout(60.0):
            await channel.request(request.frame())
            result = await answer
            if result is not None:
                return result
    except Ended:
        return hoststart.NoStart("The connection ended before dispatch.")
    except (TimeoutError, ConnectionError):
        pass
    finally:
        del held.projects[key]
    if isinstance(operation, str):
        return hoststart.NoStart("The host did not answer the project lookup.")
    return hoststart.PossibleStart(
        "The host may have opened a window. No receipt arrived and the start has not been repeated."
    )
