"""The hub's view of what each session host last reported, retained across lost connections."""

from dataclasses import dataclass
from datetime import datetime

from hands.core.session import SessionId
from hands.sessions.hostlistener import HostOrder, HostReport
from hands.sessions.hostreport import Closed, HostName, HostSession, HostSnapshot, SessionEnded, SessionUpdate


@dataclass(frozen=True)
class Observation:
    session: HostSession
    heard: datetime


@dataclass(frozen=True)
class Disconnected:
    epoch: int
    closed: Closed


@dataclass(frozen=True)
class HostView:
    """One host as of a read. A disconnected host can have reported nothing, or last reported an empty snapshot."""

    host: HostName
    connection: HostOrder | Disconnected
    last_heard: datetime | None
    sessions: tuple[Observation, ...]


@dataclass
class _Host:
    connection: HostOrder | Disconnected
    last_heard: datetime | None
    sessions: dict[SessionId, Observation]


class HostRegistry:
    """The listener supplies reports in order within a connection, beginning with a complete snapshot."""

    def __init__(self) -> None:
        self._hosts: dict[HostName, _Host] = {}

    def snapshot(self) -> tuple[HostView, ...]:
        return tuple(
            HostView(name, host.connection, host.last_heard, tuple(host.sessions.values()))
            for name, host in self._hosts.items()
        )

    def reported(self, report: HostReport) -> None:
        host = self._hosts.get(report.host)
        if host is not None:
            match host.connection:
                case Disconnected(epoch=epoch) if report.order.epoch <= epoch:
                    return
                case HostOrder() as previous if report.order <= previous:
                    return
                case _:
                    pass

        if isinstance(report.message, HostSnapshot):
            self._hosts[report.host] = _Host(
                report.order,
                report.heard,
                {each.id: Observation(each, report.heard) for each in report.message.sessions},
            )
            return
        # The listener admits deltas only after the connection's first snapshot.
        if host is None or not isinstance(host.connection, HostOrder) or host.connection.epoch != report.order.epoch:
            raise ValueError("a session change requires a snapshot from its connection")
        match report.message:
            case SessionUpdate(session=session):
                host.sessions[session.id] = Observation(session, report.heard)
            case SessionEnded(session=ended):
                _ = host.sessions.pop(ended, None)
        host.connection = report.order
        host.last_heard = report.heard

    def lost(self, host: HostName, epoch: int, closed: Closed) -> None:
        known = self._hosts.get(host)
        if known is None:
            self._hosts[host] = _Host(Disconnected(epoch, closed), None, {})
        elif epoch > known.connection.epoch or (
            isinstance(known.connection, HostOrder) and epoch == known.connection.epoch
        ):
            known.connection = Disconnected(epoch, closed)
