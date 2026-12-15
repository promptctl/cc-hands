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
    membership: str  # Identifies this continuous appearance on the reporting connection.


@dataclass(frozen=True)
class Connected:
    order: HostOrder
    last_heard: datetime

    @property
    def epoch(self) -> int:
        return self.order.epoch


@dataclass(frozen=True)
class Disconnected:
    epoch: int
    closed: Closed
    last_heard: datetime | None


@dataclass(frozen=True)
class HostView:
    """One host as of a read. A disconnected host can have reported nothing, or last reported an empty snapshot."""

    host: HostName
    connection: Connected | Disconnected
    sessions: tuple[Observation, ...]


@dataclass
class _Host:
    connection: Connected | Disconnected
    sessions: dict[SessionId, Observation]


@dataclass(frozen=True)
class _Withdrawn:
    """Only the high-water mark remains, so late callbacks cannot publish a revoked enrollment again."""

    epoch: int


class HostRegistry:
    """The listener supplies reports in order within a connection, beginning with a complete snapshot."""

    def __init__(self) -> None:
        self._revision = 0
        self._hosts: dict[HostName, _Host | _Withdrawn] = {}

    @property
    def revision(self) -> int:
        """Changes to this registry since this hub started. A reader can reuse its view while this is the same."""
        return self._revision

    def snapshot(self) -> tuple[HostView, ...]:
        return tuple(
            HostView(name, host.connection, tuple(host.sessions.values()))
            for name, host in self._hosts.items()
            if isinstance(host, _Host)
        )

    def locate(self, host: HostName, session: SessionId) -> tuple[Connected | Disconnected, Observation] | None:
        known = self._hosts.get(host)
        if isinstance(known, _Host) and (seen := known.sessions.get(session)) is not None:
            return known.connection, seen
        return None

    def reported(self, report: HostReport) -> None:
        host = self._hosts.get(report.host)
        match host:
            case _Withdrawn(epoch=epoch) | _Host(connection=Disconnected(epoch=epoch)) if report.order.epoch <= epoch:
                return
            case _Host(connection=Connected(order=previous)) if report.order <= previous:
                return
            case _:
                pass

        current = Connected(report.order, report.heard)
        previous = (
            host.sessions
            if isinstance(host, _Host)
            and isinstance(host.connection, Connected)
            and host.connection.epoch == current.epoch
            else {}
        )

        def observed(session: HostSession) -> Observation:
            old = previous.get(session.id)
            # A restart can replace the same id between reports without an intervening SessionEnded.
            if old is not None and old.session.generation == session.generation:
                membership = old.membership
            else:
                membership = f"{current.epoch}/{report.order.n}/{report.heard.isoformat()}"
            return Observation(session, report.heard, membership)

        if isinstance(report.message, HostSnapshot):
            self._revision += 1
            self._hosts[report.host] = _Host(current, {each.id: observed(each) for each in report.message.sessions})
            return
        # The listener admits deltas only after the connection's first snapshot.
        if (
            not isinstance(host, _Host)
            or not isinstance(host.connection, Connected)
            or host.connection.epoch != report.order.epoch
        ):
            raise ValueError("a session change requires a snapshot from its connection")
        match report.message:
            case SessionUpdate(session=session):
                host.sessions[session.id] = observed(session)
            case SessionEnded(session=ended):
                _ = host.sessions.pop(ended, None)
        host.connection = current
        self._revision += 1

    def lost(self, host: HostName, epoch: int, closed: Closed) -> None:
        known = self._hosts.get(host)
        match known:
            case _Withdrawn(epoch=through) if epoch <= through:
                return
            case None | _Withdrawn():
                self._hosts[host] = _Host(Disconnected(epoch, closed, None), {})
            case _Host(connection=connection) if epoch > connection.epoch or (
                epoch == connection.epoch and isinstance(connection, Connected)
            ):
                known.connection = Disconnected(epoch, closed, connection.last_heard)
            case _:
                return
        self._revision += 1

    def withdrawn(self, host: HostName, epoch: int) -> None:
        known = self._hosts.get(host)
        match known:
            case _Host(connection=connection) if connection.epoch > epoch:
                return
            case _Withdrawn(epoch=through) if through >= epoch:
                return
            case _:
                self._hosts[host] = _Withdrawn(epoch)
                self._revision += 1
