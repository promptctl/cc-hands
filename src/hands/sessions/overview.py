"""The hub's attention view, as the voice and the phone read it from one snapshot."""

from collections import Counter
from collections.abc import Awaitable, Callable, Mapping
from typing import Protocol, TypedDict

from hands.clock import Clock
from hands.core.session import SessionId, identifier
from hands.core.standing import AtDialog, Working, spoken
from hands.sessions.hostdetail import Detail
from hands.sessions.hostlistener import Unavailable
from hands.sessions.hostregistry import Disconnected, HostRegistry, HostView
from hands.sessions.hostreport import (
    AtWork,
    HeldDialog,
    HostName,
    StatusDialog,
    UnknownStanding,
    WireStanding,
    host_name,
)
from hands.sessions.payload import Payload


class SessionRef(TypedDict):
    host: HostName
    session_id: SessionId


class Row(TypedDict):
    membership: str
    ref: SessionRef
    label: str
    state: str
    waiting: bool
    stale: bool
    observed_at: str


class OfflineHost(TypedDict):
    host: HostName
    last_heard: str | None


class Overview(TypedDict):
    sessions: list[Row]
    offline: list[OfflineHost]
    waiting_now: int
    other_sessions: int


type ReadHosts = Callable[[], tuple[HostView, ...]]


def overview(hosts: tuple[HostView, ...], *, include_quiet: bool, qualify_hosts: bool = False) -> Overview:
    rows: list[Row] = []
    offline: list[OfflineHost] = []
    for host in hosts:
        stale = isinstance(host.connection, Disconnected)
        if stale:
            last = host.connection.last_heard
            offline.append(OfflineHost(host=host.host, last_heard=last.isoformat() if last else None))
        for observed in host.sessions:
            session = observed.session
            rows.append(
                Row(
                    membership=observed.membership,
                    ref=SessionRef(host=host.host, session_id=session.id),
                    label=identifier(session.cwd, session.name) or str(session.cwd),
                    state=_state(session.standing),
                    waiting=isinstance(session.standing, (HeldDialog, StatusDialog)),
                    stale=stale,
                    observed_at=observed.heard.isoformat(),
                )
            )

    # Resolve collisions before filtering: a spoken label and its entry on the phone must name the same session.
    labels = Counter(row["label"].casefold() for row in rows)
    for row in rows:
        if qualify_hosts or labels[row["label"].casefold()] > 1:
            row["label"] += f" on {row['ref']['host']}"
    # Reserve literal names before assigning spoken numbers: a project's name may itself end in "session 1".
    qualified = Counter(row["label"].casefold() for row in rows)
    occupied = set(qualified)
    numbers: Counter[str] = Counter()
    for row in sorted(rows, key=lambda row: (row["ref"]["host"], row["ref"]["session_id"])):
        base = row["label"].casefold()
        if qualified[base] > 1:
            while True:
                numbers[base] += 1
                label = f"{row['label']}, session {numbers[base]}"
                if label.casefold() not in occupied:
                    row["label"] = label
                    occupied.add(label.casefold())
                    break
    rows.sort(
        key=lambda row: (
            not row["waiting"],
            row["stale"],
            row["label"].casefold(),
            row["ref"]["host"],
            row["ref"]["session_id"],
        )
    )
    return Overview(
        sessions=rows if include_quiet else [row for row in rows if row["waiting"]],
        offline=sorted(offline, key=lambda host: host["host"]),
        waiting_now=sum(row["waiting"] and not row["stale"] for row in rows),
        other_sessions=sum(not row["waiting"] for row in rows),
    )


def _state(standing: WireStanding) -> str:
    match standing:
        case HeldDialog(asks=asks):
            return {
                "permission": "waiting for permission",
                "question": "waiting for an answer",
                "plan": "waiting for plan approval",
            }[asks]
        case StatusDialog(reason=reason):
            return spoken(AtDialog(reason))
        case AtWork():
            return spoken(Working(None))
        case UnknownStanding(kind=kind):
            return f"unrecognized standing ({kind})"
        case _:
            return spoken(standing)


type ReadDetail = Callable[[SessionRef], Awaitable[Mapping[str, object]]]


def session_ref(host: str, session_id: str) -> SessionRef:
    return SessionRef(host=host_name(host), session_id=Payload({"session_id": session_id}).session_id())


class DetailHost(Protocol):
    def admitted_at(self, host: HostName, epoch: int) -> bool: ...
    def read_at(self, host: HostName, session: SessionId, epoch: int) -> Awaitable[Detail | Unavailable]: ...


def selected_reader(registry: HostRegistry, hosts: DetailHost, clock: Clock) -> ReadDetail:
    """The hub's one qualified session read for the phone and the voice."""

    async def read(ref: SessionRef) -> Mapping[str, object]:
        host, session = ref["host"], ref["session_id"]
        absent = {"ref": ref, "kind": "absent", "text": "This session is unavailable on this host."}
        seen = registry.locate(host, session)
        if seen is None or not hosts.admitted_at(host, seen[0].epoch):
            return absent
        connection, original = seen
        detail = (
            Unavailable("The host is offline.")
            if isinstance(connection, Disconnected)
            else await hosts.read_at(host, session, connection.epoch)
        )
        # A read can outlive its session, enrollment, or connection. Only facts still admitted may leave the hub.
        current = registry.locate(host, session)
        if current is None or not hosts.admitted_at(host, current[0].epoch):
            return absent
        link, observed = current
        if link.epoch != connection.epoch:
            detail = Unavailable("The host reconnected during the read.")
        elif original.membership != observed.membership or not original.session.same_choice(observed.session):
            return absent
        stale = isinstance(link, Disconnected)
        result: dict[str, object] = {
            "ref": ref,
            "membership": observed.membership,
            "state": _state(observed.session.standing),
            "observed_at": observed.heard.isoformat(),
            "stale": stale,
        }
        if stale:
            return {
                **result,
                "kind": "stale",
                "text": "The host is offline. Only its last observed standing is available.",
            }
        if isinstance(detail, Unavailable):
            return {**result, "kind": "unavailable", "text": detail.why}
        if detail.membership is not None:
            result["host_membership"] = detail.membership
        if detail.permission_request is not None:
            result["permission_request"] = detail.permission_request
            result["host_epoch"] = link.epoch
        return {**result, "kind": detail.kind, "text": detail.text, "read_at": clock.wall().isoformat()}

    return read
