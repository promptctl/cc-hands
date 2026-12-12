"""The hub's attention view, as the voice and the phone read it from one snapshot."""

from collections import Counter
from collections.abc import Callable
from typing import TypedDict

from hands.core.session import SessionId, identifier
from hands.core.standing import AtDialog, Working, spoken
from hands.sessions.hostregistry import Disconnected, HostView
from hands.sessions.hostreport import AtWork, HeldDialog, HostName, StatusDialog, UnknownStanding, WireStanding


class SessionRef(TypedDict):
    host: HostName
    session_id: SessionId


class Row(TypedDict):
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


def overview(hosts: tuple[HostView, ...], *, include_quiet: bool) -> Overview:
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
        if labels[row["label"].casefold()] > 1:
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
