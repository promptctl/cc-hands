"""What a session host tells its hub: each session live there as it stands, in three messages, and the codes either end
closes their connection with.

[LAW:one-source-of-truth] both ends of the wire are here: a host's Reporter writes with `encoded`, and the hub's Listener
reads with `decoded`, so what one sends is what the other reads.

A host reports how each of its sessions stands, never what its hooks said: a standing is computed where its every input
is, the session's hooks, Claude Code's status file and transcripts, and the process table, all of them on the host. What
a dialog asks in full, and what a turn is doing, are read on the host itself.
"""

import json
import re
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Literal, NewType, get_args

from hands.core.session import Blocker, Held, Permission, Plan, Question, RequestId, Session, SessionId
from hands.core.standing import (
    AtDialog,
    AtRest,
    Delegating,
    NotReported,
    ShellRunning,
    Standing,
    UnknownStatus,
    Working,
    standing_of,
)
from hands.core.status import Reason, UnknownReason, reason_named
from hands.sessions.payload import Payload, Rejected, one_of

HostName = NewType("HostName", str)

# One DNS label (RFC 1123): what a host is named by on its network, and the only name a hub enrolls.
_LABEL = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")


def host_name(text: str) -> HostName:
    """A host's name, lowercased, as a hub enrolls it; raises Rejected for anything but one DNS label.

    [LAW:parse-dont-validate] a name is the hub's store's file name and the Listener's path segment, so nothing else
    is ever one."""
    lowered = text.lower()
    if not _LABEL.fullmatch(lowered):
        raise Rejected(f"a host's name is one DNS label: letters, digits, and hyphens within, at most 63: {text!r}")
    return HostName(lowered)


# What a held dialog waits on: an answer to a permission, to a question, or to a plan.
Asks = Literal["permission", "question", "plan"]


@dataclass(frozen=True)
class HeldDialog:
    """At a dialog whose PermissionRequest hook its host holds open: the kind of answer it waits on, and the request an
    answer names."""

    asks: Asks
    request: RequestId


@dataclass(frozen=True)
class StatusDialog:
    """At a dialog Claude Code's status says it waits at, whose hook its host holds none of."""

    reason: Reason | UnknownReason


@dataclass(frozen=True)
class AtWork:
    """A turn runs; what it is doing is read on its host."""


@dataclass(frozen=True)
class UnknownStanding:
    """A standing a newer hands reported, kept by its kind: the session is live, and stands in a way this hands cannot
    say."""

    kind: str


# How a host of this hands reports a session stands.
HostStanding = HeldDialog | StatusDialog | AtWork | Delegating | ShellRunning | AtRest | NotReported | UnknownStatus
# [LAW:types-are-the-program] a standing as the wire carries it: what a host reports, or, read only, a newer hands' one.
WireStanding = HostStanding | UnknownStanding


def host_standing(standing: Standing) -> HostStanding:
    """How a session stands, as its host reports it: [LAW:one-source-of-truth] `standing_of`'s standing, less what is
    read on the host."""
    match standing:
        case AtDialog(by=by):
            return _dialog(by)
        case Working():
            return AtWork()
        case Delegating() | ShellRunning() | AtRest() | NotReported() | UnknownStatus():
            return standing


def _dialog(by: Held | Reason | UnknownReason) -> HeldDialog | StatusDialog:
    match by:
        case Held(on=on, request=request):
            return HeldDialog(_asks(on), request)
        case _:
            return StatusDialog(by)


def _asks(on: Blocker) -> Asks:
    match on:
        case Permission():
            return "permission"
        case Question():
            return "question"
        case Plan():
            return "plan"


@dataclass(frozen=True)
class HostSession:
    """A live session as its host reports it: where it works, the name it goes by, and how it stands. Its process, its
    transcript, and its terminal are its host's, and never leave it."""

    id: SessionId
    cwd: Path
    name: str | None
    standing: WireStanding
    # Older hosts report no generation. New ones use the same value as Detail.membership.
    generation: str | None = None

    def same_choice(self, other: "HostSession") -> bool:
        """Activity can change between an offer and its answer. The named session cannot."""
        return (self.id, self.cwd, self.name, self.generation) == (other.id, other.cwd, other.name, other.generation)


def host_session(session: Session, name: str | None) -> HostSession:
    return HostSession(
        session.membership.id, session.membership.cwd, name, host_standing(standing_of(session)), str(session.generation)
    )


@dataclass(frozen=True)
class HostSnapshot:
    """Every session live on the host, as each stands: all a hub holds of the host is this and what came after it."""

    sessions: tuple[HostSession, ...]


@dataclass(frozen=True)
class SessionUpdate:
    """One session as it stands since a change: new to the hub, or in place of what it held of it."""

    session: HostSession


@dataclass(frozen=True)
class SessionEnded:
    """A session its host no longer holds live."""

    session: SessionId


HostMessage = HostSnapshot | SessionUpdate | SessionEnded


def encoded(message: HostMessage) -> str:
    """The message as a host sends it: one JSON text frame."""
    match message:
        case HostSnapshot(sessions=sessions):
            fields: dict[str, object] = {"kind": "snapshot", "sessions": [_session_fields(each) for each in sessions]}
        case SessionUpdate(session=session):
            fields = {"kind": "update", "session": _session_fields(session)}
        case SessionEnded(session=session):
            fields = {"kind": "ended", "session_id": session}
    return json.dumps(fields)


def decoded(frame: str) -> HostMessage:
    """A frame as a hub reads it; raises Rejected, saying what is wrong, for a frame not in the wire's shape.

    [LAW:parse-dont-validate] a standing a newer hands reports is read as UnknownStanding; any other fault, a kind of
    message this hands does not read among them, is not the wire's shape, and none of the frame is read."""
    return report_from(Payload.parse(frame.encode()))


def report_from(fields: Payload) -> HostMessage:
    match fields.text("kind"):
        case "snapshot":
            sessions = tuple(_session(each) for each in fields.items("sessions"))
            ids = [each.id for each in sessions]
            if len(set(ids)) < len(ids):
                raise Rejected(f"a snapshot holds each session once: {ids}")
            return HostSnapshot(sessions)
        case "update":
            return SessionUpdate(_session(fields.mapping("session")))
        case "ended":
            return SessionEnded(fields.session_id())
        case other:
            raise Rejected(f"a message is a snapshot, an update, or an end, not {other!r}")


def _session_fields(session: HostSession) -> dict[str, object]:
    return {
        "session_id": session.id,
        "cwd": str(session.cwd),
        "name": session.name,
        "standing": _standing_fields(session.standing),
        **({"generation": session.generation} if session.generation is not None else {}),
    }


def _session(value: object) -> HostSession:
    fields = Payload.of(value, "a session")
    cwd = fields.text("cwd")
    if not cwd:
        # Path("") is PosixPath("."): a session would be said to work wherever the hub runs.
        raise Rejected("a session says where it works")
    return HostSession(
        fields.session_id(), Path(cwd), fields.optional_text("name"), _standing(fields.mapping("standing")),
        fields.optional_text("generation"),
    )


def standing_kind(standing: WireStanding) -> str:
    """[LAW:domain-language] a standing's one name: the wire's, which every event that names a standing says too."""
    return _standing_parts(standing)[0]


def _standing_fields(standing: WireStanding) -> dict[str, object]:
    kind, fields = _standing_parts(standing)
    return {"kind": kind, **fields}


def _standing_parts(standing: WireStanding) -> tuple[str, dict[str, object]]:
    match standing:
        case HeldDialog(asks=asks, request=request):
            return "held-dialog", {"asks": asks, "request": request}
        case StatusDialog(reason=UnknownReason(name=name)):
            return "status-dialog", {"reason": name}
        case StatusDialog(reason=reason):
            return "status-dialog", {"reason": reason}
        case AtWork():
            return "at-work", {}
        case Delegating(agents=agents):
            return "delegating", {"agents": agents}
        case ShellRunning():
            return "shell-running", {}
        case AtRest():
            return "at-rest", {}
        case NotReported():
            return "not-reported", {}
        case UnknownStatus(name=name):
            return "unknown-status", {"name": name}
        case UnknownStanding(kind=kind):
            # Said again as it was heard: a hub that passes on what a newer host reported passes on its kind.
            return kind, {}


def _standing(value: object) -> WireStanding:
    fields = Payload.of(value, "a standing")
    match fields.text("kind"):
        case "held-dialog":
            request = fields.text("request")
            if not request:
                raise Rejected("a held dialog names the request an answer would name")
            return HeldDialog(one_of(fields.text("asks"), get_args(Asks), "a held dialog's asks"), RequestId(request))
        case "status-dialog":
            return StatusDialog(reason_named(fields.text("reason")))
        case "at-work":
            return AtWork()
        case "delegating":
            agents = fields.integer("agents")
            if agents < 1:
                raise Rejected(f"a delegating session has a subagent out, not {agents}")
            return Delegating(agents)
        case "shell-running":
            return ShellRunning()
        case "at-rest":
            return AtRest()
        case "not-reported":
            return NotReported()
        case "unknown-status":
            return UnknownStatus(fields.text("name"))
        case "":
            # No hands names a standing so: what reads as a newer one's is a kind of its own.
            raise Rejected("a standing names its kind")
        case kind:
            return UnknownStanding(kind)


class CloseCode(IntEnum):
    """The codes a host or its hub closes their connection with: RFC 6455's, by its names (7.4.1), and, in the range it
    keeps for applications, each way a hub ends that its hosts act on, so no host reads the close's reason for a meaning."""

    GOING_AWAY = 1001  # a host's agent stopping
    UNSUPPORTED_DATA = 1003  # a host was sent a frame by its hub, which no hub of this hands sends
    INVALID_FRAME_PAYLOAD_DATA = 1007  # a frame not in the wire's shape, whose fault the reason says
    INTERNAL_ERROR = 1011  # the end that closed failed, as the reason says
    STOPPED = 4000  # the hub stopped: hands is off
    RESTARTING = 4001  # the hub is starting again
    REFUSED = 4002  # the hub refused to start, for the reason it gives
    UNENROLLED = 4003  # the host's enrollment was removed or made again
    REPLACED = 4004  # a later connection as the same host replaced this one


class Unsent(IntEnum):
    """The codes RFC 6455 keeps for an end to read a connection by, and forbids in a close frame."""

    ABNORMAL_CLOSURE = 1006  # it ended with no close frame: a drop, or a peer found dead


# A close frame's reason is at most 123 bytes of UTF-8 (RFC 6455, 5.5.1).
_REASON_BYTES = 123


@dataclass(frozen=True)
class Closing:
    """A close either end sends: one of this hands' codes, never one RFC 6455 forbids in a close frame, and its reason,
    cut as it is made to what one close frame carries, never within a character.

    [LAW:single-enforcer] the one place a close frame's rules are kept, so no end can be asked to send one that breaks
    them."""

    code: CloseCode
    reason: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "reason", self.reason.encode()[:_REASON_BYTES].decode(errors="ignore"))


@dataclass(frozen=True)
class Closed:
    """How a connection ended: the code and reason of its close frame, whatever code its peer sent, or ABNORMAL_CLOSURE and
    what ended it."""

    code: int
    reason: str


def closed_by(closing: Closing) -> Closed:
    """How a connection ended that `closing` ended."""
    return Closed(closing.code, closing.reason)


# The closes that say an end was at fault: a frame it should not have sent, or its own failure.
_FAULTS = frozenset({CloseCode.UNSUPPORTED_DATA, CloseCode.INVALID_FRAME_PAYLOAD_DATA, CloseCode.INTERNAL_ERROR})


def faulted(closed: Closed) -> bool:
    """[LAW:single-enforcer] whether a connection ended on a fault, either end's, by its code alone."""
    return closed.code in _FAULTS


def dropped(why: str) -> Closed:
    """A connection that ended with no close frame, for `why`."""
    return Closed(Unsent.ABNORMAL_CLOSURE, why)


def failed(error: BaseException) -> Closing:
    """[LAW:one-source-of-truth] how the hub closes a connection as work of its own raises `error`."""
    return Closing(CloseCode.INTERNAL_ERROR, f"{type(error).__name__}: {error}")
