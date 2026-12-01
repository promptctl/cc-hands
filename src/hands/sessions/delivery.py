"""Whether what a host's sessions do reaches its hub: decided by the host agent alone, from each attempt to reach the
hub and how each connection ended, and written in its heartbeat.

[LAW:one-source-of-truth] a hub that said it stopped is hands off, and silent, as is one that said it is starting again,
for as long as a start takes; anything else that keeps a host's sessions from the hub is a failure, which each of their
hooks says. It lives below the agent, beside the heartbeat, because the heartbeat writes it and the shim reads that.
"""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta

from hands.sessions.hostreport import CloseCode, Closed, Unsent
from hands.sessions.payload import Payload, Rejected

# How long a hub that said it is starting again is waited on, quiet, before nothing answering is a failure.
RESTART_SECONDS = 30.0
# How long a connection the hub admitted stands before its drop is the network's: one that drops sooner never delivered,
# and is an attempt that failed.
STOOD_SECONDS = 20.0


@dataclass(frozen=True)
class Connecting:
    """An attempt to reach the hub is under way, and nothing says the hub is off."""


@dataclass(frozen=True)
class Reached:
    """The hub admitted this host at `since`, and reads what it reports. A connection that drops before it stands
    delivered nothing, so should this one, nothing this host reported has reached a hub since `unreached_since`: when
    the hub was first unreached, for an admission that ends that, or else the admission itself."""

    since: datetime
    unreached_since: datetime


@dataclass(frozen=True)
class HubStopped:
    """The hub said it stopped: hands is off. A hub that cannot be reached since says nothing more than that."""

    since: datetime


@dataclass(frozen=True)
class HubRestarting:
    """The hub said it is starting again, at `since`: off while it does, for RESTART_SECONDS at most."""

    since: datetime


@dataclass(frozen=True)
class Unreached:
    """What this host's sessions do reaches no hub, since `since`, for `why`."""

    why: str
    since: datetime


Delivery = Connecting | Reached | HubStopped | HubRestarting | Unreached


@dataclass(frozen=True)
class Admitted:
    """The hub took this host's connection."""


@dataclass(frozen=True)
class NotAdmitted:
    """Something answered at the hub's address and refused this host: no token it holds, or not the hub this host
    joined."""

    why: str


@dataclass(frozen=True)
class NoAnswer:
    """Nothing answered at the hub's address."""

    why: str


# Closed: an admitted connection ended.
Attempt = Admitted | NotAdmitted | NoAnswer | Closed


def delivered(before: Delivery, seen: Attempt, at: datetime) -> Delivery:
    """Where delivery stands after `seen`, at `at`."""
    match seen, before:
        case Admitted(), Unreached(since=since):
            return Reached(at, since)
        case Admitted(), _:
            return Reached(at, at)
        case NoAnswer(), HubStopped():
            # A hub that said it stopped is expected to answer nothing until it starts again.
            return before
        case NoAnswer(), HubRestarting(since=since) if at - since < timedelta(seconds=RESTART_SECONDS):
            return before
        case NoAnswer(why=why), HubRestarting(since=since):
            return Unreached(
                f"the hub said it was starting again, and has not for {RESTART_SECONDS:.0f}s: {why}", since
            )
        case NotAdmitted(why=why) | NoAnswer(why=why), Unreached(since=since):
            return Unreached(why, since)
        case NotAdmitted(why=why) | NoAnswer(why=why), _:
            return Unreached(why, at)
        case Closed(code=Unsent.ABNORMAL_CLOSURE, reason=reason), Reached(
            since=since, unreached_since=unreached_since
        ) if at - since < timedelta(seconds=STOOD_SECONDS):
            # [LAW:no-silent-failure] whatever drops each connection as it is made, a host that made each again at once
            # would deliver nothing, forever, and never say so, nor that it has not for as long as it has not.
            return Unreached(
                f"the connection the hub admitted dropped before it stood {STOOD_SECONDS:.0f}s: {reason}",
                unreached_since,
            )
        case Closed(code=code, reason=reason), _:
            return _closed(code, reason, at)


def _closed(code: int, reason: str, at: datetime) -> Delivery:
    """[LAW:single-enforcer] a connection's end, read by its code alone: its reason is said, never read for a meaning."""
    match code:
        case CloseCode.STOPPED:
            return HubStopped(at)
        case CloseCode.RESTARTING:
            return HubRestarting(at)
        case Unsent.ABNORMAL_CLOSURE:
            # A connection that stood, and dropped, is made again at once: only an attempt that fails says the hub is
            # unreached.
            return Connecting()
        case CloseCode.REFUSED:
            return Unreached(f"the hub refused to start: {reason}", at)
        case CloseCode.UNENROLLED:
            return Unreached(f"the hub ended this host's connection: {reason}", at)
        case CloseCode.REPLACED:
            # This host makes one connection at a time, and reads none it gave up on: another machine joined as it.
            return Unreached(
                f"another connection as this host replaced this one, as a second machine joined with its code would: {reason}",
                at,
            )
        case CloseCode.INVALID_FRAME_PAYLOAD_DATA:
            return Unreached(f"the hub could not read what this host sent: {reason}", at)
        case CloseCode.UNSUPPORTED_DATA:
            return Unreached(reason, at)
        case CloseCode.INTERNAL_ERROR:
            return Unreached(f"the hub failed: {reason}", at)
        case CloseCode.GOING_AWAY:
            # No hub of this hands ends a connection so, but what serves it may as it shuts down, unsaying how.
            return Unreached(f"the hub went away: {reason}", at)
        case _:
            return Unreached(
                f"the hub closed this host's connection with a code this hands does not know ({code}): {reason}", at
            )


def undelivered(delivery: Delivery) -> str | None:
    """Why a hook posted to this host goes no further, or None while it does, or waits on a hub that is off."""
    match delivery:
        case Unreached(why=why):
            return why
        case Connecting() | Reached() | HubStopped() | HubRestarting():
            return None


def delivery_fields(delivery: Delivery) -> dict[str, object]:
    match delivery:
        case Connecting():
            return {"state": "connecting"}
        case Reached(since=since, unreached_since=unreached_since):
            return {"state": "reached", "since": since.isoformat(), "unreached_since": unreached_since.isoformat()}
        case HubStopped(since=since):
            return {"state": "hub-stopped", "since": since.isoformat()}
        case HubRestarting(since=since):
            return {"state": "hub-restarting", "since": since.isoformat()}
        case Unreached(why=why, since=since):
            return {"state": "unreached", "why": why, "since": since.isoformat()}


def parse_delivery(value: object, instant: Callable[[str], datetime]) -> Delivery:
    fields = Payload.of(value, "a delivery")
    match fields.text("state"):
        case "connecting":
            return Connecting()
        case "reached":
            return Reached(instant(fields.text("since")), instant(fields.text("unreached_since")))
        case "hub-stopped":
            return HubStopped(instant(fields.text("since")))
        case "hub-restarting":
            return HubRestarting(instant(fields.text("since")))
        case "unreached":
            return Unreached(fields.text("why"), instant(fields.text("since")))
        case other:
            raise Rejected(
                f"a delivery is connecting, reached, hub-stopped, hub-restarting, or unreached, not {other!r}"
            )
