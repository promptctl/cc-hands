"""The heartbeat file: what the hands holding the home last said about itself, and what a reader can conclude from it.

The hands holding the home is the file's only writer, `hands run` or a host's agent, `hands host`, and the file says
which. `hands status` and the menu-bar indicator only read it, so there is one clock that says whether hands is up. It lives
below the daemon, and imports only the standard library and hands' data modules.
"""

import json
import sys
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Literal, get_args

from hands.clock import Clock
from hands.core.stopfailure import LOGIN_EXPIRED_SAID
from hands.sessions.delivery import (
    Connecting,
    Delivery,
    HubRestarting,
    HubStopped,
    Reached,
    Unreached,
    delivery_fields,
    parse_delivery,
)
from hands.sessions.files import replace_whole
from hands.sessions.payload import Payload, Rejected, one_of
from hands.sessions.processes import Processes, parse_pid, still_running
from hands.voice.listening import PHONE_MODES, ListeningMode, PhoneListeningMode, parse_listening_mode

# Where a hands is in its life: starting until it runs, a run until Pipecat reports its pipeline started; stopped only
# in the last heartbeat of one told to stop.
Lifecycle = Literal["starting", "running", "stopped"]


@dataclass(frozen=True)
class Refusal:
    """The last heartbeat of a start hands refused: it never ran, for `reason`."""

    reason: str


# How often the daemon rewrites the file.
HEARTBEAT = timedelta(seconds=2)
# A reader that has missed this many heartbeats in a row calls the daemon unresponsive.
MISSED_BEATS = 3
# The heartbeat periods a reader believes, in milliseconds: anything past an hour would say nothing about liveness.
PERIODS_MS = range(1, 3_600_001)


# Every way hands writes that it is running degraded.
DegradationKind = Literal["no-microphone", "export", "login-expired", "audio-off", "history-gap"]
KINDS: tuple[DegradationKind, ...] = get_args(DegradationKind)


@dataclass(frozen=True)
class Degradation:
    """One way an up daemon is running degraded: what it is, and the words it is said in."""

    # [LAW:one-type-per-behavior] each degradation is a value of this type, and the heartbeat carries its words: a reader
    # says a new one as written, and learns of it no other way. The kind is for a reader that acts on one, as `hands
    # check` acts on an expired login; None for one whose kind this reader does not know, or that names none.
    kind: DegradationKind | None
    brief: str  # a few words for the menu bar, after "hands"
    said: str  # the whole of it, after "hands is up but"


NO_MICROPHONE = Degradation("no-microphone", "can't hear", "cannot hear, as there is no microphone")
HISTORY_CLEANUP = Degradation(None, "history cleanup", "couldn’t remove older history. Check folder access")
HISTORY_GAP = Degradation("history-gap", "history incomplete", "couldn’t save some recent history")
LOGIN_EXPIRED = Degradation("login-expired", "brain's login expired", LOGIN_EXPIRED_SAID)
# What a host's agent that reaches no hub is degraded by: never written, but read from where its delivery stands.
UNREACHED = Degradation(
    None, "hub unreached", "reports its sessions to no hub, so what their hooks tell it goes no further"
)


DeskOutcome = Literal["captured", "answered", "offline", "failed", "interrupted"]


@dataclass(frozen=True)
class DeskTurn:
    """The latest right Shift clip and its model result. Contains no audio, transcript or account details."""

    number: int
    opened: float
    outcome: DeskOutcome = "captured"

    @classmethod
    def read(cls, fields: Payload) -> "DeskTurn | None":
        if fields.fields.get("desk_turn") is None:
            return None
        turn = Payload(fields.mapping("desk_turn"))
        return cls(
            turn.integer("number"), turn.number("opened"),
            one_of(turn.text("outcome"), get_args(DeskOutcome), "desk turn outcome"),
        )


@dataclass(frozen=True)
class Run:
    """What `hands run` says of itself that only a hands that hears and speaks can."""

    last_audio_out: datetime | None
    listening: bool  # a turn is open: the gate's, by whatever trigger opened it
    degraded: tuple[Degradation, ...]  # each way it is running degraded, in the order the daemon found them
    mode: ListeningMode = "off"
    desk_turn: DeskTurn | None = None
    at_phone: PhoneListeningMode | None = None  # The desk mode is retained across a call.


@dataclass(frozen=True)
class HostAgent:
    """What a host's agent, `hands host`, says of itself: it runs this host's session parts and reports them to its
    hub, and hears and says nothing."""

    # The hub it reports to, at the address it reaches it by; None for an agent that could read none this home joined.
    hub: str | None
    # Whether what this host's sessions do reaches that hub: an agent that starts again on it starts where this left it.
    delivery: Delivery


# [LAW:types-are-the-program] a heartbeat says which hands wrote it, and what only that hands says is in its part.
Writer = Run | HostAgent


@dataclass(frozen=True)
class Status:
    """What the hands holding the home last said of itself."""

    pid: int
    started_at: datetime
    written_at: datetime
    heartbeat: timedelta
    lifecycle: Lifecycle | Refusal
    live_sessions: int
    # The Python environment the hands runs from, its sys.prefix, and a run starts again on when restarted; None from a
    # hands from before it said.
    runs_from: Path | None
    writer: Writer


def encode(status: Status) -> str:
    match status.writer:
        case Run(last_audio_out=last_audio_out, listening=listening, degraded=degraded, mode=mode, desk_turn=turn):
            # A run's file keeps the keys a hands from before agents reads it by.
            own: dict[str, object] = {
                "writer": "run",
                **_lifecycle_fields("pipeline", status.lifecycle),
                "last_audio_out": None if last_audio_out is None else last_audio_out.isoformat(),
                "listening": listening,
                "mode": mode,
                "degraded": [{"kind": each.kind, "brief": each.brief, "said": each.said} for each in degraded],
            }
            if status.writer.at_phone is not None:
                own["at_phone"] = status.writer.at_phone
            if turn is not None:
                own["desk_turn"] = {"number": turn.number, "opened": turn.opened, "outcome": turn.outcome}
        case HostAgent(hub=hub, delivery=delivery):
            own = {
                "writer": "host",
                **_lifecycle_fields("lifecycle", status.lifecycle),
                "hub": hub,
                "delivery": delivery_fields(delivery),
            }
    return json.dumps(
        {
            "pid": status.pid,
            "started_at": status.started_at.isoformat(),
            "written_at": status.written_at.isoformat(),
            "heartbeat_ms": round(status.heartbeat.total_seconds() * 1000),
            "live_sessions": status.live_sessions,
            "runs_from": None if status.runs_from is None else str(status.runs_from),
            **own,
        },
        indent=2,
    )


def parse(raw: bytes) -> Status:
    """The file's contents, parsed once into a Status, or refused with what was wrong."""
    # [LAW:parse-dont-validate] every reader of the heartbeat goes through here.
    fields = Payload.parse(raw)
    runs_from = fields.optional_text("runs_from")
    # What every writer says is read first, in the order the file says it: a file refused is refused for its first fault.
    pid = parse_pid(fields.integer("pid"))
    started_at = _instant(fields.text("started_at"))
    written_at = _instant(fields.text("written_at"))
    period = _period(fields.integer("heartbeat_ms"))
    lived, writer = _written(fields)
    return Status(
        pid,
        started_at,
        written_at,
        period,
        lived,
        fields.integer("live_sessions"),
        None if runs_from is None else Path(runs_from),
        writer,
    )


def _written(fields: Payload) -> tuple[Lifecycle | Refusal, Writer]:
    """How the hands that wrote the heartbeat lives, and what only it says."""
    # A heartbeat from before an agent could write one says nothing of its writer, and is a run's.
    match fields.optional_text("writer"):
        case None | "run":
            last_audio_out = fields.optional_text("last_audio_out")
            phone = fields.optional_text("at_phone")
            lived = _lifecycle("pipeline", fields.text("pipeline"), fields.optional_text("refusal"))
            return lived, Run(
                None if last_audio_out is None else _instant(last_audio_out),
                fields.optional_flag("listening"),
                _degradations(fields),
                parse_listening_mode(fields.optional_text("mode") or "off"),
                DeskTurn.read(fields),
                None if phone is None else one_of(phone, PHONE_MODES, "phone listening mode"),
            )
        case "host":
            lived = _lifecycle("lifecycle", fields.text("lifecycle"), fields.optional_text("refusal"))
            return lived, HostAgent(fields.optional_text("hub"), parse_delivery(fields.mapping("delivery"), _instant))
        case other:
            raise Rejected(f"a heartbeat is written by a run or a host, not {other!r}")


def write(path: Path, status: Status) -> None:
    """Replace the heartbeat file whole: a reader sees the last heartbeat or this one, never half of either."""
    replace_whole(path, encode(status), 0o600)


@dataclass(frozen=True)
class Heart:
    """What every heartbeat of one run repeats, fixed when the process starts."""

    # [LAW:one-source-of-truth] the pid, start time, and period are decided once, at the process door,
    # so the heartbeat written before Pipecat loads and every one after it agree.
    path: Path
    pid: int
    started_at: datetime
    period: timedelta
    # Told of every beat written, the proof the run's loop still turns: the run's watchdog, which ends a run that stops.
    kick_watchdog: Callable[[], None]
    # The wall clock each beat is stamped on.
    clock: Clock

    def beat(
        self,
        pipeline: Lifecycle | Refusal,
        last_audio_out: datetime | None,
        live_sessions: int,
        *,
        listening: bool,
        degraded: tuple[Degradation, ...],
        mode: ListeningMode = "off",
        desk_turn: DeskTurn | None = None,
        at_phone: PhoneListeningMode | None = None,
    ) -> None:
        """A beat of the run."""
        self._beat(pipeline, live_sessions, Run(last_audio_out, listening, degraded, mode, desk_turn, at_phone))

    def host_beat(
        self, lifecycle: Lifecycle | Refusal, live_sessions: int, hub: str | None, delivery: Delivery
    ) -> None:
        """A beat of a host's agent, reporting to `hub`."""
        self._beat(lifecycle, live_sessions, HostAgent(hub, delivery))

    def _beat(self, lifecycle: Lifecycle | Refusal, live_sessions: int, writer: Writer) -> None:
        write(
            self.path,
            Status(
                self.pid,
                self.started_at,
                self.clock.wall(),
                self.period,
                lifecycle,
                live_sessions,
                Path(sys.prefix),
                writer,
            ),
        )
        # [LAW:single-enforcer] every beat, from every path that writes one, kicks the watchdog.
        self.kick_watchdog()


def read(path: Path) -> Status | None:
    """The last heartbeat, or None when no hands has written one here."""
    try:
        return parse(path.read_bytes())
    except FileNotFoundError:
        return None


@dataclass(frozen=True)
class NeverRan:
    path: Path


@dataclass(frozen=True)
class Up:
    status: Status


@dataclass(frozen=True)
class Unresponsive:
    """The process is alive but has stopped beating: its event loop is stuck."""

    status: Status


@dataclass(frozen=True)
class Down:
    status: Status


@dataclass(frozen=True)
class Stopped:
    """The last heartbeat said it was the last, of a hands told to stop: it stopped, rather than died or hung."""

    status: Status


@dataclass(frozen=True)
class Refused:
    """The last heartbeat, written at `written_at` by `writer`, said it refused to start, and why: it ended before it
    ran, rather than died or hung."""

    refusal: Refusal
    written_at: datetime
    writer: Writer


@dataclass(frozen=True)
class Unreadable:
    """There is a heartbeat file, but it cannot be read or does not parse: nothing can be said of the daemon."""

    path: Path
    reason: str


Verdict = NeverRan | Up | Unresponsive | Down | Stopped | Refused | Unreadable


def degradations(verdict: Verdict) -> tuple[Degradation, ...]:
    """What is wrong with a hands that is up, as the menu bar shows it; one that is not up says nothing of itself that
    holds now."""
    match verdict:
        case Up(status=Status(writer=Run(degraded=degraded))):
            return degraded
        case Up(status=Status(writer=HostAgent(delivery=Unreached()))):
            # [LAW:no-silent-failure] a host's agent that is up and reaches no hub reports its sessions to no one.
            return (UNREACHED,)
        case _:
            return ()


def last_said(verdict: Verdict) -> tuple[Degradation, ...]:
    """What a run that still runs last said degraded it, up or not responding: what is true of it until it restarts,
    as an expired login is (`degradations` is what holds now)."""
    match verdict:
        case (
            Up(status=Status(writer=Run(degraded=degraded)))
            | Unresponsive(status=Status(writer=Run(degraded=degraded)))
        ):
            return degraded
        case _:
            return ()


def look(processes: Processes, path: Path, now: datetime) -> Verdict:
    """What the heartbeat file says of the daemon now, by whether `processes` still runs the one that wrote it: the one
    way anything outside the daemon learns whether it is up."""
    # [LAW:single-enforcer] `hands status`, the crash check at start, and the menu-bar indicator all judge through here.
    try:
        last = read(path)
    except (Rejected, OSError) as error:
        # [LAW:no-silent-failure] an unreadable heartbeat is its own verdict, never taken for "not running".
        return Unreadable(path, str(error))
    return judge(path, last, now, alive=last is not None and running(processes, last))


def running(processes: Processes, status: Status) -> bool:
    """Whether the process that wrote the heartbeat is still running: its pid is, and not as a later process."""
    # [LAW:single-enforcer] the session sweep's own test for a reused pid. Asked of kill(pid, 0) alone, a pid that
    # went to another process after a crash or a reboot read as a daemon that had stopped responding.
    return still_running(status.pid, status.started_at.timestamp(), processes.starts({status.pid}))


def judge(path: Path, status: Status | None, now: datetime, alive: bool) -> Verdict:
    """What the last heartbeat means now, given whether its pid is still a running process: of either hands, the same."""
    if status is None:
        return NeverRan(path)
    match status.lifecycle:
        # Checked before the pid: once stopped, a running pid is a hands still cleaning up, or a stranger reusing the number.
        case "stopped":
            return Stopped(status)
        case Refusal() as refusal:
            return Refused(refusal, status.written_at, status.writer)
        case _ if not alive:
            return Down(status)
        case _ if now - status.written_at > status.heartbeat * MISSED_BEATS:
            return Unresponsive(status)
        case _:
            return Up(status)


def describe(verdict: Verdict, now: datetime) -> str:
    match verdict:
        case Unreadable(path=path, reason=reason):
            return f"hands is unknown: its heartbeat at {path} cannot be read: {reason}"
        case NeverRan(path=path):
            return f"hands has not run: there is no heartbeat at {path}"
        case Down(status=status):
            return f"{who(status.writer)} is down: its process, pid {status.pid}, is gone; its last heartbeat was {_span(now - status.written_at)} ago"
        case Unresponsive(status=status):
            return f"{who(status.writer)} is not responding: pid {status.pid} is running{_where(status)}, but its last heartbeat was {_span(now - status.written_at)} ago"
        case Stopped(status=status):
            return f"{who(status.writer)} is stopped: pid {status.pid} {_finished(status)} {_span(now - status.written_at)} ago"
        case Refused(refusal=Refusal(reason=reason), written_at=written_at, writer=writer):
            return f"{who(writer)} refused to start {_span(now - written_at)} ago: {reason}"
        case Up(status=status):
            return _up(status, now)


def _up(status: Status, now: datetime) -> str:
    match status.writer:
        case Run(last_audio_out=last_audio_out, degraded=degraded):
            heard = "never" if last_audio_out is None else f"{_span(now - last_audio_out)} ago"
            state = f"up but {_listed([each.said for each in degraded])}" if degraded else "up"
            return (
                f"hands is {state}: pid {status.pid}, up {_span(now - status.started_at)}, pipeline {status.lifecycle}, "
                f"last audio out {heard}, {live_sessions(status)}"
            )
        case HostAgent(delivery=delivery):
            return f"hands host is {_delivering(delivery, now)}: pid {status.pid}, up {_span(now - status.started_at)}, {live_sessions(status)}"


def _where(status: Status) -> str:
    match status.writer:
        case Run():
            return f", pipeline {status.lifecycle}"
        case HostAgent():
            return ""


def _finished(status: Status) -> str:
    match status.writer:
        case Run():
            return "finished its pipeline"
        case HostAgent():
            return "stopped"


def who(writer: Writer) -> str:
    """[LAW:domain-language] the hands a heartbeat's writer is, as it is said: `hands run`'s is hands, and a host's
    agent is hands host."""
    match writer:
        case Run():
            return "hands"
        case HostAgent():
            return "hands host"


# How the user starts each hands that writes a heartbeat.
RUN_STARTED = "`hands run`, in a terminal that has the Input Monitoring grant"
HOST_STARTED = "`hands host`, in a terminal"


def started_by(writer: Writer) -> str:
    """How the user starts the hands `writer` is again."""
    match writer:
        case Run():
            return RUN_STARTED
        case HostAgent():
            return HOST_STARTED


def _delivering(delivery: Delivery, now: datetime) -> str:
    match delivery:
        case Connecting():
            return "up, reaching for its hub"
        case Reached():
            return "up, reporting to its hub"
        case HubStopped(since=since):
            return f"up, and its hub stopped {_span(now - since)} ago"
        case HubRestarting(since=since):
            return f"up, and its hub began starting again {_span(now - since)} ago"
        case Unreached(why=why, since=since):
            return f"up but has not reached its hub for {_span(now - since)}: {why}"


def live_sessions(status: Status) -> str:
    return "1 live session" if status.live_sessions == 1 else f"{status.live_sessions} live sessions"


def _listed(phrases: list[str]) -> str:
    # A phrase may hold a comma of its own, so the last is set apart by ", and" even when there are two.
    return phrases[0] if len(phrases) == 1 else f"{', '.join(phrases[:-1])}, and {phrases[-1]}"


def _span(elapsed: timedelta) -> str:
    seconds = max(0, int(elapsed.total_seconds()))
    hours, rest = divmod(seconds, 3600)
    minutes, seconds = divmod(rest, 60)
    return f"{hours}h {minutes}m {seconds}s" if hours else f"{minutes}m {seconds}s" if minutes else f"{seconds}s"


def _instant(text: str) -> datetime:
    try:
        instant = datetime.fromisoformat(text)
    except ValueError as error:
        raise Rejected(f"not an ISO 8601 time: {text!r}") from error
    if instant.tzinfo is None:
        raise Rejected(f"a heartbeat time carries its zone: {text!r}")
    return instant


def _period(milliseconds: int) -> timedelta:
    if milliseconds not in PERIODS_MS:
        raise Rejected(f"heartbeat_ms {milliseconds} is not a heartbeat period")
    return timedelta(milliseconds=milliseconds)


def _degradations(fields: Payload) -> tuple[Degradation, ...]:
    # A daemon from before degradations said only whether it could not hear, as deaf; no daemon says both.
    if "deaf" in fields.fields and "degraded" in fields.fields:
        raise Rejected("a heartbeat says it cannot hear either as deaf or among its degradations, never both")
    deaf = (NO_MICROPHONE,) if fields.optional_flag("deaf") else ()
    degraded = (*(_degradation(each) for each in fields.optional_items("degraded")), *deaf)
    if len(set(degraded)) < len(degraded):
        raise Rejected(f"each degradation is said once: {degraded}")
    return degraded


def _degradation(item: object) -> Degradation:
    fields = Payload.of(item, "a degradation")
    kind = fields.optional_text("kind")
    # A kind this reader does not know is a newer hands', whose words it still says: as one of no kind, nothing it acts on.
    degradation = Degradation(kind if kind in KINDS else None, fields.text("brief"), fields.text("said"))
    if not (degradation.brief and degradation.said):
        raise Rejected(f"a degradation says what is wrong, in brief and in full: {degradation}")
    return degradation


def _lifecycle_fields(key: str, lived: Lifecycle | Refusal) -> dict[str, str]:
    match lived:
        case Refusal(reason=reason):
            return {key: "refused", "refusal": reason}
        case state:
            return {key: state}


def _lifecycle(key: str, text: str, refusal: str | None) -> Lifecycle | Refusal:
    # [LAW:parse-dont-validate] a refusal is read with its reason or not at all: a refused pipeline that names none, or a
    # reason beside a pipeline that ran, is refused here.
    match text, refusal:
        case "starting" | "running" | "stopped", None:
            return text
        case "refused", str():
            return Refusal(refusal)
        case "refused", None:
            raise Rejected(f"a refused {key} says why, in refusal")
        case _, str():
            raise Rejected(f"refusal is said only of a refused {key}, not of {text!r}")
        case other, None:
            raise Rejected(f"{key} should be starting, running, stopped, or refused, got {other!r}")
