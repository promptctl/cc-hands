"""Claude Code's status of each live session, read from the file it keeps for the session, and heard each time it is set.

[LAW:parse-dont-validate] the one reader of that file: past parse_report, a status is a core.status.Report, and nothing
asks again whether the file said something this version knows.
"""

from collections.abc import Callable, Collection, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import get_args

from loguru import logger

from hands.core.events import StatusReported
from hands.core.session import Instant, Membership, Session, SessionId, status_stamp
from hands.core.standing import NotReported, standing_of
from hands.core.status import Busy, Idle, Reason, Report, Shell, Stamp, Status, Unknown, UnknownReason, Waiting
from hands.sessions.payload import Payload, Rejected

# The waitingFor reasons this version knows, by the name the file gives them.
_REASONS: dict[str, Reason] = {reason: reason for reason in get_args(Reason)}


def status_file(membership: Membership) -> Path:
    """Where Claude Code keeps the session's status: `sessions/<pid>.json` in the config directory the session runs
    under, which holds its transcript at `projects/<project>/<session>.jsonl`. Found from the transcript, not
    from this process's CLAUDE_CONFIG_DIR, because each session may have been started under its own."""
    if len(membership.transcript.parents) < 3:
        raise Rejected(f"the transcript {membership.transcript} is not in a config directory's projects")
    return membership.transcript.parents[2] / "sessions" / f"{membership.pid}.json"


def parse_report(membership: Membership, raw: bytes) -> Report | None:
    """The status the file sets for the member's session, None while it sets none yet, refused if the file speaks for
    another process or session. Claude Code writes the file as it registers the session and sets the first status once the
    session is up (docs/claude-code-behavior.md), and its own reader passes over a session with none: until then there is
    nothing set to hear."""
    record = Payload.parse(raw)
    # A pid is handed out again, and a process that /clears or resumes holds a new session: the file is only this
    # session's while it names both.
    if (pid := record.integer("pid")) != membership.pid:
        raise Rejected(f"the status file names pid {pid}, not the session's {membership.pid}")
    if (held := record.text("sessionId")) != membership.id:
        raise Rejected(f"the status file of pid {pid} is for session {held} now")
    match record.optional_text("status"):
        case None:
            return None
        case name:
            return Report(_status(record, name), Stamp(record.integer("statusUpdatedAt")))


def _status(record: Payload, name: str) -> Status:
    match name:
        case "idle":
            return Idle()
        case "busy":
            return Busy()
        case "shell":
            return Shell()
        case "waiting":
            reason = record.text("waitingFor")
            return Waiting(_REASONS.get(reason) or UnknownReason(reason))
        case other:
            return Unknown(other)


# How long a session's status may go unread, once hands tells more of it than that it is not reported yet, before that is
# said. By then Claude Code has set a status: it sets busy before a prompt's hooks run, and a session exiting runs its end
# hook within a second of removing the file (docs/claude-code-behavior.md). A status unread for twice that is a status
# hands does not have.
UNREAD_SECONDS = 2.0


@dataclass(frozen=True)
class _Unread:
    """A process whose status has not been read since `since`, the first read without one that found the session standing
    as more than not reported yet; not yet said."""

    since: Instant


@dataclass(frozen=True)
class _Said:
    """A process whose status went unread for UNREAD_SECONDS and was said, not said again until its status is read."""


class Statuses:
    """Since when each live session's process has gone without its status being read, so that is said once it outlives
    UNREAD_SECONDS."""

    def __init__(self, clock: Callable[[], Instant]) -> None:
        # [LAW:effects-at-boundaries] the registry's one clock, as a hook is stamped from when it arrives.
        self._clock = clock
        # By the process, as the file and the status it sets are a pid's: a session resumed in another starts with none
        # read, as at any start.
        self._unread: dict[Membership, _Unread | _Said] = {}

    def read(
        self, live: Collection[SessionId], session: Callable[[SessionId], Session | None]
    ) -> Iterator[StatusReported]:
        """A report for each live session whose status was set since the one the registry holds.

        [LAW:no-ambient-temporal-coupling] each file is read only as its report is asked for, from the registry as it
        stands then, so one applied at once is the status the session has now: no hook can be applied between the read
        and the report, as one could while an earlier session's report is applied.
        """
        self._unread = {member: unread for member, unread in self._unread.items() if member.id in live}
        for id in live:
            match session(id):
                case Session() as now if (reported := self._read(now)) is not None:
                    yield reported
                case _:
                    # Ended while the one before was applied, or with nothing set since.
                    pass

    def _read(self, session: Session) -> StatusReported | None:
        member = session.membership
        try:
            path = status_file(member)
            report = parse_report(member, path.read_bytes())
        except FileNotFoundError:
            if status_stamp(session.state) is not None:
                # Claude Code removes the file it kept as its process exits, then runs the end hook, which lands within a
                # second (docs/claude-code-behavior.md); a process killed before its hook runs is found dead by the sweep.
                # Only a file never read is a status hands cannot have.
                return None
            return self._unheard(session, f"Claude Code keeps no status for it at {status_file(member)}")
        except (Rejected, OSError) as error:
            return self._unheard(session, f"its status file is refused: {error}")
        if report is None:
            return self._unheard(session, f"its status file at {path} sets no status")
        self._unread.pop(member, None)
        # [LAW:one-source-of-truth] edge-triggered on the stamp the registry holds, not a copy kept here: a status the
        # registry let go of is heard again. [LAW:no-ambient-temporal-coupling] the stamp, not the status, so an idle,
        # busy, idle between two reads is still a status set, and still heard.
        if status_stamp(session.state) == report.stamp:
            return None
        _unknown(member, report.status)
        return StatusReported(member.id, report, self._clock())

    def _unheard(self, session: Session, why: str) -> None:
        # [LAW:no-silent-failure] said as an error, since the status is what ends a turn no Stop ends: without it a turn
        # stopped at the keyboard runs on until one does. Claude Code sets no status until the session is up, however long
        # that takes (docs/claude-code-behavior.md), and [LAW:one-source-of-truth] while hands tells of the session as not
        # reported yet, no status read, no turn open and no dialog held, it tells nothing a status would correct: the wait
        # begins once it tells more. [LAW:no-ambient-temporal-coupling] said once the status has gone unread for
        # UNREAD_SECONDS from then by the clock, whatever the reason on each read and however the session stood since, not
        # after a count of reads: a file caught half rewritten is whole well within it, at any period. Said once, with the
        # reason that outlived it.
        member, now = session.membership, self._clock()
        match self._unread.get(member), standing_of(session):
            case None, NotReported():
                logger.debug(f"session {member.id} is not reported yet: {why}")
            case None, _:
                self._unread[member] = _Unread(now)
            case _Unread(since=since), _ if now - since >= UNREAD_SECONDS:
                self._unread[member] = _Said()
                logger.error(
                    f"no status for session {member.id} in {now - since:.1f}s: {why}, so its transcript is read only when a Stop tells a turn, and a turn stopped with Escape or gone on under a queued message is not heard"
                )
            case _Unread() | _Said(), _:
                pass


def _unknown(member: Membership, status: Status) -> None:
    # [LAW:no-silent-failure] a status this version does not know is passed on as unknown and said, never taken for another.
    match status:
        case Unknown(name=name) | Waiting(reason=UnknownReason(name=name)):
            logger.warning(f"session {member.id} reports a status hands does not know: {name!r}")
        case Idle() | Busy() | Waiting() | Shell():
            pass
