"""The membership file: written by the daemon from what a session's hooks spooled, at its SessionStart, or at the first
hook of a session that never fired one, and its transcript rewritten by the hook that names where Claude Code moved it,
as the session enters a worktree.

The file's name is the session id, so the id is not repeated inside it.
"""

import json
from collections.abc import Collection, Mapping
from dataclasses import dataclass, replace
from pathlib import Path

from hands.core.session import Membership, SessionId
from hands.sessions.files import replace_stamped
from hands.sessions.home import Home
from hands.sessions.payload import Payload, Rejected
from hands.sessions.processes import Processes, parse_pid, still_running


def record_hook(processes: Processes, home: Home, event: str, heard: Membership, written_at: float) -> None:
    """Keep the session's file as one of its hooks says, `heard` being the session as that hook names it, and
    `written_at` when it was spooled, as its file's modification time says or later.

    [LAW:single-enforcer] the one writer of membership files, for a hook heard as it ran and one read back from the
    spool after hands was down alike.
    """
    match event:
        case "SessionStart":
            write_membership(home, heard, written_at)
        case "SessionEnd":
            # [LAW:single-enforcer] removed as the sweep removes it, only while it names the process that ended: one
            # resumed in another terminal has rewritten it, and lives on.
            successor = remove_ended_membership(home, heard)
            if successor is not None:
                raise Rejected(f"session {heard.id} resumed under pid {successor.pid} before pid {heard.pid} ended")
        case "MessageDisplay":
            # Displayed text joins no session (hands.sessions.hooks.parse_display): one hands has not heard of is joined
            # by its next hook of another kind, and what it displayed before then is behind.
            current = recorded_membership(home, heard.id)
            if current is not None and current.pid != heard.pid:
                raise Rejected(f"display from pid {heard.pid} arrived after session {heard.id} moved to pid {current.pid}")
        case _:
            match _holder_for_hook(processes, home, heard):
                case None:
                    # A session running before the plugin was installed, or before `/reload-plugins`, never fires its
                    # start hook, so its first hook of any kind is where it joins. The daemon reads this file for every
                    # hook but a start or an end [LAW:one-source-of-truth]. A file left by a dead process under this
                    # session's id names another pid, so it is replaced.
                    write_membership(home, heard, written_at)
                case Membership(id=heard.id) as recorded if (
                    not recorded.transcript.exists() and heard.transcript.exists()
                ):
                    # Claude Code renames the transcript when the session enters a worktree, and every hook after names
                    # where it is now, so the file follows it: to the transcript that is there. A background hook that
                    # fired before the rename lands late naming the path it left, which is gone, so the file names
                    # where it is however the hooks land. Only the transcript: a hook's cwd is the shell's, which a
                    # `cd` moves, and the session's project is where it started.
                    write_membership(home, replace(recorded, transcript=heard.transcript), written_at)
                case Membership(id=heard.id):
                    # The file names the transcript that is there, or nothing is there yet to name.
                    pass
                case Membership():
                    # Keyed on the process, not the session: a late hook of a session this process has since moved on
                    # from (a /clear, a resume, a /branch) writes nothing, since the newest file naming a process is the
                    # session it holds, and a write would make the old session's the newest.
                    pass


def write_membership(home: Home, membership: Membership, written_at: float) -> None:
    """Write the session's file, its modification time `written_at`: when the session's spool file was last written as
    the hook was read from it, which is when the hook was spooled, or after.

    [LAW:one-source-of-truth] the time is the spool's, not this write's: a session read back after hands was down is
    judged by when its process last spoke, so a pid since reused by a later process is never taken for it (`running`).
    An earlier hook of the file is stamped later than it spoke, and a later hook of the same file rewrites the same
    membership file, so what stands is the session as its newest hook names it, stamped when that hook spoke or after.
    """
    body = json.dumps(
        {
            "pid": membership.pid,
            "cwd": str(membership.cwd),
            "transcript_path": str(membership.transcript),
            # Written as null rather than left out, so a file from a session nobody
            # wrapped and a file written before this field existed read the same way.
            "fritter_socket": None if membership.fritter is None else str(membership.fritter),
        }
    )
    # [LAW:no-ambient-temporal-coupling] stamped before it is in place, so nothing reading it sees it with this write's time.
    replace_stamped(home.membership(membership.id), body, _READABLE, written_at)


# Read by the user's other processes as well as hands: the sweep, the CLI, the attention skill.
_READABLE = 0o644


def remove_ended_membership(home: Home, ended: Membership) -> Membership | None:
    """Remove the ended session's file. Return the successor if a different process owns the session now."""
    try:
        current = read_membership(home, ended.id)
    except Rejected:
        # Already removed by the session's end, or unreadable, which the next sweep reports.
        return None
    if current.pid != ended.pid:
        return current
    home.membership(ended.id).unlink(missing_ok=True)
    return None


@dataclass(frozen=True)
class Recorded:
    membership: Membership
    written_at: float  # wall-clock seconds: the file's modification time


def holders(records: Collection[Recorded], started: Mapping[int, float]) -> dict[int, Membership]:
    """The session each running process holds, by pid: of the files naming it, the newest.

    [LAW:single-enforcer] the one rule for which session a process holds, which the sweep judges by and `record_hook` writes by.
    """
    alive = [record for record in records if running(record, started)]
    return {record.membership.pid: record.membership for record in sorted(alive, key=lambda record: record.written_at)}


def running(record: Recorded, started: Mapping[int, float]) -> bool:
    """Whether the file's own process runs: a running pid is not enough, it must have been running when the file was written."""
    return still_running(record.membership.pid, record.written_at, started)


def _holder_for_hook(processes: Processes, home: Home, heard: Membership) -> Membership | None:
    """Only a Start can transfer a session from a process that still holds it."""
    records, _ = recorded(home)
    pids = {heard.pid}
    pids.update(record.membership.pid for record in records if record.membership.id == heard.id)
    owners = holders(records, processes.starts(pids))
    for pid, member in owners.items():
        if member.id == heard.id and pid != heard.pid:
            raise Rejected(f"session {heard.id} belongs to pid {pid}, not the hook's pid {heard.pid}")
    return owners.get(heard.pid)


def naming(processes: Processes, home: Home, pid: int) -> tuple[list[Recorded], Mapping[int, float]]:
    """The files naming the process, and when it started: all that says which session it holds."""
    # An unreadable file, which the daemon's sweep reports and removes, names no process.
    records, _ = recorded(home)
    return [record for record in records if record.membership.pid == pid], processes.starts({pid})


@dataclass(frozen=True)
class Unreadable:
    """A membership file that does not parse, as it was read: it names no session hands can reach."""

    path: Path
    raw: bytes
    error: Rejected


def recorded(home: Home) -> tuple[list[Recorded], list[Unreadable]]:
    """Every membership file that parses, and every one that does not; nothing is removed here."""
    records: list[Recorded] = []
    unreadable: list[Unreadable] = []
    # A file being written is staged under another suffix until it is renamed into place (hands.sessions.files).
    for path in sorted(home.memberships.glob("*.json")):
        try:
            written_at = path.stat().st_mtime
            raw = path.read_bytes()
        except FileNotFoundError:
            # The session ended between the listing and the read.
            continue
        try:
            records.append(Recorded(parse_membership(SessionId(path.stem), raw), written_at))
        except Rejected as error:
            unreadable.append(Unreadable(path, raw, error))
    return records, unreadable


def recorded_membership(home: Home, session: SessionId) -> Membership | None:
    """The session's membership, or None when it has no file: it ended, or its process holds another session now."""
    try:
        raw = home.membership(session).read_bytes()
    except FileNotFoundError:
        return None
    return parse_membership(session, raw)


def read_membership(home: Home, session: SessionId) -> Membership:
    match recorded_membership(home, session):
        case None:
            raise Rejected(f"no membership file for session {session} at {home.membership(session)}")
        case membership:
            return membership


def parse_membership(session: SessionId, raw: bytes) -> Membership:
    record = Payload.parse(raw)
    # [LAW:parse-dont-validate] Missing and empty both mean this session was not wrapped.
    # Path("") is PosixPath("."), and a Typist made from that would dial a directory.
    address = record.optional_text("fritter_socket")
    return Membership(
        id=session,
        pid=parse_pid(record.integer("pid")),
        cwd=Path(record.text("cwd")),
        transcript=Path(record.text("transcript_path")),
        fritter=Path(address) if address else None,
    )
