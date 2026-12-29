"""Read an interactive Claude terminal without taking ownership of its plugin or hook offsets."""

import re
from dataclasses import replace
from pathlib import Path

from hands.core.session import Membership, Ordinary, SessionId
from hands.sessions.home import default_home
from hands.sessions.lines import newest_first
from hands.sessions.membership import Recorded
from hands.sessions.payload import Payload, Rejected
from hands.sessions.processes import TerminalProcess
from hands.sessions.spool import EVENTS, Heard, parse_record


def _latest(source: Ordinary, pid: int) -> Recorded | None:
    """Read only the tail. A permission withdrawal or a partly written line can follow the last hook."""
    # [LAW:one-source-of-truth] The log reader walks complete lines of any size, including large pastes.
    events = source.events
    for line in newest_first(events):
        if not line:
            continue
        try:
            heard = parse_record(events.parent, line.encode())
            if not isinstance(heard, Heard):
                continue
            hook = heard.hook
            if heard.pid != pid or hook.session_id() != events.stem or hook.text("hook_event_name") == "SessionEnd":
                return None
            member = Membership(
                hook.session_id(),
                pid,
                Path(hook.text("cwd")),
                Path(hook.text("transcript_path")),
                heard.fritter,
                source,
            )
            return Recorded(member, events.stat().st_mtime)
        except Rejected:
            continue
    return None


def _transcript(config: Path, cwd: Path, sid: SessionId) -> Path:
    projects = config / "projects"
    name = f"{sid}.jsonl"
    expected = projects / re.sub("[^a-zA-Z0-9]", "-", str(cwd)) / name
    # A resume or a worktree can move the transcript. A new session hasn't written its first turn yet.
    if expected.is_file():
        return expected
    return next(projects.glob(f"*/{name}"), expected)


def current(member: Membership, source: Ordinary) -> Recorded | None:
    """A close request needs the current identity, including a plugin session before its first status."""
    try:
        record = Payload.parse(source.status.read_bytes())
    except FileNotFoundError:
        return _latest(source, member.pid)
    if record.integer("pid") != member.pid:
        return None
    return Recorded(replace(member, id=record.session_id("sessionId")), record.integer("startedAt") / 1000)


def terminal(process: TerminalProcess, config: Path) -> Recorded | None:
    """After login and interactive process matching, identify the session this PID holds now."""
    pid, env = process.pid, process.environment
    spool = default_home(env).spool
    status = config / "sessions" / f"{pid}.json"
    try:
        record = Payload.parse(status.read_bytes())
    except FileNotFoundError:
        # The plugin publishes this marker at SessionStart even before the first status update.
        hooks = (
            _latest(Ordinary(status, spool / f"{marker.name.split('.')[1]}{EVENTS}"), pid)
            for marker in spool.glob(f".*.{pid}.naming")
        )
        return max((found for found in hooks if found), key=lambda found: found.written_at, default=None)
    if (
        record.integer("pid") != pid
        or record.optional_text("kind") not in (None, "interactive")
        or record.optional_text("entrypoint") not in (None, "cli")
    ):
        return None
    sid = record.session_id("sessionId")
    source = Ordinary(status, spool / f"{sid}{EVENTS}")
    hook = _latest(source, pid)
    socket = env.get("FRITTER_SOCKET")
    if hook is None and not socket and not env.get("TMUX"):
        return None
    cwd = Path(record.text("cwd"))
    transcript = hook.membership.transcript if hook else _transcript(config, cwd, sid)
    fritter = Path(socket) if socket else hook.membership.fritter if hook else None
    return Recorded(Membership(sid, pid, cwd, transcript, fritter, source), record.integer("startedAt") / 1000)
