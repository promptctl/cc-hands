"""The hook command: record membership, post the payload to the daemon, return.

    HANDS_HOME=<hands home> hands-shim     # HANDS_HOME defaults to ~/.hands

It runs in Claude Code's critical path for every subscribed hook, so it imports
only the standard library and hands' data modules, and it never waits on
anything but the post. Every post returns at once but a PermissionRequest's,
which waits for the answer and prints it for Claude Code to read. A start tells
the session how to end its turns whatever the daemon answers, and says why the
hook failed, where it did, along with it.

The plugin installs the hooks whether or not hands is running, so a daemon the
shim cannot reach is judged by its heartbeat: one that was stopped or never ran
costs the session nothing, and one that died, hung, or left a heartbeat nothing
can read is reported. On a host joined to a hub, where `hands host` takes the
hooks, one that never ran is reported too, and so is a hook it heard and could
not pass on to the hub.
"""

import http.client
import json
import os
import socket
import sys
from collections.abc import Mapping, Sequence
from dataclasses import replace
from http import HTTPStatus
from pathlib import Path
from typing import override

from hands.clock import SYSTEM, Clock
from hands.core.session import Membership
from hands.sessions import heartbeat
from hands.sessions.home import Home, default_home
from hands.sessions.hookconfig import post_timeout
from hands.sessions.kernel import KERNEL
from hands.sessions.membership import holder, remove_membership, write_membership
from hands.sessions.payload import Payload, Rejected
from hands.sessions.processes import Processes
from hands.sessions.untap import tapped, untap_script

# [LAW:no-silent-failure] Claude Code shows a hook's stderr for exit 1 and carries
# on. Exit 2 would instead block the prompt or the stop and hand the message to
# the model, turning a dead daemon into a stuck session.
FAILED = 1
USAGE = 64

# What every session is told as it starts. What a session says at the end of a turn is what hands hands its model to say
# aloud, and the session is the one that knows what its work was: "PR 68" means something to it and to nobody else.
OVERVIEW = (
    "The user may be away from the screen, and hands has the end of each of your turns said aloud to them. "
    "End every turn with a concise, speakable overview: what you did and where it stands, in a few plain sentences "
    "a person could say aloud, and any question you need answered."
)


class Unreached(Exception):
    """Nothing answered on the socket: the daemon is off, or something is wrong with it, as its heartbeat says."""


class Refused(Exception):
    """The daemon answered, and said no."""


class _UnixConnection(http.client.HTTPConnection):
    def __init__(self, path: Path, timeout: float) -> None:
        super().__init__("hands", timeout=timeout)
        self._path = path

    @override
    def connect(self) -> None:
        connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        connection.settimeout(self.timeout)
        connection.connect(str(self._path))
        self.sock = connection


def record(processes: Processes, home: Home, payload: Payload) -> None:
    match payload.text("hook_event_name"):
        case "SessionStart":
            write_membership(home, _membership(payload))
            give_back(os.environ)
        case "SessionEnd":
            remove_membership(home, payload.session_id())
        case _:
            heard = _membership(payload)
            match holder(processes, home, heard.pid):
                case None:
                    # A session running before the plugin was installed, or before `/reload-plugins`, never fires its
                    # start hook, so its first hook of any kind is where it joins. The daemon reads this file for every
                    # hook but a start or an end [LAW:one-source-of-truth], so it is written before the post. A file left
                    # by a dead process under this session's id names another pid, so it is replaced.
                    write_membership(home, heard)
                case Membership(id=heard.id) as recorded if (
                    not recorded.transcript.exists() and heard.transcript.exists()
                ):
                    # Claude Code renames the transcript when the session enters a worktree, and every hook after names
                    # where it is now, so the file follows it: to the transcript that is there. A background hook that
                    # fired before the rename lands late naming the path it left, which is gone, so the file names
                    # where it is however the hooks land. Only the transcript: a hook's cwd is the shell's, which a
                    # `cd` moves, and the session's project is where it started.
                    write_membership(home, replace(recorded, transcript=heard.transcript))
                case Membership(id=heard.id):
                    # The file names the transcript that is there, or nothing is there yet to name.
                    pass
                case Membership():
                    # Keyed on the process, not the session: a late hook of a session this process has since moved on
                    # from (a /clear, a resume, a /branch) writes nothing, since the newest file naming a process is the
                    # session it holds, and a write would make the old session's the newest.
                    pass


def give_back(environ: Mapping[str, str]) -> None:
    """A tapped session's shell commands are given back what its tap replaced, as they run outside it.

    Claude Code sources the file CLAUDE_ENV_FILE names before each of the session's commands. Without it, a command that
    calls Anthropic's API itself would meet the tap's authority, which nothing but Claude Code was given to trust, and a
    job left running after the session would be left with a proxy nothing answers.
    """
    if tapped(environ) and (commands := environ.get("CLAUDE_ENV_FILE")):
        with open(commands, "a") as sourced:
            sourced.write(untap_script())


# What a hook tells Claude Code, as the fields of the one JSON object it prints: none, for most hooks.
type Told = dict[str, object]


def told(payload: Payload) -> Told:
    """What the hook tells Claude Code of its own, whatever the daemon answers: a start is told how to end its turns.

    Told while hands is off too, so a session started before hands is heard in its own words once hands starts.
    """
    match payload.text("hook_event_name"):
        case "SessionStart":
            return {"hookSpecificOutput": {"hookEventName": "SessionStart", "additionalContext": OVERVIEW}}
        case _:
            return {}


def answered(answer: Told, failure: str | None) -> int:
    """[LAW:single-enforcer] how a hook ends: with what it tells Claude Code, and why it failed, if it did.

    Claude Code reads a hook's JSON or the stderr of its failed exit, never both. So a hook with something to tell says
    its failure among it, as a systemMessage, and exits 0, and the session is told it whatever hands answers; one with
    nothing says its failure on stderr and exits FAILED, which Claude Code shows as the hook's error.
    """
    match failure:
        case None:
            sys.stdout.write(json.dumps(answer) if answer else "")
            return 0
        case why if answer:
            sys.stdout.write(json.dumps(answer | {"systemMessage": f"hands: {why}"}))
            return 0
        case why:
            print(f"hands: {why}", file=sys.stderr)
            return FAILED


def _membership(payload: Payload) -> Membership:
    return Membership(
        id=payload.session_id(),
        # The hook's shell execs a single simple command, so this is the claude
        # process. A compound hook command (`a; b`) would make it that shell.
        pid=os.getppid(),
        cwd=Path(payload.text("cwd")),
        transcript=Path(payload.text("transcript_path")),
        # [LAW:one-source-of-truth] fritter publishes its own address and nothing
        # else names it. The claude process it wrapped has it in its environment
        # and this hook inherited that environment, so the address arrives here
        # without fritter and hands agreeing on a path or a filename. Empty or
        # unset both mean this session was not wrapped.
        fritter=Path(address) if (address := os.environ.get("FRITTER_SOCKET")) else None,
    )


def post(home: Home, body: bytes, timeout: float) -> Told:
    """What the daemon tells Claude Code: nothing for most hooks; a decided permission request's decision, or the name
    a prompt is given."""
    connection = _UnixConnection(home.socket, timeout)
    try:
        connection.request("POST", "/hook", body, {"Content-Type": "application/json"})
        response = connection.getresponse()
        detail = response.read().decode(errors="replace")
    # A reply cut off halfway (the daemon died answering) is an HTTPException, not an OSError; both leave the hook
    # unanswered, and the heartbeat says why.
    except (OSError, http.client.HTTPException) as error:
        raise Unreached(f"cannot reach the hands daemon at {home.socket}: {type(error).__name__}: {error}") from error
    finally:
        connection.close()
    if response.status == HTTPStatus.SERVICE_UNAVAILABLE:
        # A host's agent heard it, and holds it in its registry, but reaches no hub to tell.
        raise Refused(f"hands heard this hook and cannot pass it on to its hub: {detail}")
    if response.status >= 300:
        raise Refused(f"the hands daemon refused this hook ({response.status}): {detail}")
    try:
        return dict(Payload.parse(detail.encode()).fields) if detail else {}
    except Rejected as error:
        raise Refused(f"the hands daemon answered this hook with no JSON object: {error}") from error


def unreached(processes: Processes, home: Home, clock: Clock, error: Unreached) -> str | None:
    """Why a hook no daemon answered failed, as its heartbeat says: None when hands is off or starting, which costs the
    session nothing."""
    now = clock.wall()
    try:
        verdict = heartbeat.look(processes, home.status, now)
    except OSError as judging:
        # [LAW:no-silent-failure] the kernel would not say whether the heartbeat's pid still runs: nothing is known.
        return f"{error}; and whether hands is running could not be judged: {judging}"
    match verdict:
        # [LAW:no-silent-failure] a host joined to a hub sends its sessions nowhere until `hands host` runs there.
        case heartbeat.NeverRan() if home.hub.exists():
            return f"{error}; this host joined a hub ({home.hub}), and `hands host` has never run here to report its sessions to it"
        # Off is a state the user chose, not a failure. Nothing is said, so a permission request falls through to
        # Claude Code's own dialog. A daemon still starting writes its first heartbeat before it serves the socket,
        # and reads the session files when it does, so it is quiet too: of either hands.
        case heartbeat.NeverRan() | heartbeat.Stopped() | heartbeat.Up(status=heartbeat.Status(lifecycle="starting")):
            return None
        # [LAW:no-silent-failure] a daemon that died, refused to start, hung, or cannot be judged, and one running its pipeline that
        # does not answer, are each reported with what the heartbeat says of it.
        case (
            heartbeat.Down() | heartbeat.Refused() | heartbeat.Unresponsive() | heartbeat.Unreadable() | heartbeat.Up()
        ):
            return f"{error}; {heartbeat.describe(verdict, now)}"


def main(argv: Sequence[str], clock: Clock, processes: Processes) -> int:
    match argv:
        case [_]:
            pass  # everything the shim is told comes on stdin and in HANDS_HOME
        case _:
            print("usage: hands-shim  (the home is HANDS_HOME, or ~/.hands)", file=sys.stderr)
            return USAGE
    body = sys.stdin.buffer.read()
    try:
        home = default_home(os.environ)
    except Rejected as error:
        return answered({}, str(error))
    own: Told = {}
    try:
        payload = Payload.parse(body)
        # Before the record is written, so a session whose record cannot be is still told how to end its turns.
        own = told(payload)
        record(processes, home, payload)
        reply = post(home, body, post_timeout(payload.text("hook_event_name")))
    except Unreached as error:
        return answered(own, unreached(processes, home, clock, error))
    except (Rejected, Refused) as error:
        return answered(own, str(error))
    except OSError as error:
        # [LAW:no-silent-failure] the hook's own part failed: reading or writing the session's record, or giving a tapped
        # start's commands back, so hands may not know the session as Claude Code runs it. Said, among what the hook
        # tells of its own; the error names the file. `post` raises none: it is Unreached.
        return answered(own, f"the hook failed before it told hands: {type(error).__name__}: {error}")
    return answered(own | reply, None)


def entry() -> int:
    """The `hands-shim` console script: main on this process's arguments, clock and processes."""
    return main(sys.argv, SYSTEM, KERNEL)


if __name__ == "__main__":
    sys.exit(entry())
