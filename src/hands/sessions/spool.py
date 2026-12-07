"""The spool: every hook of every working session, as the plugin's hook script writes it, for hands to read whenever it
runs, and the files hands answers a hook through.

    <spool>/<session>.jsonl        every hook of the session, one record a line, in the order its hooks ran
    <spool>/<session>.<pid>.reply  the FIFO a PermissionRequest hook waits on for hands' answer
    <spool>/<session>.title        a name hands left for the session's next prompt to give it, and how far into the
                                   transcript the name Claude Code held as it was decided was read
    <spool>/<session>.read         how far hands has read the session's file

[LAW:one-source-of-truth] the script (hands.sessions.hookconfig.script) is rendered from the names here, so what it
writes and what is read here cannot differ. It holds only the standard library and hands' data modules.
"""

import errno
import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from hands.core.session import SessionId
from hands.sessions.files import replace_whole
from hands.sessions.payload import Payload, Rejected
from hands.sessions.processes import Pid, parse_pid

# The spool's directory in the hands home, and the suffix of each kind of file in it.
SPOOL = "spool"
EVENTS = ".jsonl"
REPLIES = ".reply"
TITLE = ".title"
READ = ".read"
# A record staged before it is appended: the script's own, hidden, and never read here.
STAGED = ".line"
# The file of a hook whose payload names no session id: no session's file can have its name, as no id holds an
# underscore (hands.sessions.payload.SESSION_ID_CHARACTERS), and each of its records is reported as naming no session.
UNNAMED = "_unnamed"

# [LAW:carrying-cost] how long a file is kept after it was last written, read by hands or not: the script prunes the
# spool as each session starts, so a machine whose hands never runs keeps a week of events and no more. What hands reads
# of a time it was down only keeps its sessions' membership, which hands holds in its home and not in the spool, so a
# file pruned unread costs at most the membership of a session idle all week, which its next hook joins again.
KEPT_DAYS = 7

# The fields of a record: what only the hook's process knew, beside the payload Claude Code gave it.
PID = "pid"
FRITTER = "fritter"
REPLY = "reply"
TITLE_TAKEN = "title"
HOOK = "hook"
# What a prompt hook did with the name it took: printed it, or held it back, the transcript naming a title set since.
GIVEN = "given"
WITHHELD = "withheld"
# The one field of the record a PermissionRequest hook writes as it is killed waiting.
UNHEARD = "unheard"


@dataclass(frozen=True)
class TitleGiven:
    """A name hands left for a prompt, printed by its hook: Claude Code sets it as the session's title."""

    output: Mapping[str, object]


@dataclass(frozen=True)
class TitleWithheld:
    """A name hands left for a prompt, held back by its hook: the transcript names a title set after hands decided it,
    by the user's /rename, or could not be read."""

    output: Mapping[str, object]


type TitleTaken = TitleGiven | TitleWithheld


@dataclass(frozen=True)
class Heard:
    """A hook's record: its payload, and what only the hook's own process knew."""

    # The claude process: the script's parent, as Claude Code spawns it.
    pid: Pid
    # The fritter wrapping the session, as its environment named it; None for a session nobody wrapped.
    fritter: Path | None
    # Where a PermissionRequest hook waits for hands' answer; None for every other hook, and for one that could make
    # no FIFO, whose question its dialog alone can answer.
    reply: Path | None
    # What a prompt hook did with a name hands left for it (hands.sessions.names.name_output); None where none waited.
    title: TitleTaken | None
    hook: Payload


@dataclass(frozen=True)
class Unheard:
    """A PermissionRequest hook killed while it waited, at an Esc or as its session exited: nothing reads its FIFO now."""

    reply: Path


type Spooled = Heard | Unheard


def events(spool: Path, session: str) -> Path:
    return spool / f"{session}{EVENTS}"


def title(spool: Path, session: SessionId) -> Path:
    return spool / f"{session}{TITLE}"


def parse_record(spool: Path, line: bytes) -> Spooled:
    """One line of a session's file. Raises Rejected, naming the problem, for a line that is no record: one a killed hook
    left torn, or one whose payload was not JSON."""
    # [LAW:parse-dont-validate] past this function nothing looks at a record's JSON again.
    record = Payload.parse(line)
    match record.fields:
        case {"unheard": str() as reply}:
            return Unheard(_reply(spool, reply))
        case _:
            address = record.optional_text(FRITTER)
            reply = record.optional_text(REPLY)
            taken = record.fields.get(TITLE_TAKEN)
            return Heard(
                pid=parse_pid(record.integer(PID)),
                fritter=Path(address) if address else None,
                reply=None if reply is None else _reply(spool, reply),
                title=None if taken is None else _title_taken(Payload.of(taken, f"a record's {TITLE_TAKEN}")),
                hook=Payload(record.mapping(HOOK)),
            )


def _title_taken(taken: Payload) -> TitleTaken:
    match taken.fields:
        case {"given": object() as output}:
            return TitleGiven(Payload.of(output, f"a record's {TITLE_TAKEN}").fields)
        case {"withheld": object() as output}:
            return TitleWithheld(Payload.of(output, f"a record's {TITLE_TAKEN}").fields)
        case fields:
            raise Rejected(f"a record's {TITLE_TAKEN} is neither {GIVEN} nor {WITHHELD}: {dict(fields)!r}")


def _reply(spool: Path, name: str) -> Path:
    # A name the script made: a FIFO in the spool itself, never a path anywhere else.
    if "/" in name or not name.endswith(REPLIES):
        raise Rejected(f"a record names {name!r} as its reply, which is no FIFO in the spool")
    return spool / name


def whole_lines(data: bytes) -> tuple[list[tuple[bytes, int]], int]:
    """The lines of `data` that are whole, each with where in `data` it ends, and how many bytes they take: a last line
    with no newline yet is still being appended. The blank lines the script writes between records are none."""
    lines: list[tuple[bytes, int]] = []
    start = 0
    while (newline := data.find(b"\n", start)) >= 0:
        if newline > start:
            lines.append((data[start:newline], newline + 1))
        start = newline + 1
    return lines, start


def answer(reply: Path, output: Mapping[str, object] | None) -> bool:
    """Hand a waiting PermissionRequest hook what it prints, as one line: None is an empty line, which leaves the question
    to its dialog. False when no hook waits there any more, so the answer reached nothing."""
    try:
        # Opened without waiting, which fails when nothing has the FIFO open to read: the hook is gone.
        descriptor = os.open(reply, os.O_WRONLY | os.O_NONBLOCK)
    except FileNotFoundError:
        return False
    except OSError as error:
        if error.errno == errno.ENXIO:
            return False
        raise
    line = (b"" if output is None else json.dumps(output).encode()) + b"\n"
    try:
        os.set_blocking(descriptor, True)
        written = 0
        while written < len(line):
            written += os.write(descriptor, line[written:])
    except BrokenPipeError:
        # The hook was killed as its answer was written.
        return False
    finally:
        os.close(descriptor)
    return True


@dataclass(frozen=True)
class Position:
    """How far hands has read a session's file: which file, by its inode, since a pruned file begun again by its
    session's next hook is another, and how many bytes of it."""

    inode: int
    offset: int


def read_position(spool: Path, session: str) -> Position | None:
    """Where hands left off in the session's file, None for a file it never read. Raises Rejected for a record of it that
    does not parse."""
    try:
        raw = (spool / f"{session}{READ}").read_bytes()
    except FileNotFoundError:
        return None
    record = Payload.parse(raw)
    return Position(record.integer("inode"), record.integer("offset"))


def write_position(spool: Path, session: str, position: Position) -> None:
    # [LAW:no-ambient-temporal-coupling] replaced whole, so it is never read half written.
    replace_whole(spool / f"{session}{READ}", json.dumps({"inode": position.inode, "offset": position.offset}), _OWN)


def offer_title(spool: Path, session: SessionId, output: Mapping[str, object], through: int) -> None:
    """Leave what the session's next prompt hook prints to give it a name, decided against the transcript as it was read
    through byte `through`: that hook takes it, and gives it once, unless the transcript names a title set past there.

    [LAW:no-ambient-temporal-coupling] whether a /rename came after the decision is a fact of the transcript at the
    prompt, so the hook that would give the name reads it there, with nothing of hands' timing in between."""
    # Replaced whole, so a prompt hook never takes half of it.
    replace_whole(title(spool, session), f"{through}\n{json.dumps(output)}\n", _OWN)


# The spool's files are the user's alone, as the script's umask makes its own.
_OWN = 0o600


def withdraw_titles(spool: Path) -> None:
    """Take back every name left for a prompt: what hands means to name its sessions lives only as long as it runs."""
    for path in spool.glob(f"*{TITLE}"):
        path.unlink(missing_ok=True)
