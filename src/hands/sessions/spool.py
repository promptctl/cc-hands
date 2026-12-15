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
from hands.sessions.appended import Position
from hands.sessions.files import replace_whole
from hands.sessions.payload import Payload, Rejected
from hands.sessions.processes import Pid, parse_pid
from hands.sessions.transcript import TranscriptEnd

BEGINNING = Position()

# The spool's directory in the hands home, and the suffix of each kind of file in it.
SPOOL = "spool"
EVENTS = ".jsonl"
REPLIES = ".reply"
TITLE = ".title"
READ = ".read"
# A record staged before it is appended, and a name taken for a prompt: the script's own, hidden, never read here.
STAGED = ".line"
TAKING = ".taking"
# The file the one hands hearing the spool holds an exclusive lock on for as long as it hears it: what a
# PermissionRequest hook asks whether anything will answer it (hands.sessions.hearing), taking it for a moment if it
# can. Never pruned.
HEARING = ".hearing"
# The file a PermissionRequest hook holds an exclusive lock on as it asks, and hands as it takes HEARING: hooks ask one
# at a time, so HEARING held as one asks is a hands', and held as hands takes it, another hands'. Never pruned.
ASKING = ".asking"
# The file of a hook whose payload names no session id: no session's file can have its name, as no id holds an
# underscore (hands.sessions.payload.SESSION_ID_CHARACTERS), and each of its records is reported as naming no session.
UNNAMED = "_unnamed"

# [LAW:carrying-cost] how long a file is kept after it was last written, read by hands or not: the script prunes the
# spool as each session starts, so a machine whose hands never runs keeps no session's events past a week of its going
# quiet; a session still running keeps all of its own, which grow as its transcript does. What hands reads
# of a time it was down only keeps its sessions' membership, which hands holds in its home and not in the spool, so a
# file pruned unread costs at most the membership of a session idle all week, which its next hook joins again.
KEPT_DAYS = 7

# The fields of a record: what only the hook's process knew, beside the payload Claude Code gave it.
PID = "pid"
FRITTER = "fritter"
REPLY = "reply"
TITLE_TAKEN = "title"
HOOK = "hook"
# What a prompt hook did with the name it took, beside the name's output, and where its transcript was read to as it
# was decided (THROUGH): printed it; held it back, the transcript holding a title set past there; or held it back, the
# transcript not to be read to say.
GIVEN = "given"
RENAMED = "renamed"
UNREADABLE = "unreadable"
THROUGH = "through"
# The one field of the record a PermissionRequest hook writes as it is killed waiting.
UNHEARD = "unheard"


@dataclass(frozen=True)
class TitleGiven:
    """A name hands left for a prompt, decided against the transcript read through `through`, printed by its hook: Claude
    Code sets it as the session's title."""

    output: Mapping[str, object]
    through: int
    decision: str | None = None


@dataclass(frozen=True)
class TitleRenamed:
    """A name hands left for a prompt, held back by its hook: the newest title the transcript holds past `through`, where
    it was read as the name was decided, is another than the one held then, which the user's /rename set."""

    output: Mapping[str, object]
    through: int
    decision: str | None = None


@dataclass(frozen=True)
class TitleUnreadable:
    """A name hands left for a prompt, held back by its hook: the transcript could not be read to say whether a title was
    set since, or the name came with no count of how far it was read (`through` None), and the name is never given over
    one the user may have set."""

    output: Mapping[str, object]
    through: int | None
    decision: str | None = None


type TitleTaken = TitleGiven | TitleRenamed | TitleUnreadable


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
    incarnation: str | None = None
    at_stop: TranscriptEnd | None = None
    start: Position = BEGINNING


@dataclass(frozen=True)
class Unheard:
    """A PermissionRequest hook killed while it waited, at an Esc or as its session exited: nothing reads its FIFO now."""

    reply: Path


type Spooled = Heard | Unheard


def title(spool: Path, session: SessionId) -> Path:
    return spool / f"{session}{TITLE}"


def parse_record(spool: Path, line: bytes, start: Position = BEGINNING) -> Spooled:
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
            at_stop = record.fields.get("at_stop")
            end = Payload.of(at_stop, "the stopped transcript") if at_stop is not None else None
            return Heard(
                start=start,
                pid=parse_pid(record.integer(PID)),
                fritter=Path(address) if address else None,
                reply=None if reply is None else _reply(spool, reply),
                title=None if taken is None else _title_taken(Payload.of(taken, f"a record's {TITLE_TAKEN}")),
                hook=Payload(record.mapping(HOOK)),
                incarnation=record.optional_text("incarnation"),
                at_stop=TranscriptEnd(end.text("file_id"), end.integer("size")) if end is not None else None,
            )


def _title_taken(taken: Payload) -> TitleTaken:
    whose = f"a record's {TITLE_TAKEN}"
    match taken.fields:
        case {"given": object() as output}:
            return TitleGiven(Payload.of(output, whose).fields, taken.integer(THROUGH), taken.optional_text("decision"))
        case {"renamed": object() as output}:
            return TitleRenamed(Payload.of(output, whose).fields, taken.integer(THROUGH), taken.optional_text("decision"))
        case {"unreadable": object() as output}:
            return TitleUnreadable(Payload.of(output, whose).fields, taken.optional_integer(THROUGH), taken.optional_text("decision"))
        case fields:
            raise Rejected(f"{whose} is none of {GIVEN}, {RENAMED} or {UNREADABLE}: {dict(fields)!r}")


def _reply(spool: Path, name: str) -> Path:
    # A name the script made: a FIFO in the spool itself, never a path anywhere else.
    if "/" in name or not name.endswith(REPLIES):
        raise Rejected(f"a record names {name!r} as its reply, which is no FIFO in the spool")
    return spool / name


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


def read_position(spool: Path, session: str) -> Position:
    """Where hands left off in the session's file: its start, for a file it never read. Raises Rejected for a record of it
    that does not parse."""
    try:
        raw = (spool / f"{session}{READ}").read_bytes()
    except FileNotFoundError:
        return Position()
    record = Payload.parse(raw)
    return Position(record.integer("offset"), (record.integer("device"), record.integer("inode")))


def write_position(spool: Path, session: str, position: Position) -> None:
    """Where hands has read the session's file to. A position bound to no file yet is the start of any, and is not kept."""
    match position.file:
        case None:
            pass
        case (device, inode):
            # [LAW:no-ambient-temporal-coupling] replaced whole, so it is never read half written.
            replace_whole(
                spool / f"{session}{READ}",
                json.dumps({"offset": position.offset, "device": device, "inode": inode}),
                _OWN,
            )


def offer_title(
    spool: Path, session: SessionId, output: Mapping[str, object], against: str | None, through: int,
    *, guarded: Path | None = None, decision: str | None = None, file_id: str | None = None,
) -> None:
    """Leave what the session's next prompt hook prints to give it a name, decided against `against`, the title Claude
    Code held as its transcript was read through byte `through`: that hook takes it, and gives it once, unless the newest
    title the transcript names past there is another, which the user's /rename set.

    [LAW:no-ambient-temporal-coupling] whether a /rename came after the decision is a fact of the transcript at the
    prompt, so the hook that would give the name reads it there, with nothing of hands' timing in between."""
    # As Claude Code writes the title in its record (JSON.stringify), for the hook to compare as it stands: every
    # character as it is, but a lone surrogate, which it escapes as \udxxx, as backslashreplace does. A title the two
    # would write apart is taken for another, and the name is held back over it, never given over the user's.
    held = json.dumps(against, ensure_ascii=False).encode("utf-8", "backslashreplace").decode("utf-8")
    # Replaced whole, so a prompt hook never takes half of it.
    content = f"{through}\n{held}\n{json.dumps(output)}\n"
    if decision and file_id:
        content += f"{decision}\n{file_id}\n"
    replace_whole(guarded or title(spool, session), content, _OWN)


# The spool's files are the user's alone, as the script's umask makes its own.
_OWN = 0o600


def withdraw_titles(spool: Path) -> None:
    """Take back every name left for a prompt: what hands means to name its sessions lives only as long as it runs."""
    for path in spool.glob(f"*{TITLE}"):
        path.unlink(missing_ok=True)
