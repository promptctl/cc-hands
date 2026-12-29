"""The audit log: one JSON line for everything hands did, heard, said, and failed at, appended by the daemon and by each
`hands` command, one line at a time under one lock.

    uv run hands log        # the newest lines, then each new one as it is written

Each line is a value from this module or from the core, encoded the same way: its type's name under
"type" and its fields beside it, nested values alike, with the wall-clock time the line was written
under "at", and whether it tells of something that went wrong under "level", between the two. Nothing here
decides what happened; it records what the rest of the daemon already decided.

[LAW:domain-language] it is a segmented log, in the terms Kafka gave the shape: a directory of segments, each named by
its base offset, the log offset of its first byte. Lines are appended to the active segment; a line that would take it
past SEGMENT_BYTES rolls the log to a new segment, which opens with a Rolled line, and retention deletes every segment
older than the one just closed. Two segments are kept, so the log never holds more than twice SEGMENT_BYTES, unless
one line alone is longer. A segment is never renamed, and once a later one exists it is closed: nothing is appended
to it again.
"""

import fcntl
import itertools
import json
import os
import re
import threading
from bisect import bisect_right
from collections.abc import Callable, Generator, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, fields, is_dataclass
from datetime import datetime, timedelta
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO, Literal, assert_never, cast

from loguru import logger

if TYPE_CHECKING:
    # Defined only in loguru's type stubs.
    from loguru import Message
    from loguru import Record as LogRecord

from hands.core.effects import Input, Text, Type
from hands.core.session import SessionId
from hands.core.trace import Span
from hands.core.wire import Ending, Exchanged, Garbled, Reached, Synthetic, Unfinished, Unreached
from hands.sessions.lines import before, complete, held, newest_first, text
from hands.sessions.wide import WideEvent, chain


@dataclass(frozen=True)
class QueueSubmission:
    """One reviewed message handed to a chat queue. No keyboard is involved."""

    session: SessionId
    input: Text
    attempt: str
    label: str


@dataclass(frozen=True)
class Typing:
    """Record the exact attempt before dispatch. An interrupted send with no receipt remains uncertain in recall."""

    effect: Type[Input] | QueueSubmission
    span: Span


@dataclass(frozen=True)
class TypingConfirmed:
    """The terminal accepted the input or the chat acknowledged its queue entry."""

    effect: Type[Input] | QueueSubmission


@dataclass(frozen=True)
class TypingFailed:
    """What a Typing line said was about to be typed, and why it was not: the send never reached its session."""

    effect: Type[Input] | QueueSubmission
    reason: str


@dataclass(frozen=True)
class TypingUnconfirmed:
    """What a Typing line said was about to be typed, and why its writer never said whether it was: it may have reached
    its session."""

    effect: Type[Input] | QueueSubmission
    reason: str


@dataclass(frozen=True)
class Transcribed:
    """What the user said in one turn, as it went to the brain."""

    text: str


@dataclass(frozen=True)
class DroppedSegment:
    """A segment Whisper transcribed and hands dropped as a hallucination, what Whisper makes of silence and noise, with
    the scores it was dropped for: Whisper's two, and how sure Silero was that anyone spoke in it, from 0 to 1."""

    text: str
    compression_ratio: float
    avg_logprob: float
    speech_probability: float


@dataclass(frozen=True)
class Levels:
    """How loud one clip's audio was, as its mean power in dBFS, None where it was digital silence: as the microphone
    captured it, and as the echo canceller left it for Whisper. What the canceller took out is the
    difference; at the phone, heard through no canceller, the two are the same."""

    captured_dbfs: float | None
    cancelled_dbfs: float | None


@dataclass(frozen=True)
class ClipHeard:
    """What Whisper made of one clip: what it took as said, None where nothing was, and each segment it dropped as a hallucination.
    How loud the clip was is on its `clip` event, beside it."""

    clip: int
    said: str | None
    dropped: tuple[DroppedSegment, ...]


@dataclass(frozen=True)
class Prompted:
    """The words Whisper was prompted with for one clip, oldest first, the prompt tokens they come to, and how long reading
    them took. `focus` is the session whose repository was read, None where no running session is focused; `failed`
    says why the focus or its repository gave no words where either could not be read."""

    focus: SessionId | None
    words: tuple[str, ...]
    tokens: int
    failed: str | None
    seconds: float


@dataclass(frozen=True)
class Replied:
    """What the brain said in one turn."""

    text: str
    interrupted: bool


@dataclass(frozen=True)
class BargeIn:
    """The user barged in: the sentence that was playing, None when the speaker was idle, and how many cut-off readings
    are now waiting to be gone back to."""

    sentence: str | None
    waiting: int


# When a user turn cuts off what hands is saying: as the clip that opens it opens, Pipecat's VAD start; or once speech is
# heard in it, hands' own voice having been taken out of the sound (`hands.voice.echo`).
TurnStart = Literal["on the clip", "on a person"]


@dataclass(frozen=True)
class UserTurn:
    """A user turn as it ended: when the trigger that opened it had it cut off what hands was saying, and how many seconds
    after it opened it did, None where it never did, a turn the voice opened that no person was heard in; and how many
    seconds after the speaker who cut it was first heard it did, None where no speaker cut it."""

    start: TurnStart
    barge_in_after: float | None
    barge_in_after_speech: float | None


@dataclass(frozen=True)
class Announced:
    """A fact the system channel gave the user, and whether it was spoken or, with speech down, posted to the screen."""

    text: str
    via: Literal["speech", "screen"]


# Where a cue went: the phone, the desk's speaker, or nowhere, with no desk speaker attached to play it on.
Played = Literal["phone", "desk", "unattached", "undelivered"]


@dataclass(frozen=True)
class Cued:
    """A cue for silence handed to the speaker: its line, how many times it was owed since it last played, how long
    the first of those was held, by speech or by its spacing, and where it went."""

    line: str
    folded: int
    waited: float
    played: Played


RefocusOutcome = Literal["moved", "ended", "failed"]


@dataclass(frozen=True)
class Refocused:
    """A session's turn or question was told, so the focus moved to it: what the user says next is taken first as said to
    that session. `outcome` says what came of it: `moved` focused it; `ended` found it no longer running, so the focus
    stayed; `failed` could not write the focus, which `failed` says why, and the focus stayed."""

    session: SessionId
    outcome: RefocusOutcome
    failed: str | None


@dataclass(frozen=True)
class LoginReported:
    """What the brain reports of its login changed as the turn of Claude Code's that went by `turn` ended: expired, with
    what its StopFailure said, or no longer reported expired (None)."""

    turn: tuple[str, ...]
    expired: str | None


@dataclass(frozen=True)
class SettingsEdited:
    """The home's config.toml changed while hands ran: the run restarts on it, or, where it was `refused`, says why
    and runs on the settings it started with."""

    path: str
    refused: str | None


# The OTLP signals each wide event is sent to the collector as: a span, for the trace store, and a log record, for the
# event store.
Signal = Literal["traces", "logs"]


@dataclass(frozen=True)
class Exported:
    """A batch of wide events sent to the collector as one OTLP signal, each named by its span id; how long the send
    took; and why the collector did not take it, None where it took every event: it could not be reached, it refused
    the request, it rejected events in it without saying which, or hands stopped before the batch could be sent. Each
    is in the log still. `warning` is what the collector said of a batch it took whole, as OTLP's partial success with
    nothing rejected says it."""

    collector: str
    signal: Signal
    spans: tuple[str, ...]
    duration_ms: float
    error: str | None
    warning: str | None


@dataclass(frozen=True)
class Rolled:
    """The new segment starts at `base`. Only once it is saved can the writer remove the listed older segments."""

    base: int
    to_remove: tuple[int, ...]


# How bad a logged record is: loguru's WARNING, or its ERROR and above.
Severity = Literal["warning", "error"]


@dataclass(frozen=True)
class Logged:
    """A warning or an error hands logged, as the terminal showed it: how bad it was, the module and function that
    logged it, what it said, the file and line it was logged at, and, when it was logged with an exception, that
    exception and each it was raised from or while handling, the first cause first, each named and then followed by the
    frames it came up through, the raising one last."""

    level: Severity
    source: str
    message: str
    where: str
    stacktrace: tuple[str, ...]


Entry = (
    Typing
    | TypingConfirmed
    | TypingFailed
    | TypingUnconfirmed
    | SettingsEdited
    | LoginReported
    | Exchanged
    | Transcribed
    | ClipHeard
    | Prompted
    | Replied
    | BargeIn
    | UserTurn
    | Announced
    | Cued
    | Refocused
    | Rolled
    | Logged
    | WideEvent
    | Exported
)
Record = Callable[[Entry], None]
Level = Literal[Severity, "info"]


def level(entry: Entry) -> Level:
    """Whether a line tells of something that went wrong: a Logged line, at the level it was logged at; a unit of work
    that failed, a start refused among them; a batch of wide events the collector did not take, and one it took with a
    warning; an exchange the API refused or never answered, whose stream hands could not read, or whose copy broke off."""
    # [LAW:one-source-of-truth] the one place a line is judged an error, so a reader finds every error by one field and
    # never by an "error" deep in a body the API sent. [LAW:types-are-the-program] every kind of line is named here,
    # so a record added to Entry is judged here before pyrefly passes, rather than read as info by default.
    match entry:
        case Logged(level=logged):
            return logged
        case TypingFailed() | Exported(error=str()):
            return "error"
        case Exported(warning=str()) | TypingUnconfirmed():
            return "warning"
        case Exchanged(reply=reply):
            return _reply_level(reply)
        case WideEvent(outcome=outcome):
            return "error" if outcome == "failed" else "info"
        case Refocused(outcome=outcome):
            return "error" if outcome == "failed" else "info"
        case Prompted(failed=failed) | SettingsEdited(refused=failed):
            return "info" if failed is None else "error"
        case LoginReported(expired=expired):
            return "info" if expired is None else "warning"
        case (
            Typing()
            | TypingConfirmed()
            | Exported()
            | Transcribed()
            | ClipHeard()
            | Replied()
            | BargeIn()
            | UserTurn()
            | Announced()
            | Cued()
            | Rolled()
        ):
            return "info"
        case _:
            assert_never(entry)


def _reply_level(reply: Ending) -> Level:
    match reply:
        case Unreached() | Unfinished() | Reached(body=Garbled()):
            return "error"
        case Reached(status=status):
            return "error" if status >= 400 else "info"
        case Synthetic():
            return "info"


# How large a segment grows before the log rolls: two on disk at most, a few days of every session's exchanges.
SEGMENT_BYTES = 32 * 1024 * 1024

_SEGMENT = re.compile(r"(\d{20})\.jsonl")
# The segments as a shell glob matches them, and no other file in the directory.
SEGMENT_GLOB = f"{'[0-9]' * 20}.jsonl"


def segment(directory: Path, base: int) -> Path:
    """The segment whose first byte is at log offset base."""
    return directory / f"{base:020d}.jsonl"


def segments(directory: Path) -> list[int]:
    """The base offsets of the log's segments, oldest first: none while there is no log."""
    try:
        names = os.listdir(directory)
    except FileNotFoundError:
        return []
    return sorted(int(found[1]) for name in names if (found := _SEGMENT.fullmatch(name)))


RECOVERY = "Check available space and folder access. Check the project terminal before retrying a send."


class AuditLog:
    def __init__(self, directory: Path, clock: Callable[[], datetime], segment_bytes: int = SEGMENT_BYTES) -> None:
        # The log holds what the brain said and was sent: the user's alone to read.
        try:
            directory.mkdir(parents=True, exist_ok=True)
            directory.chmod(0o700)
        except OSError as error:
            # [LAW:single-enforcer] as a line it cannot write is: a log it cannot make costs the work it watches nothing,
            # and each line it then fails at says so.
            logger.warning(f"the audit log {directory} cannot be made the user's alone: {error}")
        self._directory = directory
        self._clock = clock
        self._segment_bytes = segment_bytes
        # [LAW:no-ambient-temporal-coupling] A later successful append cannot
        # recover a lost receipt. Every writer can report a gap to this run.
        self._loss = threading.Event()
        self._cleanup = threading.Event()

    @property
    def cleanup_pending(self) -> bool:
        return self._cleanup.is_set()

    @property
    def incomplete(self) -> bool:
        return self._loss.is_set()

    def record(self, entry: Entry) -> None:
        # [LAW:single-enforcer] the log watches what the daemon does and never changes it: a line it cannot encode or
        # write is lost here, not a send's answer, a tool's result, a permission's question, or a background task.
        try:
            body = _body(entry)
        except TypeError as error:
            # [LAW:no-silent-failure] a bug in what was recorded: logged as an error, it is a Logged line, whose fields always encode.
            self._loss.set()
            logger.error(f"the audit log cannot encode a {type(entry).__name__} line: {error}")
            return
        try:
            # Made again for each line, as a segment's file is: a log deleted under a running daemon begins again.
            self._directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            with _exclusive(self._directory):
                # [LAW:no-ambient-temporal-coupling] read under the lock that orders the writes, and once for a line and the
                # Rolled line in front of it, so "at" never runs backwards down the log.
                at = json.dumps(self._clock().isoformat(timespec="milliseconds"))
                line = _stamped(body, at)
                # [LAW:one-source-of-truth] the active segment is the newest on disk, listed for each line: no writer holds
                # a copy of it that another writer's roll, or a roll that failed partway, could leave behind.
                bases = segments(self._directory)
                active = max(bases, default=0)
                size = _size(segment(self._directory, active))
                rolled = (
                    Rolled(active + size, tuple(bases[:-1]))
                    if size > 0 and size + len(line) > self._segment_bytes
                    else None
                )
                if rolled is not None:
                    active, line = rolled.base, _stamped(_body(rolled), at) + line
                # Opened for each line, so a line is on disk when record returns.
                with open(segment(self._directory, active), "a+b", opener=_private) as log:
                    log.write(_ending(log) + line)
                if rolled is not None:
                    self._prune(rolled)
        except OSError as error:
            # [LAW:no-silent-failure] said on the terminal alone: written to the log, it would go back to the log that
            # just failed, and the sink writing it would be logging from inside itself.
            self._loss.set()
            logger.bind(**{_UNLOGGED: True}).warning(
                f"Hands couldn’t save a {type(entry).__name__} record in {self._directory} "
                f"({error.strerror or error}). {RECOVERY}"
            )

    def _prune(self, rolled: Rolled) -> None:
        # [LAW:no-ambient-temporal-coupling] The new segment is on disk.
        # A failed prune costs no receipt and the next roll retries it.
        try:
            for base in rolled.to_remove:
                segment(self._directory, base).unlink(missing_ok=True)
        except OSError as error:
            self._cleanup.set()
            logger.bind(**{_UNLOGGED: True}).warning(
                f"Hands saved the record but couldn’t remove older history in {self._directory} "
                f"({error.strerror or error}). Check folder access."
            )
        else:
            self._cleanup.clear()


@contextmanager
def _exclusive(directory: Path) -> Generator[None]:
    """One writer at a time, across threads and processes: every line is on disk before the roll that closes its segment,
    which is what lets a reader trust a closed one. An flock on the directory, let go as it is closed."""
    # [LAW:single-enforcer] the one lock on the log's writes, for a second daemon as for a second thread.
    descriptor = os.open(directory, os.O_RDONLY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        os.close(descriptor)


def _ending(log: BinaryIO) -> bytes:
    """A newline to end a line that a write which failed partway left torn at the end of log, so the next line is whole."""
    end = log.seek(0, os.SEEK_END)
    if end == 0:
        return b""
    log.seek(end - 1)
    return b"" if log.read(1) == b"\n" else b"\n"


def _stamped(body: str, at: str) -> bytes:
    # Half of a character cut in two is no UTF-8: it is written as its JSON escape, which reads back as itself.
    return f'{{"at": {at}, {body[1:]}\n'.encode("utf-8", errors="backslashreplace")


def _body(entry: Entry) -> str:
    """The line for entry without its time, which is written in front of it as it goes onto the log."""
    return json.dumps({"level": level(entry), **encoded(entry)}, ensure_ascii=False)


def _size(path: Path) -> int:
    try:
        return path.stat().st_size
    except FileNotFoundError:
        return 0


def _private(path: str, flags: int) -> int:
    return os.open(path, flags, 0o600)


def encoded(value: object) -> dict[str, object]:
    """A dataclass as JSON: its type's name under "type", then its fields."""
    # [LAW:dataflow-not-control-flow] one encoding for every entry, event, and effect, so a new variant needs no code here.
    if not is_dataclass(value) or isinstance(value, type):
        raise TypeError(f"an audit entry is a dataclass, not {type(value).__name__}")
    return {
        "type": type(value).__name__,
        **{field.name: jsonable(getattr(value, field.name)) for field in fields(value)},
    }


def jsonable(value: object) -> object:
    """value as JSON holds it: a dataclass encoded, a time in ISO 8601, a duration in milliseconds, a set sorted."""
    match value:
        case None | bool() | int() | float() | str():
            return value
        case Path():
            return str(value)
        case datetime():
            return value.isoformat(timespec="milliseconds")
        case timedelta():
            # [LAW:one-source-of-truth] in milliseconds, the log's one unit of time, as duration_ms and heartbeat_ms are.
            return value / timedelta(milliseconds=1)
        case Enum():
            return jsonable(value.value)
        case Mapping():
            return {str(key): jsonable(item) for key, item in cast(Mapping[object, object], value).items()}
        case list() | tuple():
            return [jsonable(item) for item in cast(list[object] | tuple[object, ...], value)]
        case set() | frozenset():
            # Sorted, so a set is written the same way on every line it is on.
            return sorted((jsonable(item) for item in cast(set[object] | frozenset[object], value)), key=repr)
        case _ if is_dataclass(value) and not isinstance(value, type):
            return encoded(value)
        case _:
            # [LAW:no-silent-failure] a value the log cannot write is a bug to hear about, not a line to guess at.
            raise TypeError(f"the audit log cannot encode a {type(value).__name__}: {value!r}")


# The extra a logged line is bound with to keep it off the audit log: it says a line the log already holds, or that the
# log itself failed.
_UNLOGGED = "unlogged"


def said(error: str) -> None:
    """Say on the terminal an error the audit log already holds, as a failed unit of work's event: logged, and never
    written again as a Logged line beside it."""
    # At its caller's line, as the terminal names where each line was said.
    logger.opt(depth=1).bind(**{_UNLOGGED: True}).error(error)


def told(line: str) -> None:
    """Say on the terminal a line drawn from an event the audit log already holds: logged, and never written again."""
    logger.opt(depth=1).bind(**{_UNLOGGED: True}).info(line)


def logged_to(record: Record, shown: "Callable[[LogRecord], bool]") -> int:
    """Have loguru write every warning and error `shown` admits as a Logged line through `record`, but one kept off the
    log; the id of the sink that does.

    [LAW:one-source-of-truth] the terminal's rule is the log's: `shown` is what the terminal shows, so the log keeps
    every warning and error the terminal does. [LAW:single-enforcer] the one place a record is let onto the log, as a
    filter: loguru asks it before it takes the sink's lock, so the log's own failure, logged from inside the sink, is
    refused there rather than met by the lock the sink holds.
    """
    error = logger.level("ERROR").no

    def admitted(logged: "LogRecord") -> bool:
        return _UNLOGGED not in logged["extra"] and shown(logged)

    def sink(message: "Message") -> None:
        logged = message.record
        exception = logged["exception"]
        detail = (
            ""
            if exception is None or exception.value is None
            else f": {type(exception.value).__name__}: {exception.value}"
        )
        record(
            Logged(
                level="error" if logged["level"].no >= error else "warning",
                source=f"{logged['name']}:{logged['function']}",
                message=f"{logged['message']}{detail}",
                where=f"{logged['file'].path}:{logged['line']}",
                stacktrace=() if exception is None or exception.value is None else chain(exception.value),
            )
        )

    return logger.add(sink, level="WARNING", filter=admitted)


def tail(directory: Path, count: int) -> tuple[list[str], int]:
    """The last count complete lines of the log, and the log offset just past them, where following it begins."""
    bases = segments(directory)
    if not bases:
        return [], 0
    *closed, active = bases
    # [LAW:no-ambient-temporal-coupling] the end is found once, and the lines are read back from it: a line written
    # while they are read is past the offset, and is following's to tell.
    with held(segment(directory, active)) as log:
        end = complete(log)
        older = (line for base in reversed(closed) for line in newest_first(segment(directory, base)))
        newest = list(itertools.islice(itertools.chain(before(log, end), older), max(count, 0)))
    return newest[::-1], active + end


@dataclass(frozen=True)
class Batch:
    lines: list[str]
    end: int
    incomplete: bool


def batches(directory: Path) -> Iterator[Batch]:
    """Read each segment once, oldest first, including whether its last line is still open."""
    for base in segments(directory):
        yield _lines(segment(directory, base), 0)


def forwards(directory: Path) -> Iterator[str]:
    """Every complete line of the log, oldest first."""
    for batch in batches(directory):
        yield from batch.lines


def backwards(directory: Path) -> Iterator[str]:
    """Every complete line of the log, newest first, reading no further back than the caller asks."""
    for base in reversed(segments(directory)):
        yield from newest_first(segment(directory, base))


def follow(directory: Path, offset: int, poll: Callable[[], None]) -> Iterator[str]:
    """Each complete line written to the log past offset, calling poll between reads, for as long as the caller asks."""
    while True:
        lines, offset = past(directory, offset)
        yield from lines
        poll()


def past(directory: Path, offset: int) -> tuple[list[str], int]:
    """The complete lines past offset in the segment that holds it, and the log offset to read from next."""
    # [LAW:no-ambient-temporal-coupling] listed before the segment is read: a segment with a later one in this listing was
    # closed before it, so the read has every line the segment will ever hold, and reading goes on at the later one.
    bases = segments(directory)
    if not bases:
        return [], offset
    # An offset this log never handed out - behind retention, or past the end of or mid-line in a log begun again from
    # zero - goes on at the oldest segment kept. Behind retention, the Rolled line naming the segment missed is ahead. A
    # log begun again that has a line ending just before the offset is read on from there, its start unseen.
    held = bisect_right(bases, offset)
    if held == 0 or not _starts_a_line(segment(directory, bases[held - 1]), offset - bases[held - 1]):
        offset, held = bases[0], 1
    base = bases[held - 1]
    batch = _lines(segment(directory, base), offset - base)
    return batch.lines, (bases[held] if held < len(bases) else base + batch.end)


def _starts_a_line(path: Path, at: int) -> bool:
    """Whether a line of path begins at byte at: every offset a reader is given is a segment's base or follows a newline."""
    if at == 0:
        return True
    try:
        with path.open("rb") as log:
            log.seek(at - 1)
            return log.read(1) == b"\n"
    except FileNotFoundError:
        return False


def _lines(path: Path, start: int) -> Batch:
    """The complete lines in path from start on, and the offset just past them: a line still being written is left for
    the next read. A segment retention has deleted holds none."""
    try:
        with path.open("rb") as log:
            log.seek(start)
            data = log.read()
    except FileNotFoundError:
        return Batch([], start, False)
    end = data.rfind(b"\n") + 1
    return Batch([text(line) for line in data[:end].split(b"\n")[:-1]], start + end, end < len(data))
