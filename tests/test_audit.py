"""The audit log: what is written, how it reads back, and what becomes a line when writing or encoding fails."""

import asyncio
import json
import shutil
import threading
import tracemalloc
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, override

import pytest
from conftest import leveled, patiently
from fakeparties import main_on_fakes
from fixtures.clocks import Interrupting
from fixtures.sessionregistry import new_sessions
from loguru import logger
from pipecat.utils.errors import ErrorCategory

from hands.brain.stage import HandsAsked, UserAsked
from hands.clock import SYSTEM
from hands.core.effects import (
    Audit,
    Compare,
    Deny,
    Effect,
    Holding,
    HoldingBehind,
    NoneBehind,
    QueuedBehind,
    Reply,
    Snapshot,
    Submitted,
    Summarise,
    ToldByRecord,
    Unfiled,
    Unmatched,
    Unregistered,
    Withdraw,
)
from hands.core.events import (
    Abandoned,
    Joined,
    PermissionRequested,
    Prompted,
    Read,
    Removed,
    StatusReported,
    Stopped,
    Tick,
    Unqueued,
)
from hands.core.front import SessionInFront
from hands.core.permissions import Answer, NotWaiting, Permission
from hands.core.session import Membership, PromptId, RequestId, SessionId, Told
from hands.core.status import Busy, Report, Stamp
from hands.core.wire import Answered, Exchanged, Garbled, MainTurn, Reached, Unfinished, Unkept, Unreached
from hands.daemon import cli
from hands.sessions import audit
from hands.sessions.audit import (
    AuditLog,
    Entry,
    Logged,
    Record,
    Replied,
    Transcribed,
    encoded,
    follow,
    jsonable,
    logged_to,
    segment,
    segments,
    tail,
)
from hands.sessions.delta import NoChanges
from hands.sessions.home import Home
from hands.sessions.model_facts import ModelFailed
from hands.sessions.registry import EFFECT_KINDS, Performed
from hands.sessions.wide import WideEvent, annotate, begun, fail, root, unit
from hands.virtualclock import VirtualClock
from hands.voice.clips import Clip
from hands.voice.tool import Called, audited, tool

# When hands heard a Stop, on the clock Claude Code stamps a status with.
STOP_HEARD = Stamp(1500)
STOP_REQUEST = RequestId("stop")

AT = datetime(2026, 9, 14, 12, 0, 0, 123000, tzinfo=UTC)


def member() -> Membership:
    return Membership(SessionId("s1"), pid=4242, cwd=Path("/code/cc-hands"), transcript=Path("/nowhere/s1.jsonl"))


def lines(log: Path) -> list[dict[str, Any]]:
    """Every line of the log, its segments read oldest first."""
    return [json.loads(line) for base in segments(log) for line in segment(log, base).read_text().splitlines()]


class Baselining(NoChanges):
    """Baselines each turn as a repository reader does, in a unit of work of its own, and reads nothing."""

    def __init__(self, record: Record) -> None:
        self._record = record

    @override
    async def snapshot(self, session: SessionId, cwd: Path) -> None:
        with unit("delta.baseline", self._record, begun(SYSTEM)):
            pass


class Hanging(NoChanges):
    """Baselines no turn before it is cut short, as a reader whose repository never answers."""

    def __init__(self) -> None:
        self.begun = asyncio.Event()

    @override
    async def snapshot(self, session: SessionId, cwd: Path) -> None:
        self.begun.set()
        await asyncio.Event().wait()


class Slow(NoChanges):
    """Baselines a turn once the test lets its repository answer, as a reader whose repository is slow."""

    def __init__(self) -> None:
        self.begun = asyncio.Event()
        self.answer = asyncio.Event()

    @override
    async def snapshot(self, session: SessionId, cwd: Path) -> None:
        self.begun.set()
        await self.answer.wait()


def applied(recorded: list[Entry]) -> list[WideEvent]:
    """The event of each event or answer the registry applied, in the order they ended."""
    return [entry for entry in recorded if isinstance(entry, WideEvent) and entry.event == "applied"]


def effects(event: WideEvent) -> list[Performed]:
    """Each effect an applied event called for, as it was performed."""
    called = event.facts["effects"]
    assert isinstance(called, tuple)
    return [each for each in called if isinstance(each, Performed)]


def performed(event: WideEvent) -> list[tuple[Effect, str]]:
    """Each effect an applied event called for, with how its performing went."""
    return [(each.effect, each.outcome) for each in effects(event)]


def test_an_entry_is_its_type_and_fields_nested_values_alike() -> None:
    assert jsonable(Performed(Reply(SessionId("s1"), RequestId("r1"), Withdraw()), "ok", 0.25, None)) == {
        "type": "Performed",
        "effect": {"type": "Reply", "session": "s1", "request": "r1", "reply": {"type": "Withdraw"}},
        "outcome": "ok",
        "duration_ms": 0.25,
        "error": None,
    }
    assert jsonable(Joined(member(), "startup")) == {
        "type": "Joined",
        # fritter is the socket to type into this session, and null for a session nobody
        # wrapped; it is in the log because "why could hands not type into that one" is
        # a question the log should be able to answer.
        "membership": {
            "type": "Membership",
            "id": "s1",
            "pid": 4242,
            "cwd": "/code/cc-hands",
            "transcript": "/nowhere/s1.jsonl",
            "fritter": None,
            "ordinary": None,
        },
        "source": "startup",
    }


def test_a_value_the_log_cannot_write_is_refused_rather_than_guessed_at() -> None:
    with pytest.raises(TypeError, match="cannot encode a bytes"):
        encoded(Called({"odd": b"\x00"}, None))


def test_the_log_is_the_user_s_alone_to_read_whether_it_is_new_or_was_there(tmp_path: Path) -> None:
    fresh = tmp_path / "fresh"
    AuditLog(fresh, clock=lambda: AT).record(Transcribed("send it"))
    there = tmp_path / "there"
    there.mkdir(mode=0o755)
    AuditLog(there, clock=lambda: AT)
    assert [path.stat().st_mode & 0o777 for path in (fresh, segment(fresh, 0), there)] == [0o700, 0o600, 0o700]


def test_each_entry_is_one_line_stamped_with_when_it_was_written(tmp_path: Path) -> None:
    log = AuditLog(tmp_path / "deep" / "audit", clock=lambda: AT)
    log.record(Transcribed("send it"))
    log.record(Replied("Sent to cc-hands.", interrupted=False))
    assert lines(tmp_path / "deep" / "audit") == [
        {"at": "2026-09-14T12:00:00.123+00:00", "level": "info", "type": "Transcribed", "text": "send it"},
        {
            "at": "2026-09-14T12:00:00.123+00:00",
            "level": "info",
            "type": "Replied",
            "text": "Sent to cc-hands.",
            "interrupted": False,
        },
    ]


def test_a_line_is_an_error_when_it_is_a_failure_or_says_what_failed_and_nothing_else_is(tmp_path: Path) -> None:
    path = tmp_path / "audit"
    log = AuditLog(path, clock=lambda: AT)
    log.record(Logged(level="error", source="hands.x:f", message="broke", where="/x.py:1", stacktrace=()))
    with unit("name.judged", log.record, begun(SYSTEM)):
        pass
    with unit("name.judged", log.record, begun(SYSTEM)):
        fail("timed out")
    for reply in (
        Reached(200, 0.0, 0.0, 2, Answered({"input_tokens": 3})),
        Reached(429, 0.0, 0.0, 2, Answered({"type": "error", "error": {"type": "rate_limit_error"}})),
        Reached(200, 0.0, 0.0, 2, Garbled("the stream ended early")),
        Reached(200, 0.0, 0.0, 2, Unkept()),
        Unreached("ClientConnectorError: no route", 0.0),
        Unfinished("RuntimeError: the client broke", 0.0),
    ):
        log.record(
            Exchanged(
                "x",
                SessionId("s1"),
                MainTurn(None),
                None,
                "POST",
                "/v1/messages",
                2,
                (),
                0.0,
                0.0,
                reply,
                False,
                root(SYSTEM),
            )
        )
    assert [(line["type"], line["level"]) for line in lines(path)] == [
        ("Logged", "error"),
        ("WideEvent", "info"),
        ("WideEvent", "error"),
        ("Exchanged", "info"),
        ("Exchanged", "error"),
        ("Exchanged", "error"),
        ("Exchanged", "info"),
        ("Exchanged", "error"),
        ("Exchanged", "error"),
    ]
    assert lines(path)[6]["reply"]["body"] == {"type": "Unkept"}


def test_text_cut_mid_emoji_is_a_line_that_reads_back_as_it_was_and_whole_characters_are_written_as_themselves(
    tmp_path: Path,
) -> None:
    log = AuditLog(tmp_path / "audit", clock=lambda: AT)
    log.record(Transcribed("cut \ud83d, whole \U0001f600 é"))
    assert lines(tmp_path / "audit") == [
        {
            "at": "2026-09-14T12:00:00.123+00:00",
            "level": "info",
            "type": "Transcribed",
            "text": "cut \ud83d, whole \U0001f600 é",
        }
    ]
    assert "cut \\ud83d, whole \U0001f600 é" in segment(tmp_path / "audit", 0).read_text(encoding="utf-8")


def test_the_tail_is_the_newest_complete_lines_and_following_picks_up_where_it_ended(tmp_path: Path) -> None:
    log = tmp_path / "audit"
    assert tail(log, 5) == ([], 0)
    log.mkdir()
    segment(log, 0).write_text("one\ntwo\nthree\npart")
    newest, offset = tail(log, 2)
    assert (newest, offset) == (["two", "three"], 14)

    looks: list[str] = []
    followed = follow(log, offset, lambda: looks.append("look"))
    with segment(log, 0).open("a") as active:
        active.write("ial\nfour\n")
    assert [next(followed), next(followed)] == ["partial", "four"]


def test_the_log_never_holds_more_than_two_segments_of_the_bound(tmp_path: Path) -> None:
    log = tmp_path / "audit"
    writer = AuditLog(log, clock=lambda: AT, segment_bytes=1000)
    seen: set[int] = set()
    for number in range(200):
        writer.record(Transcribed(f"line {number}"))
        seen.update(segments(log))
        assert len(segments(log)) <= 2
        assert all(segment(log, base).stat().st_size <= 1000 for base in segments(log))
    closed, active = segments(log)
    assert segment(log, closed).stat().st_mode & 0o777 == 0o600
    # A segment is named by its base offset: where the one before it ended.
    assert active == closed + segment(log, closed).stat().st_size
    # The new segment records which older segments will be removed after the append.
    first, second = [json.loads(line) for line in segment(log, active).read_text().splitlines()][:2]
    assert first["type"] == "Rolled"
    assert first["base"] == active
    assert first["to_remove"] == [max(base for base in seen if base < closed)]
    assert second["type"] == "Transcribed"
    assert lines(log)[-1]["text"] == "line 199"


def test_a_reader_following_the_log_across_a_roll_loses_no_line(tmp_path: Path) -> None:
    log = tmp_path / "audit"
    writer = AuditLog(log, clock=lambda: AT, segment_bytes=1000)
    writer.record(Transcribed("before"))
    _, offset = tail(log, 1)
    followed = follow(log, offset, lambda: None)
    # Enough between two reads to roll the log once, with lines left unread in the segment closed.
    for number in range(15):
        writer.record(Transcribed(f"line {number}"))
    assert len(segments(log)) == 2
    read = [json.loads(next(followed)) for _ in range(16)]
    assert [line["text"] for line in read if line["type"] == "Transcribed"] == [
        f"line {number}" for number in range(15)
    ]
    assert [line["type"] for line in read].count("Rolled") == 1


def test_a_roll_just_after_the_reader_lists_the_segments_loses_no_line_and_tells_none_twice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log = tmp_path / "audit"
    writer = AuditLog(log, clock=lambda: AT, segment_bytes=400)
    writer.record(Transcribed("before"))
    _, offset = tail(log, 1)
    listed = audit.segments
    rolled = iter([True])

    def then_rolled(directory: Path) -> list[int]:
        found = listed(directory)
        for _ in zip(range(1), rolled, strict=False):
            for number in range(5):
                writer.record(Transcribed(f"line {number}"))
        return found

    monkeypatch.setattr(audit, "segments", then_rolled)
    followed = follow(log, offset, lambda: None)
    read = [json.loads(next(followed)) for _ in range(6)]
    assert len(listed(log)) == 2
    assert [line["text"] for line in read if line["type"] == "Transcribed"] == [f"line {number}" for number in range(5)]


def test_a_reader_behind_retention_goes_on_at_the_oldest_segment_kept(tmp_path: Path) -> None:
    log = tmp_path / "audit"
    log.mkdir()
    segment(log, 100).write_text("kept\n")
    assert next(follow(log, 40, lambda: None)) == "kept"


def test_a_reader_past_the_end_of_a_log_begun_again_goes_on_at_its_start(tmp_path: Path) -> None:
    log = tmp_path / "audit"
    log.mkdir()
    segment(log, 0).write_text("fresh\n")
    assert next(follow(log, 50_000_000, lambda: None)) == "fresh"
    # Begun again and grown past the offset, which now falls inside a line.
    segment(log, 0).write_text("a line longer than the offset\n")
    assert next(follow(log, 5, lambda: None)) == "a line longer than the offset"


def test_a_log_deleted_under_its_writer_begins_again_at_the_next_line(tmp_path: Path) -> None:
    log = tmp_path / "audit"
    writer = AuditLog(log, clock=lambda: AT, segment_bytes=1000)
    for number in range(20):
        writer.record(Transcribed(f"line {number}"))
    shutil.rmtree(log)
    writer.record(Transcribed("after"))
    assert segments(log) == [0]
    assert [line["text"] for line in lines(log)] == ["after"]


def test_a_writer_appends_to_the_segment_another_writer_rolled_to(tmp_path: Path) -> None:
    log = tmp_path / "audit"
    first = AuditLog(log, clock=lambda: AT, segment_bytes=1000)
    second = AuditLog(log, clock=lambda: AT, segment_bytes=1000)
    for number in range(15):
        second.record(Transcribed(f"line {number}"))
    first.record(Transcribed("first"))
    assert lines(log)[-1]["text"] == "first"
    newest = [json.loads(line) for line in segment(log, segments(log)[-1]).read_text().splitlines()]
    assert newest[0]["type"] == "Rolled"
    assert newest[-1]["text"] == "first"


def test_a_failed_prune_keeps_the_saved_receipt_and_reports_only_the_retention_problem(tmp_path: Path) -> None:
    writer = AuditLog(tmp_path, clock=lambda: AT, segment_bytes=1)
    writer.record(Transcribed("old"))
    writer.record(Transcribed("recent"))
    # An obsolete segment that can be listed but cannot be unlinked as a file.
    oldest = segment(tmp_path, 0)
    oldest.unlink()
    oldest.mkdir()
    warnings: list[str] = []
    sink = logger.add(lambda message: warnings.append(message.record["message"]), level="WARNING")
    try:
        writer.record(Transcribed("new"))
    finally:
        logger.remove(sink)
    [warning] = warnings
    assert "remove older history" in warning
    assert not writer.incomplete
    assert writer.cleanup_pending
    assert json.loads(tail(tmp_path, 1)[0][0])["text"] == "new"
    oldest.rmdir()
    writer.record(Transcribed("after recovery"))
    assert not writer.cleanup_pending
    assert len(segments(tmp_path)) == 2


def test_a_roll_whose_line_is_not_written_deletes_nothing_and_the_next_line_rolls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log = tmp_path / "audit"
    writer = AuditLog(log, clock=lambda: AT, segment_bytes=1000)
    while len(segments(log)) < 2:
        writer.record(Transcribed("filling"))
    before = segments(log)
    opened = audit._private
    refused: list[str] = []

    def full(path: str, flags: int) -> int:
        if Path(path) != segment(log, before[-1]):
            refused.append(path)
            raise OSError(28, "No space left on device")
        return opened(path, flags)

    with monkeypatch.context() as patched:
        patched.setattr(audit, "_private", full)
        while not refused:
            writer.record(Transcribed("filling"))
    assert segments(log) == before
    writer.record(Transcribed("kept"))
    assert segments(log) == [before[-1], before[-1] + segment(log, before[-1]).stat().st_size]
    newest = [json.loads(line) for line in segment(log, segments(log)[-1]).read_text().splitlines()]
    assert newest[0] == {**newest[0], "type": "Rolled", "to_remove": [before[0]]}
    assert [line["type"] for line in newest] == ["Rolled", "Transcribed"]
    assert newest[1]["text"] == "kept"


def test_a_line_torn_at_the_end_of_the_log_is_ended_before_the_next(tmp_path: Path) -> None:
    log = tmp_path / "audit"
    writer = AuditLog(log, clock=lambda: AT)
    writer.record(Transcribed("before"))
    with segment(log, 0).open("a") as torn:
        torn.write('{"at": "2026-09-14T12:00:00.123+00:00", "lev')
    writer.record(Transcribed("after"))
    *_, cut, after = segment(log, 0).read_text().splitlines()
    assert cut.endswith('"lev')
    assert json.loads(after)["text"] == "after"


def test_writers_in_many_threads_roll_one_log_with_no_segment_overlapping_another(tmp_path: Path) -> None:
    log = tmp_path / "audit"
    writers = [AuditLog(log, clock=lambda: AT, segment_bytes=2000) for _ in range(4)]

    def write(writer: AuditLog) -> None:
        for number in range(100):
            writer.record(Transcribed(f"line {number}"))

    threads = [threading.Thread(target=write, args=(writer,)) for writer in writers]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    closed, active = segments(log)
    assert active == closed + segment(log, closed).stat().st_size
    assert all(isinstance(line, dict) for line in lines(log))


def test_the_tail_reaches_into_the_older_segment_when_the_active_one_is_short(tmp_path: Path) -> None:
    log = tmp_path / "audit"
    log.mkdir()
    segment(log, 0).write_text("one\ntwo\n")
    segment(log, 8).write_text("three\n")
    assert tail(log, 2) == (["two", "three"], 14)


def test_the_tail_of_a_full_segment_is_read_without_reading_the_segment(tmp_path: Path) -> None:
    log = tmp_path / "audit"
    log.mkdir()
    size = 64 * 1024 * 1024
    with segment(log, 0).open("wb") as full:
        # One line as long as a full segment, then the newest lines.
        full.truncate(size)
        full.seek(size)
        full.write(b"\none\ntwo\nthree\npart")
    tracemalloc.start()
    try:
        found = tail(log, 2)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert found == (["two", "three"], size + 15)
    assert peak < 1024 * 1024


def test_the_tail_of_a_log_whose_active_segment_holds_no_complete_line_is_the_older_segments_and_following_begins_at_the_active_one(
    tmp_path: Path,
) -> None:
    log = tmp_path / "audit"
    log.mkdir()
    segment(log, 0).write_text("one\ntwo\n")
    segment(log, 8).write_text("part")
    assert tail(log, 5) == (["one", "two"], 8)
    assert tail(log, 0) == ([], 8)
    with segment(log, 8).open("a") as active:
        active.write("ial\n")
    assert next(follow(log, 8, lambda: None)) == "partial"


def test_a_line_separator_json_leaves_raw_is_inside_its_line_however_the_log_is_read(tmp_path: Path) -> None:
    log = tmp_path / "audit"
    writer = AuditLog(log, clock=lambda: AT)
    for text in ("first", "a\u2028b\x85c", "last"):
        writer.record(Transcribed(text))
    said = ["first", "a\u2028b\x85c", "last"]
    newest, offset = tail(log, 3)
    assert [json.loads(line)["text"] for line in newest] == said
    assert offset == segment(log, 0).stat().st_size
    assert [json.loads(line)["text"] for line in audit.forwards(log)] == said
    assert [json.loads(line)["text"] for line in audit.backwards(log)] == said[::-1]
    followed = follow(log, 0, lambda: None)
    assert [json.loads(next(followed))["text"] for _ in said] == said


def test_hands_log_says_how_many_lines_it_had_to_print_first_and_where_following_began(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = Home(tmp_path)
    home.audit.mkdir()
    segment(home.audit, 0).write_text('{"n":1}\n{"n":2}\n{"n":3}\n')

    assert main_on_fakes(["--home", str(tmp_path), "log", "-n", "2"], Interrupting(VirtualClock())) == 0
    [command] = [line for line in lines(home.audit) if line.get("event") == "hands.command"]
    assert (command["facts"]["tailed"], command["facts"]["followed_from"]) == (2, 24)


def test_hands_log_prints_a_line_holding_a_line_separator_as_one_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    home = Home(tmp_path)
    AuditLog(home.audit, clock=lambda: AT).record(Transcribed("a\u2028b\u2029c\x85d"))

    assert main_on_fakes(["--home", str(tmp_path), "log", "-n", "1"], Interrupting(VirtualClock())) == 0
    [printed] = capsys.readouterr().out.splitlines()
    assert json.loads(printed)["text"] == "a\u2028b\u2029c\x85d"


def test_a_line_longer_than_a_block_and_lines_that_end_where_a_block_does_are_read_back_whole(tmp_path: Path) -> None:
    log = tmp_path / "audit"
    log.mkdir()
    # Lines far longer than is read at once, of lengths that put a line's end and the middle of a two-byte character
    # at a power of two from the log's end, and a blank line before them.
    block = 64 * 1024
    said = ["first", "", "é" * block, "x" * (3 * block), "y" * (block - 1)]
    segment(log, 0).write_text("".join(f"{line}\n" for line in said) + "part")
    assert tail(log, len(said))[0] == said
    assert list(audit.backwards(log)) == said[::-1]
    assert list(audit.forwards(log)) == said


def test_a_segment_deleted_as_it_is_read_back_holds_no_line(tmp_path: Path) -> None:
    log = tmp_path / "audit"
    log.mkdir()
    segment(log, 0).write_text("one\n")
    segment(log, 4).write_text("two\n")
    newest = audit.backwards(log)
    assert next(newest) == "two"
    segment(log, 0).unlink()
    assert list(newest) == []


def test_a_line_that_rolls_the_log_is_stamped_with_the_rolled_line_in_front_of_it(tmp_path: Path) -> None:
    log = tmp_path / "audit"
    ticks = iter(range(1000))
    writer = AuditLog(log, clock=lambda: AT.replace(second=next(ticks) % 60), segment_bytes=200)
    for number in range(5):
        writer.record(Transcribed(f"line {number}"))
    stamps = [line["at"] for line in lines(log)]
    assert stamps == sorted(stamps)
    newest = [json.loads(line) for line in segment(log, segments(log)[-1]).read_text().splitlines()]
    assert [line["type"] for line in newest][:2] == ["Rolled", "Transcribed"]


def test_a_line_the_disk_will_not_take_is_lost_out_loud_and_the_daemon_carries_on(tmp_path: Path) -> None:
    path = tmp_path / "audit"
    log = AuditLog(path, clock=lambda: AT)
    segment(path, 0).mkdir()  # opening a directory to append fails as a full or read-only disk does
    warnings: list[str] = []
    sink = logger.add(lambda message: warnings.append(message.record["message"]), level="WARNING")
    try:
        log.record(Transcribed("send it"))
    finally:
        logger.remove(sink)
    [warning] = warnings
    assert "Transcribed" in warning
    assert str(path) in warning
    assert "available space" in warning
    assert "folder access" in warning
    assert "project terminal" in warning
    assert "send it" not in warning

    segment(path, 0).rmdir()
    log.record(Transcribed("a later question"))
    [saved] = lines(path)
    assert saved["text"] == "a later question"


def test_following_stops_at_ctrl_c_after_printing_the_newest_lines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    home = Home(tmp_path)
    home.audit.mkdir()
    segment(home.audit, 0).write_text("a\nb\nc\n")

    assert main_on_fakes(["--home", str(tmp_path), "log", "-n", "2"], Interrupting(VirtualClock())) == 0
    assert capsys.readouterr().out == "b\nc\n"


def _hands_logs() -> None:
    """Logs as hands does: under this test module's name, which the terminal's rule counts as a library's."""
    logger.info("an info line")
    logger.warning("a warning")
    logger.error("an error")
    audit.said("an error the log already holds")


def test_a_warning_and_an_error_the_terminal_shows_are_logged_lines_at_their_level_and_info_and_lines_kept_off_are_not() -> (
    None
):
    recorded: list[Entry] = []
    sink = logged_to(recorded.append, cli.on_terminal)
    try:
        _hands_logs()
    finally:
        logger.remove(sink)
    # A library's warning is shown on the terminal, so it is on the log too: the terminal's rule is the log's.
    assert leveled(recorded) == [("warning", "a warning"), ("error", "an error")]


def test_the_log_keeps_only_what_the_terminal_shows() -> None:
    recorded: list[Entry] = []
    sink = logged_to(recorded.append, lambda logged: logged["level"].name == "ERROR")
    try:
        _hands_logs()
    finally:
        logger.remove(sink)
    assert leveled(recorded) == [("error", "an error")]


def test_the_log_failing_while_it_keeps_warnings_is_said_on_the_terminal_and_never_written_back_to_it(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "audit"
    log = AuditLog(path, clock=lambda: AT)
    # The log's directory is now a file: every line it is given fails to be written.
    path.rmdir()
    path.write_text("not a directory")
    shown: list[str] = []
    terminal = logger.add(lambda message: shown.append(message.record["message"]), level="WARNING")
    sink = logged_to(log.record, lambda _: True)
    try:
        logger.warning("a warning")
    finally:
        logger.remove(sink)
        logger.remove(terminal)
    [original, failure] = shown
    assert original == "a warning"
    assert f"couldn’t save a Logged record in {path}" in failure
    assert "Check available space and folder access" in failure
    assert "Check the project terminal before retrying" in failure
    # The failure was refused before the sink's lock: loguru printed no error of its own.
    assert "Logging error in Loguru Handler" not in capfd.readouterr().err


def test_a_batch_the_collector_took_with_a_warning_is_a_warning_line() -> None:
    took = audit.Exported("http://otel.example:4318", "logs", ("00f067aa0ba902b7",), 3.0, None, "2 attributes dropped")
    refused = audit.Exported("http://otel.example:4318", "logs", ("00f067aa0ba902b7",), 3.0, "refused", None)
    whole = audit.Exported("http://otel.example:4318", "logs", ("00f067aa0ba902b7",), 3.0, None, None)
    assert (audit.level(took), audit.level(refused), audit.level(whole)) == ("warning", "error", "info")


async def test_an_event_that_changed_nothing_is_not_a_line_and_one_that_did_is() -> None:
    recorded: list[Entry] = []
    sessions = new_sessions(clock=SYSTEM, record=recorded.append)
    await sessions.apply(Tick(1.0))
    assert recorded == []
    await sessions.apply(Joined(member(), "startup"))
    [event] = recorded
    assert isinstance(event, WideEvent)
    assert (event.event, event.outcome) == ("applied", "ok")
    assert event.facts["applied"] == Joined(member(), "startup")


async def test_an_applied_event_whose_effects_all_succeed_is_one_event_with_each_effect_and_them_counted_by_kind() -> (
    None
):
    recorded: list[Entry] = []
    sessions = new_sessions(clock=SYSTEM, record=recorded.append)
    await sessions.apply(Joined(member(), "startup"))
    stop = Stopped(
        member().id, "done", mode=None, prompt=PromptId("p1"), again=False, heard=STOP_HEARD, request=STOP_REQUEST
    )
    await sessions.apply(stop)
    recorded.clear()
    # Heard again once its turn was told, as an interrupted turn's late Stop is.
    await sessions.apply(stop)
    [event] = recorded
    assert isinstance(event, WideEvent)
    assert event.outcome == "ok"
    assert event.facts["applied"] == stop
    assert performed(event) == [
        (Audit(Unmatched(stop.session, stop.prompt)), "ok"),
        (Reply(stop.session, STOP_REQUEST, Withdraw()), "ok"),
    ]
    # Every kind is counted, 0 for each it did not call for.
    assert event.counts == dict.fromkeys(EFFECT_KINDS, 0) | {"Audit": 1, "Reply": 1}


async def test_an_applied_event_whose_effect_fails_is_one_failed_event_saying_which_effect_and_why() -> None:
    recorded: list[Entry] = []

    def full(message: object) -> None:
        raise OSError("the terminal is gone")

    # The one effect a test can make fail: an audit effect is performed as a line through loguru.
    sink = logger.add(full, level="WARNING", catch=False)
    try:
        sessions = new_sessions(clock=SYSTEM, record=recorded.append)
        never = Prompted(SessionId("never-joined"), at=1.0, mode=None, prompt=PromptId("p1"), text="")
        with pytest.raises(OSError, match="the terminal is gone"):
            await sessions.apply(never)
    finally:
        logger.remove(sink)
    [event] = recorded
    assert isinstance(event, WideEvent)
    assert (event.outcome, event.error) == ("failed", "OSError: the terminal is gone")
    assert performed(event) == [(Audit(Unregistered(never)), "failed")]
    [only] = effects(event)
    assert only.error == "OSError: the terminal is gone"
    assert only.duration_ms is not None
    assert event.counts["Audit"] == 1


async def test_an_event_applied_inside_a_unit_of_work_is_that_units_child() -> None:
    recorded: list[Entry] = []
    sessions = new_sessions(clock=SYSTEM, record=recorded.append)
    with unit("hook", recorded.append, begun(SYSTEM)):
        await sessions.apply(Joined(member(), "startup"))
    event, hook = recorded
    assert isinstance(event, WideEvent)
    assert isinstance(hook, WideEvent)
    assert (event.trace_id, event.parent_id) == (hook.trace_id, hook.span_id)


async def test_an_answer_is_one_applied_event_with_the_reply_it_called_for() -> None:
    recorded: list[Entry] = []
    sessions = new_sessions(clock=SYSTEM, record=recorded.append)
    await sessions.apply(Joined(member(), "startup"))
    asked = PermissionRequested(
        member().id, at=1.0, request=RequestId("r1"), on=Permission(tool="Bash", input={"command": "ls"}), mode=None
    )
    hook = asyncio.create_task(sessions.waited(asked, sessions.hold(asked)))
    await asyncio.sleep(0)
    recorded.clear()
    sessions.answer(RequestId("r1"), Deny("no"))
    await asyncio.wait_for(hook, 1.0)
    [event] = [event for event in applied(recorded) if event.facts["applied"] == Answer(RequestId("r1"), Deny("no"))]
    assert [(type(effect).__name__, outcome) for effect, outcome in performed(event)] == [("Reply", "ok")]


async def test_what_an_effect_opens_is_the_child_of_the_event_that_called_for_it_heard_or_applied_inside_a_unit() -> (
    None
):
    recorded: list[Entry] = []
    sessions = new_sessions(clock=SYSTEM, record=recorded.append, changes=Baselining(recorded.append))
    await sessions.apply(Joined(member(), "startup"))
    with unit("hook", recorded.append, begun(SYSTEM)):
        await sessions.apply(Prompted(member().id, at=1.0, mode=None, prompt=PromptId("p1"), text=""))
    sessions.hear(Prompted(member().id, at=2.0, mode=None, prompt=PromptId("p2"), text=""))
    await asyncio.wait_for(asyncio.gather(*sessions._hearing), 1.0)
    hook = next(entry for entry in recorded if isinstance(entry, WideEvent) and entry.event == "hook")
    baselines = [entry for entry in recorded if isinstance(entry, WideEvent) and entry.event == "delta.baseline"]
    prompted = [event for event in applied(recorded) if isinstance(event.facts["applied"], Prompted)]
    assert [(event.trace_id, event.parent_id) for event in prompted] == [
        (hook.trace_id, hook.span_id),
        (prompted[1].trace_id, None),
    ]
    assert [(baseline.trace_id, baseline.parent_id) for baseline in baselines] == [
        (event.trace_id, event.span_id) for event in prompted
    ]
    # Timed from when it was decided: what its effects did lies inside it.
    assert all(event.started_at <= baseline.started_at for event, baseline in zip(prompted, baselines, strict=True))


async def test_where_a_prompts_words_went_is_handed_over_after_every_telling_decided_before_it() -> None:
    """The brain hears where its words went in its session's order: a turn told before they were taken is heard first,
    however long what was decided ahead of that telling takes, so it is never taken for their answer."""
    handed: list[object] = []
    slow = Slow()
    sessions = new_sessions(clock=SYSTEM, changes=slow, story_sink=handed.append, submitted_sink=handed.append)
    await sessions.apply(Joined(member(), "startup"))
    first, second = (
        Prompted(member().id, at=at, mode=None, prompt=PromptId(prompt), text=words)
        for at, prompt, words in [(1.0, "p1", "first"), (2.0, "p2", "second")]
    )
    sessions.hear(first)
    await asyncio.wait_for(slow.begun.wait(), 1.0)
    # The second prompt tells the turn the first opened, while that turn's baseline is still being taken.
    applying = asyncio.ensure_future(sessions.apply(second))
    slow.answer.set()
    await asyncio.wait_for(applying, 1.0)
    assert handed == [
        Submitted(member().id, PromptId("p1"), "first", queued=False),
        Summarise(member().id, PromptId("p1"), ToldByRecord(), ids=frozenset({PromptId("p1")})),
        Submitted(member().id, PromptId("p2"), "second", queued=False),
    ]


async def test_an_effect_cut_short_is_cancelled_and_those_waiting_on_it_are_not_performed() -> None:
    recorded: list[Entry] = []
    hanging = Hanging()
    sessions = new_sessions(clock=SYSTEM, record=recorded.append, changes=hanging)
    await sessions.apply(Joined(member(), "startup"))
    prompts = [
        Prompted(member().id, at=1.0, mode=None, prompt=PromptId("p1"), text=""),
        Prompted(member().id, at=2.0, mode=None, prompt=PromptId("p2"), text=""),
    ]
    for prompted in prompts:
        sessions.hear(prompted)
    await asyncio.wait_for(hanging.begun.wait(), 1.0)
    # What the daemon's loop does to every task still running as it stops.
    running = [task for task in asyncio.all_tasks() if task is not asyncio.current_task()]
    for task in running:
        task.cancel()
    await asyncio.gather(*running, return_exceptions=True)
    first, second = [
        next(event for event in applied(recorded) if event.facts["applied"] == prompted) for prompted in prompts
    ]
    taken = Submitted(member().id, PromptId("p1"), "", queued=False)
    assert (first.outcome, performed(first)) == (
        "cancelled",
        [(Snapshot(member().id, member().cwd), "cancelled"), (taken, "not performed")],
    )
    # The second prompt ends the first's turn: its telling and its own baseline wait behind the baseline cut short, and never begin.
    told = [
        Compare(member().id, again=False),
        Summarise(member().id, PromptId("p1"), ToldByRecord(), ids=frozenset({PromptId("p1")})),
        Snapshot(member().id, member().cwd),
        Submitted(member().id, PromptId("p2"), "", queued=False),
    ]
    assert (second.outcome, performed(second)) == ("cancelled", [(effect, "not performed") for effect in told])
    assert [each.duration_ms is None for each in effects(first) + effects(second)] == [
        False,
        True,
        True,
        True,
        True,
        True,
    ]


async def test_an_answer_to_a_request_nothing_waits_on_is_no_applied_event() -> None:
    recorded: list[Entry] = []
    sessions = new_sessions(clock=SYSTEM, record=recorded.append)
    await sessions.apply(Joined(member(), "startup"))
    recorded.clear()
    assert sessions.answer(RequestId("gone"), Deny("no")) == NotWaiting(RequestId("gone"))
    assert recorded == []


async def test_a_stop_that_ends_no_turn_is_a_line_saying_so() -> None:
    recorded: list[Entry] = []
    sessions = new_sessions(clock=SYSTEM, record=recorded.append)
    await sessions.apply(Joined(member(), "startup"))
    stop = Stopped(
        member().id, "done", mode=None, prompt=PromptId("p1"), again=False, heard=STOP_HEARD, request=STOP_REQUEST
    )
    await sessions.apply(stop)
    assert all(
        (Audit(Unmatched(stop.session, stop.prompt)), "ok") not in performed(event) for event in applied(recorded)
    )
    # Heard again once its turn was told, as an interrupted turn's late Stop is.
    await sessions.apply(stop)
    assert (Audit(Unmatched(stop.session, stop.prompt)), "ok") in performed(applied(recorded)[-1])


async def test_words_left_waiting_at_a_stop_are_lines_as_it_is_held_and_as_it_baselines_the_turn_they_run_as() -> None:
    """[LAW:nothing-unseen] the facts the queue gives a Stop land on the applied event that decided them."""
    recorded: list[Entry] = []
    sessions = new_sessions(clock=SYSTEM, record=recorded.append)
    await sessions.apply(Joined(member(), "startup"))
    await sessions.apply(StatusReported(member().id, Report(Busy(), Stamp(1000)), at=1.0))
    await sessions.apply(Prompted(member().id, at=1.0, mode=None, prompt=PromptId("p1"), text="Open the turn."))
    await sessions.apply(Prompted(member().id, at=2.0, mode=None, prompt=PromptId("p1"), text="Also: what is 3+3?"))
    stop = Stopped(
        member().id, "done", mode=None, prompt=PromptId("p1"), again=False, heard=STOP_HEARD, request=STOP_REQUEST
    )
    await sessions.apply(stop)
    assert (Audit(HoldingBehind(stop.session, stop.prompt, 1)), "ok") in performed(applied(recorded)[-1])
    await sessions.apply(Read(member().id, STOP_HEARD))
    assert (Audit(QueuedBehind(stop.session, stop.prompt, 1)), "ok") in performed(applied(recorded)[-1])
    await sessions.apply(Unqueued(member().id, Removed("a notification")))
    assert (Audit(Unfiled(stop.session, Removed("a notification"))), "ok") in performed(applied(recorded)[-1])


async def test_a_stop_held_for_words_taken_out_of_the_queue_before_it_fired_is_a_line_as_it_is_let_go_unbaselined() -> (
    None
):
    recorded: list[Entry] = []
    sessions = new_sessions(clock=SYSTEM, record=recorded.append)
    await sessions.apply(Joined(member(), "startup"))
    await sessions.apply(StatusReported(member().id, Report(Busy(), Stamp(1000)), at=1.0))
    await sessions.apply(Prompted(member().id, at=1.0, mode=None, prompt=PromptId("p1"), text="Open the turn."))
    await sessions.apply(Prompted(member().id, at=2.0, mode=None, prompt=PromptId("p1"), text="Also: what is 3+3?"))
    stop = Stopped(
        member().id, "done", mode=None, prompt=PromptId("p1"), again=False, heard=STOP_HEARD, request=STOP_REQUEST
    )
    await sessions.apply(stop)
    await sessions.apply(Unqueued(member().id, Removed("Also: what is 3+3?")))
    assert (Audit(NoneBehind(stop.session, stop.prompt)), "ok") in performed(applied(recorded)[-1])


async def test_a_stop_held_for_its_record_is_a_line_as_it_is_heard_and_again_once_read_through_without_one() -> None:
    recorded: list[Entry] = []
    sessions = new_sessions(clock=SYSTEM, record=recorded.append)
    await sessions.apply(Joined(member(), "startup"))
    await sessions.apply(Prompted(member().id, at=1.0, mode=None, prompt=PromptId("p1"), text=""))
    # Its transcript is read once a status is, so a record could name the Stop.
    await sessions.apply(StatusReported(member().id, Report(Busy(), Stamp(1000)), at=1.0))
    stop = Stopped(
        member().id, "done", mode=None, prompt=PromptId("p2"), again=False, heard=STOP_HEARD, request=STOP_REQUEST
    )
    await sessions.apply(stop)
    held = applied(recorded)[-1]
    assert held.facts["applied"] == stop
    assert performed(held) == [(Audit(Holding(stop.session, stop.prompt)), "ok")]
    await sessions.apply(Read(member().id, Stamp(STOP_HEARD + 999)))
    assert all(
        (Audit(Unmatched(stop.session, stop.prompt)), "ok") not in performed(event) for event in applied(recorded)
    )
    await sessions.apply(Read(member().id, Stamp(STOP_HEARD + 1000)))
    # Its hook is let go only once it is decided.
    assert performed(applied(recorded)[-1]) == [
        (Audit(Unmatched(stop.session, stop.prompt)), "ok"),
        (Reply(stop.session, STOP_REQUEST, Withdraw()), "ok"),
    ]


async def test_a_stop_hook_is_answered_only_once_its_stop_is_decided() -> None:
    """Claude Code waits on the hook, so what deciding the Stop calls for is done before it goes on."""
    sessions = new_sessions(clock=SYSTEM)
    await sessions.apply(Joined(member(), "startup"))
    await sessions.apply(Prompted(member().id, at=1.0, mode=None, prompt=PromptId("p1"), text=""))
    # Its transcript is read once a status is, so a record could name the Stop.
    await sessions.apply(StatusReported(member().id, Report(Busy(), Stamp(1000)), at=1.0))
    hook = asyncio.create_task(
        sessions.stop(
            Stopped(
                member().id,
                "done",
                mode=None,
                prompt=PromptId("p2"),
                again=False,
                heard=STOP_HEARD,
                request=STOP_REQUEST,
            )
        )
    )
    await asyncio.sleep(0)
    assert not hook.done()
    await sessions.apply(Read(member().id, Stamp(STOP_HEARD + 1000)))
    await asyncio.wait_for(hook, 1.0)


async def test_a_stop_hook_says_whether_it_was_decided_or_let_go_by_shutdown_whichever_came_first() -> None:
    """A Stop decided just before shutdown began was decided, though shutdown has since let every hook go."""
    sessions = new_sessions(clock=SYSTEM)
    await sessions.apply(Joined(member(), "startup"))
    await sessions.apply(Prompted(member().id, at=1.0, mode=None, prompt=PromptId("p1"), text=""))
    await sessions.apply(StatusReported(member().id, Report(Busy(), Stamp(1000)), at=1.0))
    decided = asyncio.create_task(
        sessions.stop(
            Stopped(
                member().id,
                "done",
                mode=None,
                prompt=PromptId("p2"),
                again=False,
                heard=STOP_HEARD,
                request=STOP_REQUEST,
            )
        )
    )
    await asyncio.sleep(0)
    # The reducer's Reply resolves the hold, and shutdown begins before the hook's handler runs again.
    sessions._reply(member().id, STOP_REQUEST, Withdraw())
    sessions.release_waiting()
    assert await asyncio.wait_for(decided, 1.0) == "decided"
    await sessions.apply(Prompted(member().id, at=2.0, mode=None, prompt=PromptId("p3"), text=""))
    let_go = asyncio.create_task(
        sessions.stop(
            Stopped(
                member().id,
                "done",
                mode=None,
                prompt=PromptId("p4"),
                again=False,
                heard=Stamp(STOP_HEARD + 2000),
                request=RequestId("let-go"),
            )
        )
    )
    await asyncio.sleep(0)
    sessions.release_waiting()
    assert await asyncio.wait_for(let_go, 1.0) == "released"


async def test_a_stop_hook_is_let_go_once_the_hold_passes_and_the_stop_decided_later_answers_no_hook() -> None:
    """The hold bounds how long Claude Code waits, however slowly the transcript is read."""
    recorded: list[Entry] = []
    clock = VirtualClock()
    sessions = new_sessions(clock=clock, record=recorded.append, stop_hold=0.2)
    await sessions.apply(Joined(member(), "startup"))
    await sessions.apply(Prompted(member().id, at=1.0, mode=None, prompt=PromptId("p1"), text=""))
    await sessions.apply(StatusReported(member().id, Report(Busy(), Stamp(1000)), at=1.0))
    stop = Stopped(
        member().id, "done", mode=None, prompt=PromptId("p2"), again=False, heard=STOP_HEARD, request=STOP_REQUEST
    )
    holding = asyncio.ensure_future(sessions.stop(stop))
    await clock.scheduled(0.2)
    clock.advance(0.2)
    assert await holding == "let go"
    abandoned = Abandoned(stop.session, STOP_REQUEST, 0.2)
    await patiently(
        lambda: any(entry.facts["applied"] == abandoned for entry in applied(recorded)),
        lambda: applied(recorded),
    )
    await sessions.apply(Read(member().id, Stamp(STOP_HEARD + 1000)))
    assert performed(applied(recorded)[-1]) == [(Audit(Unmatched(stop.session, stop.prompt)), "ok")]


async def test_a_stop_heard_as_the_daemon_shuts_down_is_still_applied() -> None:
    """Letting every hook go at shutdown lets go of its wait, not of what it says happened."""
    sessions = new_sessions(clock=SYSTEM)
    await sessions.apply(Joined(member(), "startup"))
    await sessions.apply(Prompted(member().id, at=1.0, mode=None, prompt=PromptId("p1"), text=""))
    sessions.release_waiting()
    await asyncio.wait_for(
        sessions.stop(
            Stopped(
                member().id,
                "done",
                mode=None,
                prompt=PromptId("p1"),
                again=False,
                heard=STOP_HEARD,
                request=STOP_REQUEST,
            )
        ),
        3.0,
    )
    live = sessions.live_session(member().id)
    assert live is not None
    assert live.turn == Told(PromptId("p1"))


def test_hands_log_piped_into_a_reader_that_stops_ends_quietly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = Home(tmp_path)
    home.audit.mkdir()
    segment(home.audit, 0).write_text("a\n")

    def closed(*_: object, **__: object) -> None:
        raise BrokenPipeError

    def discarded(*_: object) -> None:
        pass

    monkeypatch.setattr("builtins.print", closed)
    monkeypatch.setattr(cli.os, "dup2", discarded)
    assert main_on_fakes(["--home", str(tmp_path), "log"], clock=SYSTEM) == 0


def test_hands_log_prints_a_control_json_left_raw_as_its_escape_and_the_line_is_still_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    home = Home(tmp_path)
    home.audit.mkdir()
    segment(home.audit, 0).write_text(json.dumps({"t": "a\x9b2J\x7f\u202eb\x1b"}, ensure_ascii=False) + "\n")

    monkeypatch.setattr(cli, "LOG_POLL_SECONDS", 0)
    assert main_on_fakes(["--home", str(tmp_path), "log"], Interrupting(VirtualClock())) == 0
    printed = capsys.readouterr().out
    assert printed == '{"t": "a\\u009b2J\\u007f\\u202eb\\u001b"}\n'
    assert json.loads(printed) == {"t": "a\x9b2J\x7f\u202eb\x1b"}


async def test_an_entry_the_log_cannot_encode_is_a_failure_line_and_the_daemon_carries_on(tmp_path: Path) -> None:
    path = tmp_path / "audit"
    log = AuditLog(path, clock=lambda: AT)

    async def list_sessions() -> dict[str, object]:
        """List."""
        return {"sessions": object()}

    sink = logged_to(log.record, lambda _: True)
    try:
        assert "sessions" in await audited(SYSTEM, tool(list_sessions), log.record).body()
    finally:
        logger.remove(sink)
    [line] = lines(path)
    assert (line["type"], line["level"]) == ("Logged", "error")
    assert line["message"].startswith(
        "the audit log cannot encode a WideEvent line: the audit log cannot encode a object"
    )


async def test_what_was_heard_where_nothing_waits_on_it_still_fails_loudly() -> None:
    recorded: list[Entry] = []
    logged: list[str] = []
    never = Prompted(SessionId("never-joined"), at=1.0, mode=None, prompt=PromptId("p1"), text="")

    def full(message: object) -> None:
        if "Prompted for session never-joined" in str(message):
            raise OSError("the terminal is gone")

    # The one effect a test can make fail: an audit effect is performed as a line through loguru.
    failing = logger.add(full, level="WARNING", catch=False)
    sink = logger.add(lambda message: logged.append(message.record["message"]), level="ERROR")
    try:
        sessions = new_sessions(clock=SYSTEM, record=recorded.append)
        sessions.hear(never)

        await asyncio.wait_for(
            patiently(
                lambda: "performing what was heard failed: OSError: the terminal is gone" in logged,
                lambda: len(logged),
            ),
            2.0,
        )
    finally:
        logger.remove(failing)
        logger.remove(sink)
    [event] = applied(recorded)
    assert (event.outcome, performed(event)) == ("failed", [(Audit(Unregistered(never)), "failed")])


def test_a_brain_turn_that_failed_is_written_with_what_it_failed_of(tmp_path: Path) -> None:
    path = tmp_path / "audit"
    log = AuditLog(path, clock=lambda: AT)
    with unit("voice.turn", log.record, begun(SYSTEM)):
        annotate(failed=ModelFailed(ErrorCategory.SERVER))
        fail("the brain's turn ended in error: api_error")
    [line] = lines(path)
    assert (line["level"], line["error"]) == ("error", "the brain's turn ended in error: api_error")
    assert line["facts"]["failed"] == {"type": "ModelFailed", "category": "server"}


def test_a_brain_turn_is_written_with_what_was_in_front_as_the_user_asked_it_and_none_for_hands(tmp_path: Path) -> None:
    path = tmp_path / "audit"
    log = AuditLog(path, clock=lambda: AT)
    for asker in (
        UserAsked(
            "screen",
            "push-to-talk",
            SessionInFront("iTerm2", SessionId("s1"), "hands, docs"),
            4.2,
            clip=Clip(17, "push-to-talk"),
        ),
        HandsAsked(),
    ):
        with unit("voice.turn", log.record, begun(SYSTEM)):
            annotate(asker=asker)
    user, hands = lines(path)
    assert user["facts"]["asker"] == {
        "type": "UserAsked",
        "modality": "screen",
        "opened": "push-to-talk",
        "front": {"type": "SessionInFront", "app": "iTerm2", "session": "s1", "name": "hands, docs"},
        "read_ms": 4.2,
        "reply_to": "desk",
        "clip": {
            "type": "Clip",
            "number": 17,
            "opener": "push-to-talk",
            "call": None,
            "client_recognizes": False,
        },
    }
    assert hands["facts"]["asker"] == {"type": "HandsAsked"}
