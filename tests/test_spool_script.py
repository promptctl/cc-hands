"""The plugin's hook script at its edge: the OS's sh running plugin/hooks/spool.sh as Claude Code runs it, on a PATH of the
system's own directories alone, with nothing of hands' installed or running."""

import asyncio
import fcntl
import hashlib
import json
import os
import socket
import subprocess
from collections.abc import Awaitable, Generator, Mapping
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Protocol, cast

import pytest
from conftest import PLUGIN, SYSTEM_PATH, hook_argv

from hands.core.session import SessionId
from hands.sessions.home import Home
from hands.sessions.hookconfig import OVERVIEW, installed
from hands.sessions.payload import Rejected
from hands.sessions.spool import (
    ASKING,
    HEARING,
    KEPT_DAYS,
    UNNAMED,
    Heard,
    TitleGiven,
    TitleRenamed,
    TitleUnreadable,
    Unheard,
    answer,
    offer_title,
    parse_record,
)
from hands.sessions.spoolreader import DirectoryChanges

pytestmark = pytest.mark.outside

SID = "0f1e2d3c-aaaa-bbbb-cccc-000000000004"
COMMON = {"session_id": SID, "transcript_path": "/nowhere/t.jsonl", "cwd": "/code/a"}
START = {**COMMON, "hook_event_name": "SessionStart", "source": "startup"}
PROMPT = {**COMMON, "hook_event_name": "UserPromptSubmit", "prompt": "hi", "prompt_id": "p1"}
ASK = {**COMMON, "hook_event_name": "PermissionRequest", "tool_name": "Bash", "tool_input": {"command": "ls"}}
STARTED = {"hookEventName": "SessionStart", "additionalContext": OVERVIEW}
COMPACT = (",", ":")


def told(*answer: tuple[str, object]) -> str:
    """What a hook prints: an answer Claude Code reads as JSON, written compact."""
    return json.dumps(dict(answer), separators=COMPACT)


def unwritable(home: Home) -> tuple[str, str]:
    """What a hook that could not write its record tells its session."""
    return ("systemMessage", f"hands cannot hear this session: its hooks cannot write to {home.spool}")


def environment(home: Home, given: Mapping[str, str] = {}) -> dict[str, str]:
    """What Claude Code hands a hook here, in the test's environment: the system's PATH alone, so no hands and no Python
    of hands' is on it."""
    return {**os.environ, "PATH": SYSTEM_PATH, "HOME": str(home.root.parent), "HANDS_HOME": str(home.root), **given}


async def started(
    home: Home, payload: Mapping[str, object], given: Mapping[str, str] = {}
) -> asyncio.subprocess.Process:
    event = str(payload["hook_event_name"])
    process = await asyncio.create_subprocess_exec(
        *[argument.replace("${CLAUDE_PLUGIN_ROOT}", str(PLUGIN)) for argument in hook_argv(event)],
        env=environment(home, given),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    assert process.stdin is not None
    # Compact, as Claude Code writes a hook's payload (JSON.stringify).
    process.stdin.write(json.dumps(payload, separators=COMPACT).encode())
    process.stdin.close()
    return process


async def run(home: Home, payload: Mapping[str, object], given: Mapping[str, str] = {}) -> tuple[int | None, str, str]:
    process = await started(home, payload, given)
    stdout, stderr = await process.communicate()
    return process.returncode, stdout.decode(), stderr.decode()


def lines(path: Path) -> list[bytes]:
    """The lines of a spool file, but the empty ones the script writes between records."""
    return [line for line in path.read_bytes().split(b"\n") if line]


def records(home: Home, session: str = SID) -> list[Heard | Unheard]:
    return [parse_record(home.spool, line) for line in lines(home.spool / f"{session}.jsonl")]


@contextmanager
def hands_hearing(home: Home) -> Generator[None]:
    """A hands hearing the spool, as far as a hook can tell: the lock on its hearing file held, as hands holds it."""
    home.spool.mkdir(parents=True, exist_ok=True)
    held = os.open(home.spool / HEARING, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(held, fcntl.LOCK_EX)
        yield
    finally:
        os.close(held)


@pytest.fixture
def home(tmp_path: Path) -> Home:
    return Home(tmp_path / ".hands")


async def test_a_hook_spools_its_payload_whole_with_its_claude_process_and_returns_saying_nothing(home: Home) -> None:
    assert await run(home, PROMPT) == (0, "", "")
    [record] = records(home)
    assert isinstance(record, Heard)
    # The script's parent: the claude process, as Claude Code spawns it; here, this test.
    assert (record.pid, record.fritter, record.reply, record.title, dict(record.hook.fields)) == (
        os.getpid(),
        None,
        None,
        None,
        PROMPT,
    )


async def test_a_big_payload_is_spooled_whole(home: Home) -> None:
    big = {**PROMPT, "prompt": "x" * 300_000}
    assert await run(home, big) == (0, "", "")
    [record] = records(home)
    assert isinstance(record, Heard)
    assert record.hook.fields["prompt"] == big["prompt"]


async def test_a_session_is_told_as_it_starts_to_end_every_turn_on_a_speakable_overview(home: Home) -> None:
    assert await run(home, START) == (0, told(("hookSpecificOutput", STARTED)), "")


async def test_a_session_whose_hooks_cannot_write_to_the_spool_is_told_so_where_its_user_reads_them(home: Home) -> None:
    # Where the spool would be is a file, so no record can be made in it.
    home.root.mkdir()
    _ = home.spool.write_text("")
    assert await run(home, START) == (0, told(("hookSpecificOutput", STARTED), unwritable(home)), "")
    assert await run(home, PROMPT) == (0, told(unwritable(home)), "")
    assert await run(home, ASK) == (0, told(unwritable(home)), "")
    # In the background, where what a hook says goes to the model and not to its user, it says nothing.
    assert await run(home, {**COMMON, "hook_event_name": "PostToolUse", "tool_name": "Bash"}) == (0, "", "")


async def test_the_fritter_wrapping_the_session_is_recorded_whatever_its_path_holds(home: Home) -> None:
    for address in ("/tmp/fritter-abc/session.sock", '/tmp/a "quoted" \\ dir/session.sock'):
        assert await run(home, PROMPT, {"FRITTER_SOCKET": address}) == (0, "", "")
    assert [record.fritter for record in records(home) if isinstance(record, Heard)] == [
        Path("/tmp/fritter-abc/session.sock"),
        Path('/tmp/a "quoted" \\ dir/session.sock'),
    ]


def test_installed_hook_distinguishes_keyboard_receipts_from_task_notifications(home: Home) -> None:
    home.root.mkdir()
    home.application_marker.touch()
    receipts: list[dict[str, object]] = []

    notification = "<task-notification>\n<task-id>done</task-id>\n<status>completed</status>\n</task-notification>"
    with TemporaryDirectory(prefix="hands-hook-", dir="/tmp") as directory, socket.socket(socket.AF_UNIX) as listener:
        address = str(Path(directory) / "session.sock")
        listener.bind(address)
        listener.listen()
        listener.settimeout(3)
        payload = Path(directory) / "payload.json"
        for prompt in (" hello ", notification):
            _ = payload.write_text(json.dumps({**PROMPT, "prompt": prompt}, separators=COMPACT))
            with payload.open("rb") as source, subprocess.Popen(
                ["/bin/sh", "-c", installed(home)],
                env=environment(home, {"FRITTER_SOCKET": address}),
                stdin=source,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            ) as process:
                connection = listener.accept()[0]
                with connection, connection.makefile("rb") as data:
                    connection.settimeout(3)
                    receipts.append(cast(dict[str, object], json.loads(data.readline())))
                assert process.communicate(timeout=3) == (b"", b"")
                assert process.returncode == 0
    typed, background = receipts
    assert typed["notification"] is False
    assert typed["digest"] == hashlib.sha256(b" hello ").hexdigest()
    assert typed["kept"] == hashlib.sha256(b"hello").hexdigest()
    assert background["notification"] is True
    assert [record.hook.fields["prompt"] for record in records(home) if isinstance(record, Heard)] == [
        " hello ", notification,
    ]


@pytest.mark.parametrize("session", ["../../escape", "has_underscore"])
async def test_a_session_id_hands_would_refuse_is_spooled_apart(home: Home, session: str) -> None:
    assert await run(home, {**PROMPT, "session_id": session}) == (0, "", "")
    assert [path.name for path in home.spool.iterdir()] == [f"{UNNAMED}.jsonl"]
    [record] = records(home, UNNAMED)
    assert isinstance(record, Heard)
    with pytest.raises(Rejected):
        _ = record.hook.session_id()


async def test_a_fritter_address_holding_a_line_break_is_no_address(home: Home) -> None:
    assert await run(home, PROMPT, {"FRITTER_SOCKET": "/tmp/a\nb.sock"}) == (0, "", "")
    assert [record.fritter for record in records(home) if isinstance(record, Heard)] == [None]


NAMED = {"hookSpecificOutput": {"hookEventName": "UserPromptSubmit", "sessionTitle": "naming fix"}}


# The title the session held as its name was decided, as Claude Code writes it (JSON.stringify).
HELD = "tmux pr review"
TITLED = '{"type":"custom-title","customTitle":"tmux pr review","sessionId":"s"}'
# The transcript a name is decided against, and how far it was read to decide it: all of it.
TRANSCRIPT = f'{TITLED}\n{{"type":"user","message":{{"content":"hi"}}}}\n'
DECIDED = len(TRANSCRIPT)


def guarded_title(home: Home) -> Path:
    return home.spool / f"{SID}.{os.getpid()}.abcd1234.title"


def offer_for_hook(home: Home, against: str | None, through: int, transcript: Path | None = None) -> None:
    home.spool.mkdir(parents=True, exist_ok=True)
    _ = (home.spool / f".{SID}.{os.getpid()}.naming").write_text("abcd1234\n")
    stamp = transcript.stat() if transcript is not None else None
    file_id = f"{stamp.st_dev}:{stamp.st_ino}" if stamp is not None else "0:0"
    offer_title(home.spool, SessionId(SID), NAMED, against, through, guarded=guarded_title(home),
                decision="decision", file_id=file_id)


def decided(home: Home, tmp_path: Path, against: str | None = HELD) -> dict[str, object]:
    """A prompt whose transcript is `tmp_path`/t.jsonl, a name hands decided against all of it, Claude Code holding
    `against`, waiting for it."""
    transcript = tmp_path / "t.jsonl"
    _ = transcript.write_text(TRANSCRIPT)
    offer_for_hook(home, against, DECIDED, transcript)
    return {**PROMPT, "transcript_path": str(transcript)}


async def test_a_name_left_for_the_session_is_given_at_its_next_prompt_once_and_said_in_its_record(
    home: Home, tmp_path: Path
) -> None:
    prompt = decided(home, tmp_path)
    code, stdout, stderr = await run(home, prompt)
    assert (code, json.loads(stdout), stderr) == (0, NAMED, "")
    assert not guarded_title(home).exists()
    assert await run(home, {**prompt, "prompt_id": "p2"}) == (0, "", "")
    assert [record.title for record in records(home) if isinstance(record, Heard)] == [TitleGiven(NAMED, DECIDED, "decision"), None]


async def test_a_name_whose_prompt_could_not_be_recorded_is_not_given_but_left_for_the_next(
    home: Home, tmp_path: Path
) -> None:
    prompt = decided(home, tmp_path)
    left = guarded_title(home).read_bytes()
    # Where the session's records would go is a directory, so its record cannot be appended.
    (home.spool / f"{SID}.jsonl").mkdir()
    assert await run(home, prompt) == (0, told(unwritable(home)), "")
    assert guarded_title(home).read_bytes() == left


def written(transcript: Path, record: str) -> None:
    """A record Claude Code wrote to the transcript after hands decided its name against it as it was."""
    with transcript.open("a") as appended:
        _ = appended.write(f"{record}\n")


def renamed(transcript: Path) -> None:
    """The user's /rename, after hands decided its name against the transcript as it was."""
    written(transcript, '{"type":"custom-title","customTitle":"my thing","sessionId":"s"}')


async def test_host_title_survives_same_process_compaction_but_cannot_reach_a_replacement(home: Home, tmp_path: Path) -> None:
    session = SessionId(SID)
    transcript = tmp_path / "session.jsonl"
    _ = transcript.write_text("")
    start = {**START, "source": "startup", "transcript_path": str(transcript)}
    prompt = {**PROMPT, "transcript_path": str(transcript)}
    assert (await run(home, start))[0] == 0
    initial = records(home)[-1]
    assert isinstance(initial, Heard) and initial.incarnation

    def stage(record: Heard, decision: str) -> Path:
        stat = transcript.stat()
        guarded = home.spool / f"{SID}.{record.pid}.{record.incarnation}.title"
        offer_title(home.spool, session, NAMED, None, 0, guarded=guarded, decision=decision,
                    file_id=f"{stat.st_dev}:{stat.st_ino}")
        return guarded

    first = stage(initial, "first")
    marker = home.spool / f".{SID}.{initial.pid}.naming"
    old = first.stat().st_mtime - (KEPT_DAYS + 2) * 86400
    for path in (first, marker):
        os.utime(path, (old, old))
    _ = await run(home, {**START, "session_id": "another-session", "source": "startup"})
    assert first.exists() and marker.exists()
    assert (await run(home, {**start, "source": "compact"}))[0] == 0
    assert (await run(home, prompt))[1] == json.dumps(NAMED)
    assert not first.exists()
    read = records(home)[-1]
    assert isinstance(read, Heard) and read.title == TitleGiven(NAMED, 0, "first")
    assert (await run(home, prompt))[1] == ""
    stale = stage(initial, "second")
    assert (await run(home, {**start, "source": "resume"}))[0] == 0
    offer_title(home.spool, session, NAMED, None, 0)  # legacy offer carries no incarnation
    replacement = records(home)[-1]
    assert isinstance(replacement, Heard) and replacement.incarnation != initial.incarnation
    assert (await run(home, prompt))[1] == "" and stale.is_file()
    _ = stage(replacement, "third")
    renamed(transcript)
    assert (await run(home, prompt))[1] == ""
    read = records(home)[-1]
    assert isinstance(read, Heard) and read.title == TitleRenamed(NAMED, 0, "third")


async def test_stop_records_its_transcript_boundary_and_ended_session_cannot_apply_a_staged_title(home: Home, tmp_path: Path) -> None:
    transcript = tmp_path / "local transcript.jsonl"
    _ = transcript.write_text("first record\n")
    start = {**START, "source": "startup", "transcript_path": str(transcript)}
    prompt = {**PROMPT, "transcript_path": str(transcript)}
    _ = await run(home, start)
    _ = await run(home, {**start, "hook_event_name": "Stop"})
    stop = records(home)[-1]
    assert isinstance(stop, Heard) and stop.at_stop is not None and stop.incarnation is not None
    info = transcript.stat()
    assert stop.at_stop.file_id == f"{info.st_dev}:{info.st_ino}" and stop.at_stop.size == info.st_size
    guarded = home.spool / f"{SID}.{stop.pid}.{stop.incarnation}.title"
    offer_title(home.spool, SessionId(SID), NAMED, None, info.st_size, guarded=guarded, decision="title",
                file_id=stop.at_stop.file_id)
    _ = await run(home, {**start, "hook_event_name": "SessionEnd"})
    assert (await run(home, prompt))[1] == ""


async def test_an_end_waiting_for_input_cannot_retire_a_newer_incarnation(home: Home, tmp_path: Path) -> None:
    transcript = tmp_path / "session.jsonl"
    _ = transcript.write_text("")
    start = {**START, "source": "startup", "transcript_path": str(transcript)}
    _ = await run(home, start)
    ready, go = tmp_path / "read-ready", tmp_path / "read-go"
    os.mkfifo(ready)
    os.mkfifo(go)
    cat = tmp_path / "cat"
    _ = cat.write_text('#!/bin/sh\nif [ "$#" -eq 0 ]; then echo ready > "$READY"; read -r answer < "$GO"; fi\nexec /bin/cat "$@"\n')
    cat.chmod(0o700)
    proc = await started(home, {**start, "hook_event_name": "SessionEnd"},
                         {"PATH": f"{tmp_path}:{SYSTEM_PATH}", "READY": str(ready), "GO": str(go)})
    class Process(Protocol):
        def communicate(self) -> Awaitable[tuple[bytes, bytes]]: ...
        def wait(self) -> Awaitable[int]: ...

    pending: Process = proc
    try:
        assert await asyncio.to_thread(ready.read_text) == "ready\n"
        _ = await run(home, {**start, "source": "resume"})
        replacement = records(home)[-1]
        assert isinstance(replacement, Heard) and replacement.incarnation
        guarded = home.spool / f"{SID}.{replacement.pid}.{replacement.incarnation}.title"
        stat = transcript.stat()
        offer_title(home.spool, SessionId(SID), NAMED, None, 0, guarded=guarded, decision="new",
                    file_id=f"{stat.st_dev}:{stat.st_ino}")
        _ = await asyncio.to_thread(go.write_text, "go\n")
        _ = await pending.communicate()
        assert (await run(home, {**PROMPT, "transcript_path": str(transcript)}))[1] == json.dumps(NAMED)
    finally:
        if proc.returncode is None:
            proc.kill()
            _ = await pending.wait()


async def test_a_title_object_inside_another_record_is_no_rename(home: Home, tmp_path: Path) -> None:
    prompt = decided(home, tmp_path)
    # A tool's input that holds an object of the title record's type, nested in the record Claude Code wrote.
    written(Path(str(prompt["transcript_path"])), '{"type":"assistant","input":{"record":{"type":"custom-title"}}}')
    code, stdout, _ = await run(home, prompt)
    assert (code, json.loads(stdout)) == (0, NAMED)


async def test_a_name_left_for_the_session_is_held_back_over_a_rename_made_since(home: Home, tmp_path: Path) -> None:
    prompt = decided(home, tmp_path)
    renamed(Path(str(prompt["transcript_path"])))
    assert await run(home, prompt) == (0, "", "")
    assert not guarded_title(home).exists()
    assert [record.title for record in records(home) if isinstance(record, Heard)] == [TitleRenamed(NAMED, DECIDED, "decision")]


async def test_the_title_claude_code_writes_again_as_the_session_goes_on_is_no_rename(
    home: Home, tmp_path: Path
) -> None:
    prompt = decided(home, tmp_path)
    # Claude Code writes the session's title again at turn ends and as a queued prompt is taken, with no /rename.
    for _ in range(3):
        written(Path(str(prompt["transcript_path"])), TITLED)
    code, stdout, _ = await run(home, prompt)
    assert (code, json.loads(stdout)) == (0, NAMED)
    assert [record.title for record in records(home) if isinstance(record, Heard)] == [TitleGiven(NAMED, DECIDED, "decision")]


async def test_the_newest_title_decides_so_a_rename_claude_code_writes_again_holds_the_name_back(
    home: Home, tmp_path: Path
) -> None:
    prompt = decided(home, tmp_path)
    renamed(Path(str(prompt["transcript_path"])))
    renamed(Path(str(prompt["transcript_path"])))
    assert await run(home, prompt) == (0, "", "")
    assert [record.title for record in records(home) if isinstance(record, Heard)] == [TitleRenamed(NAMED, DECIDED, "decision")]


async def test_a_title_record_whose_title_cannot_be_read_holds_the_name_back_unread(home: Home, tmp_path: Path) -> None:
    prompt = decided(home, tmp_path)
    # Torn by a Claude Code killed as it wrote it.
    written(Path(str(prompt["transcript_path"])), '{"type":"custom-title","customTi')
    assert await run(home, prompt) == (0, "", "")
    assert [record.title for record in records(home) if isinstance(record, Heard)] == [TitleUnreadable(NAMED, DECIDED, "decision")]


async def test_a_title_set_where_the_session_held_none_is_a_rename(home: Home, tmp_path: Path) -> None:
    prompt = decided(home, tmp_path, against=None)
    written(Path(str(prompt["transcript_path"])), TITLED)
    assert await run(home, prompt) == (0, "", "")
    assert [record.title for record in records(home) if isinstance(record, Heard)] == [TitleRenamed(NAMED, DECIDED, "decision")]


async def test_a_title_holding_quotes_a_backslash_and_more_than_ascii_is_compared_as_claude_code_writes_it(
    home: Home, tmp_path: Path
) -> None:
    prompt = decided(home, tmp_path, against='pr "119" \\ ✓')
    # Written by hand as JSON.stringify writes it: the quotes and the backslash escaped, the check mark as it is.
    written(
        Path(str(prompt["transcript_path"])), r'{"type":"custom-title","customTitle":"pr \"119\" \\ ✓","sessionId":"s"}'
    )
    code, stdout, _ = await run(home, prompt)
    assert (code, json.loads(stdout)) == (0, NAMED)


async def test_a_name_left_for_the_session_is_held_back_where_its_transcript_cannot_be_read(home: Home) -> None:
    offer_for_hook(home, HELD, 0)
    assert await run(home, PROMPT) == (0, "", "")
    assert [record.title for record in records(home) if isinstance(record, Heard)] == [TitleUnreadable(NAMED, 0, "decision")]


async def test_a_name_left_for_the_session_is_held_back_where_its_transcript_is_shorter_than_was_read(
    home: Home, tmp_path: Path
) -> None:
    prompt = decided(home, tmp_path)
    offer_for_hook(home, HELD, DECIDED + 1, Path(str(prompt["transcript_path"])))
    assert await run(home, prompt) == (0, "", "")
    assert [record.title for record in records(home) if isinstance(record, Heard)] == [
        TitleUnreadable(NAMED, DECIDED + 1, "decision")
    ]


async def test_a_relative_home_spools_nothing_and_makes_nothing_where_the_session_works(tmp_path: Path) -> None:
    home = Home(tmp_path / ".hands")
    process = await asyncio.create_subprocess_exec(
        *[argument.replace("${CLAUDE_PLUGIN_ROOT}", str(PLUGIN)) for argument in hook_argv("UserPromptSubmit")],
        env=environment(home, {"HANDS_HOME": "relhome"}),
        cwd=tmp_path,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await process.communicate(json.dumps(PROMPT, separators=COMPACT).encode())
    assert (process.returncode, stdout, stderr) == (0, b"", b"")
    assert await asyncio.to_thread(os.listdir, tmp_path) == []


async def test_a_home_named_from_the_user_s_home_is_found_there(tmp_path: Path) -> None:
    home = Home(tmp_path / "hh")
    assert await run(home, PROMPT, {"HANDS_HOME": "~/hh"}) == (0, "", "")
    assert [path.name for path in home.spool.iterdir()] == [f"{SID}.jsonl"]


async def test_a_permission_request_with_no_hands_hearing_waits_on_nothing(home: Home) -> None:
    assert await run(home, ASK) == (0, "", "")
    [record] = records(home)
    assert isinstance(record, Heard)
    assert record.reply is None
    assert list(home.spool.glob("*.reply")) == []


async def test_a_permission_request_asking_as_another_hook_asks_takes_it_for_no_hands(home: Home) -> None:
    home.spool.mkdir(parents=True)
    # Another hook's moment of asking, as its script takes it: the asking lock, and under it the hearing lock.
    asking = os.open(home.spool / ASKING, os.O_RDWR | os.O_CREAT, 0o600)
    fcntl.flock(asking, fcntl.LOCK_EX)
    hearing = os.open(home.spool / HEARING, os.O_RDWR | os.O_CREAT, 0o600)
    fcntl.flock(hearing, fcntl.LOCK_EX)
    process = await started(home, ASK)
    # That hook is done asking.
    os.close(hearing)
    os.close(asking)
    stdout, stderr = await process.communicate()
    assert (process.returncode, stdout, stderr) == (0, b"", b"")
    [record] = records(home)
    assert isinstance(record, Heard)
    assert record.reply is None
    assert list(home.spool.glob("*.reply")) == []


async def test_a_permission_request_waits_for_hands_answer_and_prints_it(home: Home) -> None:
    with hands_hearing(home):
        process = await started(home, ASK)
        reply = await spooled_reply(home)
        assert answer(
            reply, {"hookSpecificOutput": {"hookEventName": "PermissionRequest", "decision": {"behavior": "allow"}}}
        )
        stdout, stderr = await process.communicate()
    assert (process.returncode, json.loads(stdout), stderr) == (
        0,
        {"hookSpecificOutput": {"hookEventName": "PermissionRequest", "decision": {"behavior": "allow"}}},
        b"",
    )
    assert not reply.exists()


async def test_a_permission_request_hands_lets_go_prints_nothing_and_the_dialog_stands(home: Home) -> None:
    with hands_hearing(home):
        process = await started(home, ASK)
        assert answer(await spooled_reply(home), None)
        assert await process.communicate() == (b"", b"")
    assert process.returncode == 0


async def test_a_permission_request_killed_while_it_waits_says_so_and_leaves_nothing_behind(home: Home) -> None:
    with hands_hearing(home):
        process = await started(home, ASK)
        reply = await spooled_reply(home)
        process.terminate()
        assert await process.communicate() == (b"", b"")
    assert records(home)[-1] == Unheard(reply)
    assert not reply.exists()
    assert not answer(reply, None)


async def spooled_reply(home: Home) -> Path:
    """The FIFO the PermissionRequest hook waits on, once its request is spooled."""
    await asyncio.to_thread(home.spool.mkdir, parents=True, exist_ok=True)
    changes = DirectoryChanges(home.spool)
    try:
        while not (home.spool / f"{SID}.jsonl").exists() or not records(home):
            await changes.changed()
    finally:
        changes.close()
    [record] = records(home)
    assert isinstance(record, Heard)
    assert record.reply is not None
    return record.reply


async def test_two_hooks_appending_at_once_never_interleave(home: Home) -> None:
    """The lock is the gate: this test holds it as a writer mid-append, with half its record written, and the script's
    big record waits at the lock until the other's is whole."""
    await asyncio.to_thread(home.spool.mkdir, parents=True)
    events = home.spool / f"{SID}.jsonl"
    mine = json.dumps(
        {"pid": 1, "fritter": None, "reply": None, "title": None, "hook": {**PROMPT, "prompt": "y" * 9000}}
    )
    held = os.open(events, os.O_WRONLY | os.O_CREAT | os.O_APPEND)
    changes = DirectoryChanges(home.spool)
    try:
        fcntl.flock(held, fcntl.LOCK_EX)
        _ = os.write(held, f"\n{mine[:5000]}".encode())
        process = await started(home, {**PROMPT, "prompt": "x" * 9000})
        # The script has staged its record and waits at the lock.
        while not list(home.spool.glob(".*.line")):
            await changes.changed()
        _ = os.write(held, f"{mine[5000:]}\n".encode())
        fcntl.flock(held, fcntl.LOCK_UN)
        assert await process.communicate() == (b"", b"")
    finally:
        changes.close()
        os.close(held)
    assert [str(record.hook.fields["prompt"])[:1] for record in records(home) if isinstance(record, Heard)] == [
        "y",
        "x",
    ]


async def test_a_line_a_killed_hook_left_torn_stays_one_bad_line_and_the_next_record_is_whole(home: Home) -> None:
    await asyncio.to_thread(home.spool.mkdir, parents=True)
    events = home.spool / f"{SID}.jsonl"
    await asyncio.to_thread(events.write_text, '\n{"pid": 1, "hook": {"session_id"')
    assert await run(home, PROMPT) == (0, "", "")
    torn, whole = lines(events)
    with pytest.raises(Rejected):
        _ = parse_record(home.spool, torn)
    assert isinstance(parse_record(home.spool, whole), Heard)


async def test_a_start_prunes_what_has_gone_a_week_unwritten(home: Home) -> None:
    await asyncio.to_thread(home.spool.mkdir, parents=True)
    old, recent = home.spool / "old.jsonl", home.spool / "recent.jsonl"
    locks = [home.spool / name for name in (HEARING, ASKING)]
    for path in (old, recent, *locks):
        await asyncio.to_thread(path.write_text, "")
    week = (KEPT_DAYS + 1) * 86400
    for path in (old, *locks):
        os.utime(path, (os.stat(path).st_mtime - week, os.stat(path).st_mtime - week))
    assert await run(home, START) == (0, told(("hookSpecificOutput", STARTED)), "")
    # The lock files, which a hands may hold for longer than a week, are kept however long unwritten.
    assert sorted(path.name for path in home.spool.iterdir()) == sorted(
        [ASKING, HEARING, "recent.jsonl", f"{SID}.jsonl", f".{SID}.{os.getpid()}.naming"]
    )


async def test_a_session_s_commands_are_given_nothing_by_its_start_hook(home: Home, tmp_path: Path) -> None:
    # The session's proxy is the user's own, and its commands keep it: nothing of hands' ever routes a session.
    commands = tmp_path / "sessionstart-hook-0.sh"
    given = {"HTTPS_PROXY": "http://corp:3128", "CLAUDE_ENV_FILE": str(commands)}
    assert await run(home, START, given) == (0, told(("hookSpecificOutput", STARTED)), "")
    assert not commands.exists()
