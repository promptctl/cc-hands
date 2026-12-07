"""The plugin's hook script at its edge: the OS's sh running plugin/hooks/spool.sh as Claude Code runs it, on a PATH of the
system's own directories alone, with nothing of hands' installed or running."""

import asyncio
import fcntl
import json
import os
import subprocess
from collections.abc import Mapping
from pathlib import Path

import pytest
from conftest import PLUGIN, SYSTEM_PATH, hook_argv

from hands.core.session import SessionId
from hands.sessions.home import Home
from hands.sessions.hookconfig import OVERVIEW
from hands.sessions.payload import Rejected
from hands.sessions.spool import (
    KEPT_DAYS,
    UNNAMED,
    Heard,
    TitleGiven,
    TitleWithheld,
    Unheard,
    answer,
    offer_title,
    parse_record,
    title,
    whole_lines,
)
from hands.sessions.spoolreader import DirectoryChanges

pytestmark = pytest.mark.outside

SID = "0f1e2d3c-aaaa-bbbb-cccc-000000000004"
COMMON = {"session_id": SID, "transcript_path": "/nowhere/t.jsonl", "cwd": "/code/a"}
START = {**COMMON, "hook_event_name": "SessionStart", "source": "startup"}
PROMPT = {**COMMON, "hook_event_name": "UserPromptSubmit", "prompt": "hi", "prompt_id": "p1"}
ASK = {**COMMON, "hook_event_name": "PermissionRequest", "tool_name": "Bash", "tool_input": {"command": "ls"}}
STARTED = json.dumps({"hookSpecificOutput": {"hookEventName": "SessionStart", "additionalContext": OVERVIEW}})


def environment(home: Home, given: Mapping[str, str] = {}) -> dict[str, str]:
    """What Claude Code hands a hook here: the system's PATH alone, so no hands and no Python of hands' is on it."""
    return {"PATH": SYSTEM_PATH, "HOME": str(home.root.parent), "HANDS_HOME": str(home.root), **given}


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
    process.stdin.write(json.dumps(payload, separators=(",", ":")).encode())
    process.stdin.close()
    return process


async def run(home: Home, payload: Mapping[str, object], given: Mapping[str, str] = {}) -> tuple[int | None, str, str]:
    process = await started(home, payload, given)
    stdout, stderr = await process.communicate()
    return process.returncode, stdout.decode(), stderr.decode()


def records(home: Home, session: str = SID) -> list[Heard | Unheard]:
    lines, _ = whole_lines((home.spool / f"{session}.jsonl").read_bytes())
    return [parse_record(home.spool, line) for line, _ in lines]


@pytest.fixture
def home(tmp_path: Path) -> Home:
    return Home(tmp_path / ".hands")


def test_the_plugin_runs_the_os_s_sh_on_its_own_script_for_every_hook() -> None:
    assert hook_argv("SessionStart") == ["/bin/sh", "${CLAUDE_PLUGIN_ROOT}/hooks/spool.sh"]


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
    assert await run(home, START) == (0, STARTED, "")


async def test_the_fritter_wrapping_the_session_is_recorded_whatever_its_path_holds(home: Home) -> None:
    for address in ("/tmp/fritter-abc/session.sock", '/tmp/a "quoted" \\ dir/session.sock'):
        assert await run(home, PROMPT, {"FRITTER_SOCKET": address}) == (0, "", "")
    assert [record.fritter for record in records(home) if isinstance(record, Heard)] == [
        Path("/tmp/fritter-abc/session.sock"),
        Path('/tmp/a "quoted" \\ dir/session.sock'),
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


def decided(home: Home, tmp_path: Path) -> dict[str, object]:
    """A prompt whose transcript is `tmp_path`/t.jsonl, a name hands decided against all of it waiting for it."""
    transcript = tmp_path / "t.jsonl"
    _ = transcript.write_text('{"type":"user","message":{"content":"hi"}}\n')
    offer_title(home.spool, SessionId(SID), NAMED, transcript.stat().st_size)
    return {**PROMPT, "transcript_path": str(transcript)}


async def test_a_name_left_for_the_session_is_given_at_its_next_prompt_once_and_said_in_its_record(
    home: Home, tmp_path: Path
) -> None:
    prompt = decided(home, tmp_path)
    code, stdout, stderr = await run(home, prompt)
    assert (code, json.loads(stdout), stderr) == (0, NAMED, "")
    assert not title(home.spool, SessionId(SID)).exists()
    assert await run(home, {**prompt, "prompt_id": "p2"}) == (0, "", "")
    assert [record.title for record in records(home) if isinstance(record, Heard)] == [TitleGiven(NAMED), None]


def renamed(transcript: Path) -> None:
    """The user's /rename, after hands decided its name against the transcript as it was."""
    with transcript.open("a") as appended:
        _ = appended.write('{"type":"custom-title","customTitle":"my thing","sessionId":"s"}\n')


async def test_a_name_left_for_the_session_is_held_back_over_a_rename_made_since(home: Home, tmp_path: Path) -> None:
    prompt = decided(home, tmp_path)
    renamed(Path(str(prompt["transcript_path"])))
    assert await run(home, prompt) == (0, "", "")
    assert not title(home.spool, SessionId(SID)).exists()
    assert [record.title for record in records(home) if isinstance(record, Heard)] == [TitleWithheld(NAMED)]


async def test_a_name_left_for_the_session_is_held_back_where_its_transcript_cannot_be_read(home: Home) -> None:
    offer_title(home.spool, SessionId(SID), NAMED, 0)
    assert await run(home, PROMPT) == (0, "", "")
    assert [record.title for record in records(home) if isinstance(record, Heard)] == [TitleWithheld(NAMED)]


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
    stdout, stderr = await process.communicate(json.dumps(PROMPT, separators=(",", ":")).encode())
    assert (process.returncode, stdout, stderr) == (0, b"", b"")
    assert await asyncio.to_thread(os.listdir, tmp_path) == []


async def test_a_home_named_from_the_user_s_home_is_found_there(tmp_path: Path) -> None:
    home = Home(tmp_path / "hh")
    assert await run(home, PROMPT, {"HANDS_HOME": "~/hh"}) == (0, "", "")
    assert [path.name for path in home.spool.iterdir()] == [f"{SID}.jsonl"]


async def test_a_permission_request_waits_for_hands_answer_and_prints_it(home: Home) -> None:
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
    process = await started(home, ASK)
    assert answer(await spooled_reply(home), None)
    assert await process.communicate() == (b"", b"")
    assert process.returncode == 0


async def test_a_permission_request_killed_while_it_waits_says_so_and_leaves_nothing_behind(home: Home) -> None:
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
        {"pid": 1, "fritter": None, "reply": None, "given": None, "hook": {**PROMPT, "prompt": "y" * 9000}}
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
    lines, _ = whole_lines(events.read_bytes())
    with pytest.raises(Rejected):
        _ = parse_record(home.spool, lines[0][0])
    assert isinstance(parse_record(home.spool, lines[1][0]), Heard)


async def test_a_start_prunes_what_has_gone_a_week_unwritten(home: Home) -> None:
    await asyncio.to_thread(home.spool.mkdir, parents=True)
    old, recent = home.spool / "old.jsonl", home.spool / "recent.jsonl"
    for path in (old, recent):
        await asyncio.to_thread(path.write_text, "")
    week = (KEPT_DAYS + 1) * 86400
    os.utime(old, (os.stat(old).st_mtime - week, os.stat(old).st_mtime - week))
    assert await run(home, START) == (0, STARTED, "")
    assert sorted(path.name for path in home.spool.iterdir()) == sorted(["recent.jsonl", f"{SID}.jsonl"])


TAP = "http://127.0.0.1:40000"
TAPPED = {
    "FRITTER_TAP": TAP,
    "HTTPS_PROXY": TAP,
    "https_proxy": TAP,
    "HTTP_PROXY": TAP,
    "http_proxy": TAP,
    "NODE_EXTRA_CA_CERTS": "/tmp/fritter-1/trusted.pem",
    "FRITTER_OUTER_HTTPS_PROXY": "http://corp:3128",
}


async def test_a_tapped_session_s_commands_run_with_what_its_tap_replaced_given_back(
    home: Home, tmp_path: Path
) -> None:
    # Claude Code sources this file before each of the session's commands, in the session's environment.
    commands = tmp_path / "sessionstart-hook-0.sh"
    assert await run(home, START, {**TAPPED, "CLAUDE_ENV_FILE": str(commands)}) == (0, STARTED, "")
    ran = await asyncio.to_thread(
        subprocess.run,
        [
            "/bin/sh",
            "-c",
            f'. {commands}; echo "$HTTPS_PROXY ${{http_proxy-unset}} ${{NODE_EXTRA_CA_CERTS-unset}} ${{FRITTER_TAP-unset}}"',
        ],
        env=TAPPED,
        capture_output=True,
        text=True,
        check=True,
    )
    assert ran.stdout == "http://corp:3128 unset unset unset\n"


async def test_an_untapped_session_s_commands_are_given_nothing(home: Home, tmp_path: Path) -> None:
    commands = tmp_path / "sessionstart-hook-0.sh"
    given = {"HTTPS_PROXY": "http://corp:3128", "CLAUDE_ENV_FILE": str(commands)}
    assert await run(home, START, given) == (0, STARTED, "")
    assert not commands.exists()
