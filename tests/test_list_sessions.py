"""list_sessions answers with live sessions, each by its project and its newest name, never Claude Code's ai-title."""

import asyncio
import json
import threading
import zlib
from dataclasses import replace
from collections.abc import Awaitable
from pathlib import Path
from typing import NoReturn, Protocol, override

import pytest
from conftest import taken
from fakeprocesses import USER, Running, processes
from faketerminals import FakePane, FakeServer, FakeTerminals
from fixtures.sessionregistry import new_sessions, reader_for

from hands.core.events import Ended, Joined, Launched, Located, PermissionRequested, Prompted, StatusReported, Stopped, Taken
from hands.core.session import Membership, Permission, PromptId, Question, RequestId, SessionId
from hands.core.status import Busy, Idle, Report, Shell, Stamp, Waiting
from hands.core.turn import AgentId
from hands.sessions import tail
from hands.sessions.appended import Appended, Position, appended
from hands.sessions.focus import set_focus
from hands.sessions.channel import HostEnd, InProcess
from hands.sessions.home import Home
from hands.sessions.hostreport import Closed, HostSnapshot, SessionUpdate, decoded
from hands.sessions.names import Names
from hands.sessions.overlays import Overlays
from hands.sessions.panes import socket_directory
from hands.sessions.payload import Rejected
from hands.sessions.processes import ControllingTerminal
from hands.sessions.registry import Sessions
from hands.sessions.reporter import Reporter, Reported
from hands.sessions.transcript import NameRead, Titles, held_name, session_name
from hands.virtualclock import VirtualClock
from hands.voice.tools import list_sessions_tool, read_screen_tool


def membership(tmp_path: Path, name: str) -> Membership:
    # A distinct pid per name: one process holds one session.
    return Membership(
        SessionId(name), pid=zlib.crc32(name.encode()), cwd=Path("/code") / name, transcript=tmp_path / f"{name}.jsonl"
    )


def named(path: Path, *names: str) -> None:
    records: list[dict[str, object]] = [
        {"type": "user", "message": {"content": 'grep "type":"custom-title" says hi'}},
        {
            "type": "assistant",
            "message": {"content": [{"type": "tool_use", "input": {"record": {"type": "custom-title"}}}]},
        },
        # Claude Code's own title, long and never seen, is not a name.
        {
            "type": "ai-title",
            "aiTitle": "Investigating why the pipeline drops frames under load",
            "sessionId": path.stem,
        },
    ]
    name_records: list[dict[str, object]] = [
        {"type": "custom-title", "customTitle": n, "sessionId": path.stem} for n in names
    ]
    records += name_records
    path.write_text("".join(json.dumps(record, separators=(",", ":")) + "\n" for record in records))


class Reports(Protocol):
    def report(self, channel: HostEnd) -> Awaitable[Reported]: ...


class Receives(Protocol):
    def receive(self) -> Awaitable[str | Closed]: ...


async def call(sessions: Sessions, tmp_path: Path, terminals: FakeTerminals | None = None) -> object:
    # No tmux server runs: every session is in none.
    return await list_sessions_tool(
        sessions,
        terminals or FakeTerminals(),
        processes(),
        Overlays(Home(tmp_path / "home")),
        Home(tmp_path / "home"),
        {"TMUX_TMPDIR": str(tmp_path)},
    ).body()


async def test_live_sessions_are_named_by_their_project_then_their_newest_name(tmp_path: Path) -> None:
    working, untitled, blocked, asking, ended = (
        membership(tmp_path, n) for n in ("working", "untitled", "blocked", "asking", "ended")
    )
    named(working.transcript, "first guess", "pipeline spike")
    named(blocked.transcript, "auth refactor")
    named(ended.transcript, "old work")
    sessions = new_sessions(clock=VirtualClock())
    for event in (
        Joined(working, "startup"),
        StatusReported(working.id, Report(Busy(), Stamp(1)), at=1.0),
        Prompted(working.id, at=1.0, mode="acceptEdits", prompt=PromptId("p1"), text=""),
        Taken(working.id, PromptId("p1"), None, 5.0),
        Joined(untitled, "startup"),
        StatusReported(untitled.id, Report(Idle(), Stamp(1)), at=1.0),
        Joined(blocked, "startup"),
        StatusReported(blocked.id, Report(Waiting("permission prompt"), Stamp(1)), at=2.0),
        PermissionRequested(blocked.id, at=2.0, request=RequestId("r"), on=Permission("Bash", {}), mode="default"),
        Joined(asking, "startup"),
        StatusReported(asking.id, Report(Waiting("input needed"), Stamp(1)), at=3.0),
        PermissionRequested(asking.id, at=3.0, request=RequestId("q"), on=Question((), {}), mode=None),
        Joined(ended, "startup"),
        Ended(ended.id, "prompt_input_exit"),
    ):
        await sessions.apply(event)
    await reader_for(sessions).read()
    Overlays(Home(tmp_path / "home")).set(working.id, "watched")
    set_focus(Home(tmp_path / "home"), working.id)

    assert await call(sessions, tmp_path) == {
        "sessions": [
            {
                "id": "working",
                "name": "working, pipeline spike",
                "state": "working",
                "mode": "accept edits mode",
                "overlay": "watched",
                "tmux": "not in tmux",
            },
            {
                "id": "untitled",
                "name": "untitled",
                "state": "idle",
                "mode": "not reported yet",
                "overlay": "normal",
                "tmux": "not in tmux",
            },
            {
                "id": "blocked",
                "name": "blocked, auth refactor",
                "state": "waiting for permission to use Bash",
                "mode": "manual mode",
                "overlay": "normal",
                "tmux": "not in tmux",
            },
            {
                "id": "asking",
                "name": "asking",
                "state": "waiting for the user to answer its question",
                "mode": "not reported yet",
                "overlay": "normal",
                "tmux": "not in tmux",
            },
        ],
        "focus": "working",
    }


async def test_a_session_that_joins_on_its_permission_request_is_listed_as_waiting_on_it(tmp_path: Path) -> None:
    """Its status is not read yet, and what it waits on is what its hook asked."""
    lagging = membership(tmp_path, "lagging")
    sessions = new_sessions(clock=VirtualClock())
    for event in (
        Joined(lagging, "startup"),
        PermissionRequested(lagging.id, at=1.0, request=RequestId("r"), on=Permission("Bash", {}), mode="default"),
    ):
        await sessions.apply(event)
    assert await call(sessions, tmp_path) == {
        "sessions": [
            {
                "id": "lagging",
                "name": "lagging",
                "state": "waiting for permission to use Bash",
                "mode": "manual mode",
                "overlay": "normal",
                "tmux": "not in tmux",
            }
        ],
        "focus": None,
    }


async def test_a_session_at_its_prompt_with_a_background_shell_running_is_listed_idle(tmp_path: Path) -> None:
    """As seen live: a session cleared while a background poll it started ran on reported shell, and sat at
    its prompt doing nothing."""
    cleared = membership(tmp_path, "cleared")
    sessions = new_sessions(clock=VirtualClock())
    for event in (Joined(cleared, "clear"), StatusReported(cleared.id, Report(Shell(), Stamp(1)), at=1.0)):
        await sessions.apply(event)
    listed = {
        "id": "cleared",
        "name": "cleared",
        "state": "idle, with a shell command it started in the background still running",
        "mode": "not reported yet",
        "overlay": "normal",
        "tmux": "not in tmux",
    }
    assert await call(sessions, tmp_path) == {"sessions": [listed], "focus": None}


async def test_a_session_at_its_prompt_with_a_subagent_working_in_the_background_is_listed_idle(tmp_path: Path) -> None:
    """Claude Code keeps busy from a background subagent's launch until the turn reporting it back ends; the turn that
    launched it has stopped, so the session sits at its prompt, and is said to."""
    waiting = membership(tmp_path, "waiting")
    sessions = new_sessions(clock=VirtualClock())
    turn = PromptId("p1")
    for event in (
        Joined(waiting, "startup"),
        StatusReported(waiting.id, Report(Idle(), Stamp(900)), at=1.0),
        Prompted(waiting.id, at=2.0, mode=None, prompt=turn, text=""),
        StatusReported(waiting.id, Report(Busy(), Stamp(1000)), at=2.1),
        Launched(waiting.id, AgentId("a1"), Stamp(1200)),
        Launched(waiting.id, AgentId("a2"), Stamp(1300)),
        Stopped(
            waiting.id,
            "Started them.",
            mode=None,
            prompt=turn,
            again=False,
            heard=Stamp(1500),
            request=RequestId("stop"),
        ),
    ):
        await sessions.apply(event)
    listed = {
        "id": "waiting",
        "name": "waiting",
        "state": "idle, with two subagents it started in the background still working",
        "mode": "not reported yet",
        "overlay": "normal",
        "tmux": "not in tmux",
    }
    assert await call(sessions, tmp_path) == {"sessions": [listed], "focus": None}


async def test_a_session_idle_since_the_turn_that_renamed_it_is_listed_by_its_new_name(tmp_path: Path) -> None:
    """As seen live: a session whose last turn moved its work on was named for it after its Stop, and had no prompt since
    to hand Claude Code the name, so it stayed listed by the name of the work before."""
    idle, renamed = membership(tmp_path, "idle"), membership(tmp_path, "renamed")
    named(idle.transcript, "pr 231 review")
    named(renamed.transcript, "auth refactor")
    names = Names(tmp_path / "spool")
    sessions = new_sessions(clock=VirtualClock(), names=names)
    for event in (Joined(idle, "startup"), Joined(renamed, "startup")):
        await sessions.apply(event)
    names.rename(idle.id, "monetization review", held_name(idle.transcript))
    names.rename(renamed.id, "naming fix", held_name(renamed.transcript))
    # The user's /rename since the decision outranks it.
    named(renamed.transcript, "auth refactor", "my own name")
    await reader_for(sessions).read()
    assert [listing.name for listing in sessions.live()] == ["monetization review", "my own name"]


def test_a_name_record_still_being_written_is_not_read(tmp_path: Path) -> None:
    transcript = tmp_path / "t.jsonl"
    named(transcript, "finished name")
    whole = transcript.read_bytes()
    for unfinished in (
        b'{"type":"custom-title","customTitle":"half',
        '{"type":"custom-title","customTitle":"caf\u00e9'.encode()[:-1],
    ):
        transcript.write_bytes(whole + unfinished)
        assert session_name(transcript) == "finished name"


def test_a_transcript_read_on_gives_each_name_appended_to_it_and_a_record_once_it_is_whole(tmp_path: Path) -> None:
    transcript = tmp_path / "t.jsonl"
    titles = Titles()
    assert titles.name(transcript) == NameRead(None)
    named(transcript, "first name")
    assert titles.name(transcript) == NameRead("first name")
    with transcript.open("ab") as appending:
        appending.write(b'{"type":"user","message":{"content":"hi"}}\n{"type":"custom-title","custom')
    assert titles.name(transcript) == NameRead("first name")
    with transcript.open("ab") as appending:
        appending.write(b'Title":"second name"}\n')
    assert (titles.name(transcript), session_name(transcript)) == (NameRead("second name"), "second name")
    assert titles.name(transcript) == NameRead("second name")


def test_a_name_record_that_cannot_be_read_is_said_once_and_read_past(tmp_path: Path) -> None:
    transcript = tmp_path / "t.jsonl"
    titles = Titles()
    named(transcript, "first name")
    with transcript.open("ab") as appending:
        _ = appending.write(b'{"type":"custom-title","sessionId":"t"}\n')
    read = titles.name(transcript)
    assert read.name == "first name"
    assert len(read.unread) == 1
    assert "customTitle" in read.unread[0]
    # Said once: the read after it is past it, and the name before it stands until one after it is read.
    assert titles.name(transcript) == NameRead("first name")
    with transcript.open("ab") as appending:
        _ = appending.write(b'{"type":"custom-title","customTitle":"second name"}\n')
    assert titles.name(transcript) == NameRead("second name")
    # A whole read of it refuses to name the session as though every record were read.
    with pytest.raises(Rejected, match="customTitle"):
        _ = session_name(transcript)


def test_a_transcript_that_cannot_be_read_keeps_the_name_read_before_and_says_why_at_each_read(tmp_path: Path) -> None:
    transcript = tmp_path / "t.jsonl"
    titles = Titles()
    named(transcript, "first name")
    assert titles.name(transcript) == NameRead("first name")
    # Moved, as Claude Code moves it into a worktree, before the session's record names where it is now.
    moved = transcript.rename(tmp_path / "moved.jsonl")
    assert titles.name(transcript) == NameRead("first name")
    _ = moved.rename(transcript)
    # What stands where the transcript was cannot be read as a file.
    transcript.unlink()
    transcript.mkdir()
    for _ in range(2):
        read = titles.name(transcript)
        assert read.name == "first name"
        assert len(read.unread) == 1
        assert "IsADirectoryError" in read.unread[0]
    with pytest.raises(Rejected, match="IsADirectoryError"):
        _ = session_name(transcript)


def test_a_transcript_written_anew_shorter_than_what_was_read_of_it_is_read_again_from_its_start(
    tmp_path: Path,
) -> None:
    transcript = tmp_path / "t.jsonl"
    titles = Titles()
    named(transcript, "a long first name that was read")
    assert titles.name(transcript) == NameRead("a long first name that was read")
    transcript.write_bytes(b'{"type":"custom-title","customTitle":"anew"}\n')
    assert titles.name(transcript) == NameRead("anew")


async def test_a_name_record_that_cannot_be_read_is_said_once_and_the_session_keeps_the_name_before_it(
    tmp_path: Path, errors: list[str]
) -> None:
    held = membership(tmp_path, "held")
    named(held.transcript, "first name")
    sessions = new_sessions(clock=VirtualClock())
    await sessions.apply(Joined(held, "startup"))
    reader = reader_for(sessions)
    await reader.read()
    assert [listing.name for listing in sessions.live()] == ["first name"]
    with held.transcript.open("ab") as appending:
        _ = appending.write(b'{"type":"custom-title","sessionId":"held"}\n')
    await reader.read()
    await reader.read()
    await sessions.apply(StatusReported(held.id, Report(Idle(), Stamp(1)), at=1.0))
    await reader.read()
    # [LAW:no-silent-failure] the read that goes past it says it, and names the session as it was named, as every read
    # after it does: what reads the live sessions never sees the name go and come back.
    assert [[listing.name for listing in sessions.live()] for _ in range(2)] == [["first name"], ["first name"]]
    said = taken(errors)
    assert len(said) == 1
    assert "customTitle" in said[0]


async def test_a_transcript_that_cannot_be_read_is_said_once_however_often_the_sessions_are_listed(
    tmp_path: Path, errors: list[str]
) -> None:
    held = membership(tmp_path, "held")
    named(held.transcript, "first name")
    sessions = new_sessions(clock=VirtualClock())
    await sessions.apply(Joined(held, "startup"))
    reader = reader_for(sessions)
    await reader.read()
    assert [listing.name for listing in sessions.live()] == ["first name"]
    held.transcript.unlink()
    held.transcript.mkdir()
    await reader.read()
    await reader.read()
    # Said as it begins, not at every listing: a host's agent lists its sessions every few seconds.
    assert [[listing.name for listing in sessions.live()] for _ in range(3)] == [["first name"]] * 3
    said = taken(errors)
    assert len(said) == 1
    assert "IsADirectoryError" in said[0]


async def test_a_transcript_whose_name_cannot_be_read_lists_the_session_by_its_project(tmp_path: Path) -> None:
    broken = membership(tmp_path, "broken")
    broken.transcript.write_text('{"type":"custom-title","sessionId":"broken"}\n')
    sessions = new_sessions(clock=VirtualClock())
    await sessions.apply(Joined(broken, "startup"))
    await reader_for(sessions).read()
    assert await call(sessions, tmp_path) == {
        "sessions": [
            {
                "id": "broken",
                "name": "broken",
                "state": "not reported yet",
                "mode": "not reported yet",
                "overlay": "normal",
                "tmux": "not in tmux",
            }
        ],
        "focus": None,
    }


async def test_inventory_and_reporting_progress_while_a_resumed_title_is_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = VirtualClock()
    changed = asyncio.Event()
    sessions = new_sessions(clock=clock, changed=changed.set)
    joined = membership(tmp_path, "resumed")
    named(joined.transcript, "first title")
    await sessions.apply(Joined(joined, "resume"))
    reader = reader_for(sessions)
    channel = InProcess()
    hub: Receives = channel.hub
    reporter: Reports = Reporter(sessions, changed, clock, 120)
    reported = asyncio.ensure_future(reporter.report(channel.host))
    reached: asyncio.Future[None] = asyncio.get_running_loop().create_future()
    release = threading.Event()
    loop = asyncio.get_running_loop()
    on_loop = threading.get_ident()
    def held(path: Path, cursor: Position) -> Appended:
        assert threading.get_ident() != on_loop
        if path == joined.transcript and not release.is_set():
            _ = loop.call_soon_threadsafe(reached.set_result, None)
            _ = release.wait()
        return appended(path, cursor)

    monkeypatch.setattr(tail, "appended", held)
    reading: asyncio.Future[None] | None = None
    try:
        frame = await hub.receive()
        assert isinstance(frame, str)
        first = decoded(frame)
        assert isinstance(first, HostSnapshot) and first.sessions[0].name is None
        reading = asyncio.ensure_future(reader.read())
        await reached
        listing = sessions.listing(joined.id)
        assert listing is not None and listing.name is None
        assert [(each.session.membership.id, each.name) for each in sessions.live()] == [(joined.id, None)]
        independent: asyncio.Future[None] = loop.create_future()
        _ = loop.call_soon(independent.set_result, None)
        await independent
        release.set()
        await reading
        frame = await hub.receive()
        assert isinstance(frame, str)
        first_title = decoded(frame)
        assert isinstance(first_title, SessionUpdate) and first_title.session.name == "first title"
        with joined.transcript.open("ab") as append:
            _ = append.write(b'{"type":"custom-title","customTitle":"renamed"}\n')
        await reader.read()
        frame = await hub.receive()
        assert isinstance(frame, str)
        rename = decoded(frame)
        assert isinstance(rename, SessionUpdate) and rename.session.name == "renamed"
    finally:
        release.set()
        if reading is not None:
            await reading
        channel.drop("test finished")
        _ = await reported


async def test_a_title_observed_for_an_old_generation_cannot_name_its_replacement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    sessions = new_sessions(clock=VirtualClock())
    joined = membership(tmp_path, "same")
    named(joined.transcript, "previous name")
    await sessions.apply(Joined(joined, "startup"))
    reader = reader_for(sessions)
    swap = threading.Event()
    loop = asyncio.get_running_loop()
    read_old: asyncio.Future[Appended] = loop.create_future()

    def held(path: Path, cursor: Position) -> Appended:
        observed = appended(path, cursor)
        if not swap.is_set():
            _ = loop.call_soon_threadsafe(read_old.set_result, observed)
            _ = swap.wait()
        return observed

    monkeypatch.setattr(tail, "appended", held)
    reading = asyncio.ensure_future(reader.read())
    try:
        old = await read_old
        assert any(b"previous name" in line for line in old.lines) and old.at.file is not None
        replacement = tmp_path / "replacement.jsonl"
        named(replacement, "new name")
        joined.transcript.unlink()
        await sessions.apply(Joined(joined, "resume"))
        swap.set()
        await reading
        assert [listing.name for listing in sessions.live()] == [None]
        await reader.read()
        assert [listing.name for listing in sessions.live()] == [None]
        _ = replacement.replace(joined.transcript)
        await reader.read()
        assert [listing.name for listing in sessions.live()] == ["new name"]
    finally:
        swap.set()
        await reading


async def test_truncation_after_a_selected_title_read_refreshes_the_titles_before_the_turn_cursor(
    tmp_path: Path,
) -> None:
    sessions = new_sessions(clock=VirtualClock())
    member = membership(tmp_path, "shortened")
    first = b'{"type":"custom-title","customTitle":"first title"}\n'
    _ = member.transcript.write_bytes(first + b'{}\n')
    await sessions.apply(Joined(member, "startup"))
    await sessions.apply(StatusReported(member.id, Report(Idle(), Stamp(1)), at=1.0))
    reader = reader_for(sessions)
    await reader.read()

    with member.transcript.open("ab") as writing:
        _ = writing.write(b'{"type":"custom-title","customTitle":"title beyond the cursor"}\n')
    await sessions.refresh_title(member.id)
    assert [listing.name for listing in sessions.live()] == ["title beyond the cursor"]

    # This is shorter than the title cursor and still longer than the last read of the turn.
    _ = member.transcript.write_bytes(b'{"type":"custom-title","customTitle":"new title"}\n' + b'{}\n' * 3)
    await reader.read()
    assert [listing.name for listing in sessions.live()] == ["new title"]


async def test_turn_read_resets_after_an_observed_truncation_even_if_the_file_has_regrown(tmp_path: Path) -> None:
    sessions = new_sessions(clock=VirtualClock())
    member = membership(tmp_path, "regrown")
    _ = member.transcript.write_bytes(b'{}\n' * 64)
    await sessions.apply(Joined(member, "startup"))
    await sessions.apply(StatusReported(member.id, Report(Idle(), Stamp(1)), at=1.0))
    reader = reader_for(sessions)
    await reader.read()

    _ = member.transcript.write_bytes(b'{"type":"custom-title","customTitle":"after truncation"}\n')
    await sessions.refresh_title(member.id)
    assert [listing.name for listing in sessions.live()] == ["after truncation"]

    with member.transcript.open("ab") as writing:
        _ = writing.write(b'{"type":"custom-title","customTitle":"after regrowth"}\n' + b'{}\n' * 64)
    await reader.read()
    assert [listing.name for listing in sessions.live()] == ["after regrowth"]


async def test_a_transcript_move_keeps_its_title_through_the_next_report(tmp_path: Path) -> None:
    clock = VirtualClock()
    sessions = new_sessions(clock=clock)
    member = membership(tmp_path, "moving")
    named(member.transcript, "project title")
    await sessions.apply(Joined(member, "startup"))
    reader = reader_for(sessions)
    await reader.read()
    reporter = Reporter(sessions, asyncio.Event(), clock, 120)
    before = reporter.standing()[member.id]
    assert before.name == "project title"

    moved = member.transcript.rename(tmp_path / "moved.jsonl")
    await sessions.apply(Located(replace(member, transcript=moved)))
    assert reporter.standing()[member.id] == before
    await reader.read()
    assert reporter.standing()[member.id] == before


class Broken(FakeTerminals):
    """Terminals whose read of a server's panes breaks on a fault of hands' own."""

    @override
    def sockets(self, directory: Path) -> NoReturn:
        raise ValueError("not enough values to unpack")


async def test_a_pane_read_that_breaks_leaves_each_session_listed_and_saying_why_its_pane_is_missing(
    tmp_path: Path,
) -> None:
    sessions = new_sessions(clock=VirtualClock())
    await sessions.apply(Joined(membership(tmp_path, "plain"), "startup"))
    listed = {
        "id": "plain",
        "name": "plain",
        "state": "not reported yet",
        "mode": "not reported yet",
        "overlay": "normal",
        "tmux": {"cannot_read": "ValueError: not enough values to unpack"},
    }
    assert await call(sessions, tmp_path, Broken()) == {"sessions": [listed], "focus": None}


def test_the_tool_is_named_and_described_from_its_body() -> None:
    tool = list_sessions_tool(
        new_sessions(clock=VirtualClock()),
        FakeTerminals(),
        processes(),
        Overlays(Home(Path("/nonexistent"))),
        Home(Path("/nonexistent")),
        {},
    )
    assert (tool.name, tool.required) == ("list_sessions", ())
    assert "running Claude Code sessions" in tool.description


async def test_a_session_in_a_tmux_pane_is_listed_with_its_pane_and_its_screen_is_read_off_that_pane(
    tmp_path: Path,
) -> None:
    paned, plain = membership(tmp_path, "paned"), membership(tmp_path, "plain")
    table = processes(
        Running(paned.pid, terminal=ControllingTerminal(10, foreground=True)),
        Running(plain.pid, terminal=ControllingTerminal(1, foreground=True)),
    )
    environment = {"TMUX_TMPDIR": str(tmp_path)}
    socket = socket_directory(environment, USER) / "default"
    terminals = FakeTerminals(
        {socket: FakeServer([FakePane("%3", 10, "cc-hands", 2, screen="Do you want to proceed?")])}
    )
    sessions = new_sessions(clock=VirtualClock())
    for member in (paned, plain):
        await sessions.apply(Joined(member, "startup"))
    pane = {"socket": str(socket), "pane": "%3", "session": "cc-hands", "window": 2}
    unreported = {"state": "not reported yet", "mode": "not reported yet", "overlay": "normal"}
    assert await list_sessions_tool(
        sessions, terminals, table, Overlays(Home(tmp_path / "home")), Home(tmp_path / "home"), environment
    ).body() == {
        "sessions": [
            {"id": "paned", "name": "paned", **unreported, "tmux": pane},
            {"id": "plain", "name": "plain", **unreported, "tmux": "not in tmux"},
        ],
        "focus": None,
    }
    read_screen = read_screen_tool(sessions, terminals, table, environment)
    assert await read_screen.body(session="paned") == {"screen": "Do you want to proceed?", "tmux": pane}
    assert await read_screen.body(session="plain") == {
        "error": "plain runs in no tmux pane, and hands reads a screen only off one"
    }
