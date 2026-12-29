"""A login's Claude sessions reach the same app registry and project list without changing the login."""

import json
from dataclasses import replace
from pathlib import Path

from conftest import executable
from fakechildren import NOT_THERE, FakeChildren, exited
from fakeprocesses import Running, processes
from faketerminals import FakeFritters
from fixtures.sessionregistry import new_sessions
from spooled import spool

from hands.core.events import Attached, Joined, MovedOn
from hands.core.session import Membership, Ordinary, SessionId
from hands.core.tmux import NotInTmux, Pane
from hands.daemon import diagnostics, readiness, terminal
from hands.sessions import liveness
from hands.sessions.home import Home
from hands.sessions.liveness import sweep
from hands.sessions.membership import Recorded, write_membership
from hands.sessions.processes import ControllingTerminal
from hands.virtualclock import VirtualClock


def started(account: Path, pid: int, name: str, **environment: str) -> Running:
    cwd = account / name
    process = Running(
        pid,
        path=account / "bin/claude",
        cwd=cwd,
        start=100,
        environment={"HOME": str(account), **environment},
        stdin=pid,
        stdout=pid,
        terminal=ControllingTerminal(pid, True),
    )
    status = account / ".claude/sessions" / f"{pid}.json"
    status.parent.mkdir(parents=True, exist_ok=True)
    _ = status.write_text(
        json.dumps(
            {
                "kind": "interactive",
                "entrypoint": "cli",
                "pid": pid,
                "sessionId": name,
                "cwd": str(cwd),
                "startedAt": 101000,
                "status": "idle",
                "statusUpdatedAt": 101001,
            }
        )
    )
    return process


def login(root: Path, app: Home) -> terminal.Resolution:
    path = root / "bin/claude"
    _ = executable(path, "\x7fELF")
    fields = ("command", str(path), str(path.parent), "", str(root), "none", "", "")
    return terminal.resolution(terminal.Login.of({"HOME": str(root)}, app), "\0".join(fields).encode())


async def test_refresh_and_voice_pick_up_a_running_plugin_fritter_and_tmux(tmp_path: Path) -> None:
    app = Home(tmp_path / "app", application=True)
    shell = login(tmp_path, app)
    ordinary = Home(tmp_path / "existing")
    socket = tmp_path / "wrapper"
    plugin = started(tmp_path, 301, "shop", HANDS_HOME=str(ordinary.root))
    wrapped = started(tmp_path, 302, "tools", FRITTER_SOCKET=str(socket))
    pane = started(tmp_path, 303, "desk", TMUX="/tmp/test,123,0")
    reused = replace(started(tmp_path, 304, "old", TMUX="/tmp/test,123,0"), start=500)
    print_only = replace(started(tmp_path, 305, "print", TMUX="/tmp/test,123,0"), arguments=("-p",))
    elsewhere = started(tmp_path, 306, "other", TMUX="/tmp/test,123,0", CLAUDE_CONFIG_DIR=str(app.brain))
    table = processes(plugin, wrapped, pane, reused, print_only, elsewhere)
    transcript = tmp_path / ".claude/projects/renamed/shop.jsonl"
    _ = spool(
        ordinary,
        {
            "session_id": "shop",
            "prompt": "x" * 70000,
            "cwd": str(plugin.cwd),
            "transcript_path": str(transcript),
            "hook_event_name": "SessionStart",
        },
        pid=plugin.pid,
    )
    before = {path: path.read_bytes() for path in ordinary.spool.iterdir()}
    fritters = FakeFritters({socket: wrapped.pid})
    fritters.prompts["tools"] = "ordinary"
    projects = diagnostics.project_list(
        app,
        table,
        fritters.inspect,
        shell=shell,
        keyboards=lambda pids: [
            Pane(tmp_path / "mux", "%4", "desk", 0) if pid == pane.pid else NotInTmux() for pid in pids
        ],
    )
    assert set(projects.names) == {"shop", "tools", "desk"}
    assert "shop · Visible · Activity only" in projects.detail
    assert "tools · Connected · Fritter" in projects.detail
    assert "desk · Connected · tmux pane %4" in projects.detail
    assert projects.example in ("tools", "desk")
    assert not fritters.read

    def discover() -> list[Recorded]:
        return readiness.ordinary_sessions(table, app, shell)[0]

    sessions = new_sessions(clock=VirtualClock())
    _ = await sweep(table, app, sessions, frozenset(), discover)
    members = {member.pid: member for member in sessions.live_members()}
    assert {member.id for member in members.values()} == set(projects.names)
    assert members[plugin.pid].transcript == transcript
    assert members[wrapped.pid].fritter == socket
    assert isinstance(liveness.observed(table, app, members[pane.pid]), Attached)
    assert not list(app.memberships.glob("*.json"))
    assert {path: path.read_bytes() for path in ordinary.spool.iterdir()} == before

    # A late app hook supersedes the read-only source, without a second project.
    own = replace(members[wrapped.pid], ordinary=None, fritter=tmp_path / "own")
    write_membership(app, own, 102)
    await sessions.apply(Joined(own, "startup"))
    _ = await sweep(table, app, sessions, frozenset(), discover)
    assert sessions.live_count() == 3
    assert sessions.membership(own.id) == own

    _ = started(tmp_path, pane.pid, "cleared", TMUX="/tmp/test,123,0")
    assert isinstance(liveness.observed(table, app, members[pane.pid]), MovedOn)
    missing = await sweep(table, app, sessions, frozenset(), discover)
    _ = await sweep(table, app, sessions, missing, discover)
    assert SessionId("desk") not in sessions.live_ids()
    table.end(pane.pid)
    table.add(started(tmp_path, 307, "desk", TMUX="/tmp/test,123,0"))
    _ = await sweep(table, app, sessions, frozenset(), discover)
    assert sessions.live_sessions()[SessionId("desk")].membership.pid == 307


def test_a_live_plugin_can_announce_a_session_before_a_status_file_exists(tmp_path: Path) -> None:
    app = Home(tmp_path / "app", application=True)
    shell = login(tmp_path, app)
    plugin = Home(tmp_path / ".hands")
    process = started(tmp_path, 401, "shop")
    (tmp_path / ".claude/sessions/401.json").unlink()
    transcript = tmp_path / "shop.jsonl"
    _ = spool(
        plugin,
        {
            "session_id": "shop",
            "prompt": "x" * 70000,
            "cwd": str(process.cwd),
            "transcript_path": str(transcript),
            "hook_event_name": "SessionStart",
        },
        pid=process.pid,
    )
    _ = (plugin.spool / ".shop.401.naming").write_text("incarnation")
    members, _, _ = readiness.projects(processes(process), app, shell)
    assert members == [
        Membership(
            SessionId("shop"),
            401,
            process.cwd,
            transcript,
            ordinary=Ordinary(tmp_path / ".claude/sessions/401.json", plugin.spool / "shop.jsonl"),
        )
    ]
    assert isinstance(liveness.observed(processes(process), app, members[0]), Attached)


def test_voice_recovers_after_a_failed_login_without_polling_the_shell_on_every_sweep(tmp_path: Path) -> None:
    app = Home(tmp_path / "app", application=True)
    shell = login(tmp_path, app)
    clock = VirtualClock()
    children = FakeChildren(clock, {"/usr/bin/script": NOT_THERE})
    table = processes(started(tmp_path, 402, "work", TMUX="/tmp/test,123,0"))
    read = readiness.discover(table, app, children, {"HOME": str(tmp_path)})
    assert not read()
    assert not read()
    assert len(children.asked) == 1
    fields = ("command", str(shell.real), shell.search, "", str(tmp_path), "none", "", "")
    children.programs["/usr/bin/script"] = exited(0, b"\0Hands\0" + "\0".join(fields).encode())
    clock.advance(30)
    assert [record.membership.id for record in read()] == ["work"]
    table.end(402)
    assert not read()
    assert len(children.asked) == 2
