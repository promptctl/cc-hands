"""Hook generation, permission timeouts and delivery to the listener."""

import http.server
import importlib.util
import json
import socket
import subprocess
import sys
import threading
from pathlib import Path
from typing import cast, override

import pytest

from hands.core.effects import Allow, AllowWith, Deny, DenyAndInterrupt, Withdraw
from hands.core.reducer import UNTOLD
from hands.sessions.hookconfig import (
    BRAIN_HOOKS,
    BRAIN_REPLY_BY_SECONDS,
    HOOK_SCRIPT,
    HOOKS_FILE,
    PERMISSION_HOOK_TIMEOUT_SECONDS,
    REPLY_MARGIN_SECONDS,
    SUBSCRIBED,
    plugin_hooks,
    relayed,
    rendered,
    script,
)
from hands.sessions.hooks import hook_output
from hands.sessions.registry import STOP_HOLD_SECONDS

REPOSITORY = Path(__file__).resolve().parent.parent


def test_every_subscribed_hook_runs_the_script_the_permission_hook_waits_and_tool_hooks_run_in_the_background() -> None:
    hooks = cast(dict[str, object], plugin_hooks()["hooks"])
    assert list(hooks) == list(SUBSCRIBED)
    assert "MessageDisplay" in SUBSCRIBED
    command: dict[str, object] = {
        "type": "command",
        "command": "/bin/sh",
        "args": [f"${{CLAUDE_PLUGIN_ROOT}}/{HOOK_SCRIPT}"],
    }
    background = {"async": True}
    for event in SUBSCRIBED:
        entries = hooks[event]
        declared = {
            "PermissionRequest": {"timeout": PERMISSION_HOOK_TIMEOUT_SECONDS},
            "PostToolUse": background,
            "PostToolUseFailure": background,
            # Only passed on, so nothing in the session waits on what hands makes of them.
            **dict.fromkeys(
                ("PermissionDenied", "SubagentStart", "SubagentStop", "TaskCompleted", "ConfigChange", "PreCompact"),
                background,
            ),
        }.get(event, {})
        # Claude Code's internal agents fire the subagent hooks under the empty name, which ".+" never matches.
        matched = {"matcher": ".+"} if event in ("SubagentStart", "SubagentStop") else {}
        assert entries == [{**matched, "hooks": [{**command, **declared}]}]


@pytest.mark.outside
def test_the_module_writes_the_hooks_json_and_the_script(tmp_path: Path) -> None:
    (tmp_path / "hooks").mkdir()
    _ = subprocess.run([sys.executable, "-m", "hands.sessions.hookconfig", str(tmp_path)], check=True)
    assert (tmp_path / HOOKS_FILE).read_text() == rendered()
    assert (tmp_path / HOOK_SCRIPT).read_text() == script()


def test_a_permission_hook_waits_a_whole_day_and_only_the_brain_replies_before_it_ends() -> None:
    assert PERMISSION_HOOK_TIMEOUT_SECONDS == 86400
    assert BRAIN_REPLY_BY_SECONDS == PERMISSION_HOOK_TIMEOUT_SECONDS - REPLY_MARGIN_SECONDS
    # A Stop is held past the window the reducer waits for the record that names it.
    assert STOP_HOLD_SECONDS > UNTOLD / 1000


def test_a_reply_is_printed_in_the_shape_claude_code_reads() -> None:
    decided = {"hookEventName": "PermissionRequest"}
    assert hook_output(Allow()) == {"hookSpecificOutput": {**decided, "decision": {"behavior": "allow"}}}
    assert hook_output(Deny("not on main")) == {
        "hookSpecificOutput": {**decided, "decision": {"behavior": "deny", "message": "not on main"}}
    }
    assert hook_output(DenyAndInterrupt("hands stopped this turn")) == {
        "hookSpecificOutput": {
            **decided,
            "decision": {"behavior": "deny", "message": "hands stopped this turn", "interrupt": True},
        }
    }
    assert hook_output(Withdraw()) is None
    answered: dict[str, object] = {"questions": [{"question": "Which?", "options": []}], "answers": {"Which?": "this"}}
    assert hook_output(AllowWith(answered)) == {
        "hookSpecificOutput": {**decided, "decision": {"behavior": "allow", "updatedInput": answered}}
    }


def test_the_recording_rig_takes_every_hook_the_brain_posts() -> None:
    # Imported, as nothing else in the suite does: the rig is run by hand, so a name it lost would wait for that run.
    spec = importlib.util.spec_from_file_location("record_turns", REPOSITORY / "scripts" / "record_turns.py")
    assert spec is not None
    assert spec.loader is not None
    rig = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rig)
    assert set(BRAIN_HOOKS) <= set(rig.HOOKS)


class _Answering(http.server.BaseHTTPRequestHandler):
    """hands' listener as a relayed hook meets it: /ok echoes what it was posted, wrapped; /broken fails, saying why."""

    def do_POST(self) -> None:
        posted = self.rfile.read(int(self.headers["Content-Length"]))
        status, body = (200, b'{"posted": ' + posted + b"}") if self.path == "/ok" else (500, b"hands broke")
        # Without a Date header, which would read the machine's clock.
        self.send_response_only(status)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    @override
    def log_message(self, format: str, *args: object) -> None:
        pass


def _run(hook: dict[str, object], payload: bytes) -> subprocess.CompletedProcess[bytes]:
    # As Claude Code runs a command hook in exec form: the payload on its stdin, its stdout the hook's output.
    return subprocess.run(
        [cast(str, hook["command"]), *cast(list[str], hook["args"])], input=payload, capture_output=True
    )


@pytest.mark.outside
def test_a_relayed_hook_prints_hands_answer_and_fails_showing_any_other_or_none() -> None:
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Answering)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    # A listener that takes the connection and never answers.
    silent = socket.socket()
    silent.bind(("127.0.0.1", 0))
    silent.listen()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}"
        answered = _run(relayed(f"{url}/ok", 5), b'{"hook_event_name": "SessionStart"}')
        assert (answered.returncode, json.loads(answered.stdout)) == (
            0,
            {"posted": {"hook_event_name": "SessionStart"}},
        )
        broken = _run(relayed(f"{url}/broken", 5), b"{}")
        assert broken.returncode != 0
        assert broken.stdout == b"hands broke"
        unanswered = _run(relayed(f"http://127.0.0.1:{silent.getsockname()[1]}/SessionStart", 1), b"{}")
        assert unanswered.returncode != 0
        assert unanswered.stderr
    finally:
        server.shutdown()
        silent.close()
