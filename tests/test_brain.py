"""The brain: hands' tools over MCP as a Claude Code client reaches them, the brain's process as hands drives it, and the
side questions hands asks of a Claude Code of their own."""

import asyncio
import fcntl
import json
import os
import pickle
import plistlib
import re
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import termios
import threading
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, replace
from pathlib import Path
from typing import cast

import aiohttp
import pytest
from fakeparties import main_on_fakes
from hands.clock import SYSTEM, Clock, SystemClock
from hands.sessions.child import Children, SpawnedChildren
from hands.sessions.startsession import SESSION_GIVEN
from hands.sessions.pseudoterminal import COLS, ROWS, STOP_SECONDS, Pseudoterminals

from hands.core.playback import Bookmark
from hands.brain import configdir, mcp, pinned, process
from hands.brain.mcp import TOOL_USE_ID, CallSpans, McpServer, Request, Unanswerable, parse, serve_mcp
from hands.sessions.files import Unread
from hands.sessions.payload import Payload
from hands.brain.asides import AsideFailed, Deadline, Unanswered, Within
from hands.brain.session import BrainSession
from hands.brain.process import BROKEN, KEYBINDINGS, NOBODY, PANE_ENDED, STOPPED, SLIM, SUBMIT, INTERRUPT_SECONDS, TAKE_SECONDS, UNANSWERED, Asked, Brain, BrainAnswered, BrainUp, BrainEnded, BrainGone, BrainStopped, Fresh, InTmux, Launch, NotLoggedIn, Resumed, Station, StopUnrecorded, Untaken, _child_of, brain_session, command, in_tmux, conversation, entrypoint, environment, logged_in, start, workdir  # pyright: ignore[reportPrivateUsage]
from hands.brain.configdir import Unstartable
from hands.core.effects import Allow, Deny, Effect, Summarise
from hands.core.permissions import heard
from hands.core.session import DenyAndInterrupt, Permission, PinnedClaude, Runnable
from hands.core.stopfailure import StopFailed
from hands.core.attention import Attention
from hands.sessions.hookconfig import BRAIN_HOOKS, PERMISSION_HOOK_TIMEOUT_SECONDS, POST_TIMEOUT_SECONDS, relayed
from hands.sessions.audit import Entry, Record, segment
from conftest import spawned_on, spawned_terminals, events, faked, new_sessions, onboard, PATIENCE_SECS, patiently, pin, taken, unread
import turns
from turns import RECORDINGS, prompts, stops
from brains import dialogs, permissions, unasked

from hands.brain.fork import Turn, fork
from hands.brain.stage import BrainStage
from hands.core.session import SessionId, pasted
from hands.core.wire import Exchanged, Fork, Heard, Kind, MainTurn, Message, MessageStarted, Reached, Sent, Written
from hands.core.wire import Text as Said
from hands.core import loopback
from hands.core.wire import Direct, ThroughProxy
from hands.daemon import run
from hands.daemon.run import mind
from hands.daemon.starting import CannotStart
from hands.sessions.proxy import Wire
from hands.sessions.untap import ROUTING, untapped
from hands.sessions.summaries import Summaries
from hands.sessions import wrapper
from hands.sessions.wrapper import MARK
from hands.sessions.home import Home
from hands.voice.modelswitch import Switches
from hands.voice.refocus import Refocus
from hands.voice.summaries import SummaryStore
from hands.voice.backends import Account, ClaudeCodeBackend
from hands.voice.pipeline import VoiceConfig
from hands.voice.summary import SummaryFailed, aside
from hands.sessions.payload import Rejected
from hands.sessions.wide import Fact, WideEvent, begun, here, root, unit, within
from hands.voice.tool import After, Answer, Called, Result, Tool, result_of, tool
from hands.voice.player import Player
from hands.voice.braindoor import BrainDoor
from hands.voice import voicechoice
from fixtures.fakemachine import UNMANAGED, managed

# [LAW:no-silent-failure] an error hands logs that a test does not take fails it (`errors`).
pytestmark = pytest.mark.usefixtures("errors")


def never_barged_in() -> asyncio.Future[Bookmark]:
    """The speaker's reading at a barge-in, which a test with no speaker never has."""
    return asyncio.get_running_loop().create_future()


async def echo(text: str, times: int = 1) -> Result:
    """Say it back.

    Args:
        text: What to say.
        times: How many times.
    """
    return {"said": " ".join([text] * times)}


async def broken() -> Result:
    """Fail."""
    raise RuntimeError("the transcript went away")


async def rpc(server: McpServer, message: dict[str, object]) -> tuple[int, object]:
    async with aiohttp.ClientSession() as client, client.post(server.url, json=message, headers={"Authorization": f"Bearer {server.token}"}) as reply:
        return reply.status, (await reply.json() if reply.status == 200 else None)


def ran(recorded: Sequence[Entry]) -> list[tuple[str, str, Mapping[str, Fact]]]:
    return [(entry.event, entry.outcome, entry.facts) for entry in recorded if isinstance(entry, WideEvent)]


def test_a_posted_body_is_parsed_once_into_the_message_it_is() -> None:
    assert parse(b'{"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "echo", "_meta": {"k": 1}}}') == Request(
        3, "tools/call", Payload({"name": "echo", "_meta": {"k": 1}}), Payload({"k": 1})
    )
    assert parse(b'{"jsonrpc": "2.0", "id": "a", "method": "ping"}') == Request("a", "ping", Payload({}), Payload({}))
    assert parse(b'{"jsonrpc": "2.0", "method": "notifications/initialized"}') == mcp.Unanswered()
    assert parse(b'{"jsonrpc": "2.0", "id": 4, "result": {}}') == mcp.Unanswered()


def test_a_body_that_is_no_request_hands_can_answer_is_refused_with_the_id_it_could_read() -> None:
    def refused(body: bytes) -> tuple[int, object, str | None]:
        match parse(body):
            case Unanswerable(code, _, id, method):
                return code, id, method
            case other:
                raise AssertionError(other)

    assert refused(b"{not json") == (-32700, None, None)
    # An integer too long for Python to read and nesting too deep are not JSON either, never a 500.
    assert refused(b'{"jsonrpc": "2.0", "id": ' + b"9" * 5000 + b', "method": "ping"}') == (-32700, None, None)
    assert refused(b"[" * 1_000_000) == (-32700, None, None)
    assert refused(b'[{"jsonrpc": "2.0", "id": 1, "method": "ping"}]') == (-32600, None, None)
    assert refused(b'{"jsonrpc": "2.0", "id": true, "method": "ping"}') == (-32600, None, "ping")
    assert refused(b'{"jsonrpc": "2.0", "id": null, "method": "ping"}') == (-32600, None, "ping")
    assert refused(b'{"jsonrpc": "2.0", "id": 5, "method": 5}') == (-32600, 5, None)
    assert refused(b'{"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": "echo"}') == (-32602, 6, "tools/call")
    assert refused(b'{"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"_meta": "toolu_1"}}') == (-32602, 7, "tools/call")


@pytest.mark.outside
async def test_a_client_opens_lists_and_calls_the_tools_and_each_request_is_one_event() -> None:
    recorded: list[Entry] = []
    server = await serve_mcp(SYSTEM, [tool(echo)], recorded.append, CallSpans())
    try:
        status, opened = await rpc(server, {"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {"protocolVersion": "2025-06-18", "clientInfo": {"name": "claude-code"}}})
        assert status == 200 and opened == {
            "jsonrpc": "2.0", "id": 0,
            "result": {"protocolVersion": "2025-06-18", "capabilities": {"tools": {}}, "serverInfo": {"name": "hands", "version": "0"}},
        }
        assert (await rpc(server, {"jsonrpc": "2.0", "method": "notifications/initialized"}))[0] == 202
        _, listed = await rpc(server, {"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        assert listed == {"jsonrpc": "2.0", "id": 1, "result": {"tools": [{
            "name": "echo", "description": "Say it back.",
            "inputSchema": {"type": "object", "properties": {"text": {"type": "string", "description": "What to say."}, "times": {"type": "integer", "description": "How many times."}}, "required": ["text"]},
        }]}}
        _, called = await rpc(server, {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "echo", "arguments": {"text": "hi", "times": 2}}})
        assert called == {"jsonrpc": "2.0", "id": 2, "result": {"content": [{"type": "text", "text": '{"said": "hi hi"}'}], "isError": False}}
        assert ran(recorded) == [
            ("mcp.request", "ok", {"method": "initialize", "client": "claude-code", "client_version": None, "asked": "2025-06-18", "protocol": "2025-06-18"}),
            ("mcp.request", "ok", {"method": "tools/list"}),
            ("tool.run", "ok", {"tool": "echo", "called": Called({"text": "hi", "times": 2}, {"said": "hi hi"})}),
        ]
    finally:
        await server.close()


@pytest.mark.outside
async def test_a_client_is_agreed_its_protocol_version_only_where_the_server_speaks_it() -> None:
    recorded: list[Entry] = []
    server = await serve_mcp(SYSTEM, [], recorded.append, CallSpans())
    try:
        agreed: list[object] = []
        for asked in ("2025-06-18", "2025-03-26", None):
            _, opened = await rpc(server, {"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {"protocolVersion": asked}})
            agreed.append(cast(dict[str, dict[str, object]], opened)["result"]["protocolVersion"])
        # 2025-03-26 takes JSON-RPC batches, which this server refuses: it is answered with the newest the server speaks.
        assert agreed == ["2025-06-18", "2025-11-25", "2025-11-25"]
    finally:
        await server.close()


@dataclass
class Gated:
    """An effect that waits on `gate` to run, or fails with `refusal`: whether it ran."""

    gate: asyncio.Event
    refusal: str | None = None
    ran: bool = False

    async def __call__(self) -> None:
        await self.gate.wait()
        if self.refusal is not None:
            raise Rejected(self.refusal)
        self.ran = True


def switching(effect: Gated) -> Tool[Answer]:
    async def switch() -> Answer:
        """Switch hands' own model."""
        return After({"switching_to": "claude-opus-5-5"}, effect, "dropped")

    return tool(switch)


@pytest.mark.outside
async def test_a_call_answered_with_an_effect_after_is_answered_before_the_effect_runs_and_the_effect_is_its_own_event_in_the_calls_trace(errors: list[str]) -> None:
    """Keeping a model restarts hands, so the answer reaches the client first: the effect is held at a gate the test opens
    only once the client holds the answer."""
    recorded: list[Entry] = []
    ended = asyncio.Event()

    def record(entry: Entry) -> None:
        recorded.append(entry)
        if isinstance(entry, WideEvent) and entry.event == "tool.after":
            ended.set()

    for effect, outcome in ((Gated(asyncio.Event()), "ok"), (Gated(asyncio.Event(), "the file was saved by hand since"), "failed")):
        ended.clear()
        recorded.clear()
        spans = CallSpans()
        with unit("voice.turn", record, begun(SYSTEM)):
            call = within(SYSTEM, here())
        spans.opened("toolu_1", call)
        server = await serve_mcp(SYSTEM, [switching(effect)], record, spans)
        try:
            # An effect run before the answer is written would hold the answer at the gate, and this would never return.
            _, called = await rpc(server, {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "switch", "_meta": {TOOL_USE_ID: "toolu_1"}}})
            assert called == {"jsonrpc": "2.0", "id": 1, "result": {"content": [{"type": "text", "text": '{"switching_to": "claude-opus-5-5"}'}], "isError": False}}
            assert not effect.ran and not ended.is_set()
            effect.gate.set()
            await ended.wait()
        finally:
            await server.close()
        assert effect.ran is (effect.refusal is None)
        [event] = [entry for entry in recorded if isinstance(entry, WideEvent) and entry.event == "tool.after"]
        failed = None if effect.refusal is None else f"switch failed once answered: Rejected: {effect.refusal}"
        assert (event.outcome, event.facts, event.error) == (outcome, {"tool": "switch"}, failed)
        assert (event.trace_id, event.parent_id) == (call.trace_id, call.span_id)
    assert taken(errors) == ["switch failed once answered: Rejected: the file was saved by hand since"]


@pytest.mark.outside
async def test_a_call_the_tool_cannot_answer_is_told_to_the_model_and_one_the_server_cannot_is_an_error(errors: list[str]) -> None:
    recorded: list[Entry] = []
    server = await serve_mcp(SYSTEM, [tool(echo), tool(broken)], recorded.append, CallSpans())
    try:
        _, wrong = await rpc(server, {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "echo", "arguments": {"words": "hi"}}})
        refusal = "echo was called with the wrong arguments: missing a required argument: 'text'"
        # A refusal is a result, as Claude Code hands it to the model unwrapped; its event is what ends failed.
        assert wrong == {"jsonrpc": "2.0", "id": 1, "result": {"content": [{"type": "text", "text": json.dumps({"error": refusal})}], "isError": False}}
        _, failed = await rpc(server, {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "broken"}})
        assert failed == {"jsonrpc": "2.0", "id": 2, "result": {"content": [{"type": "text", "text": "broken failed: RuntimeError: the transcript went away"}], "isError": True}}
        # What the tool raised ends where the model is told, so it is said there, on the terminal, once.
        assert taken(errors) == ["broken failed: RuntimeError: the transcript went away"]
        _, unknown = await rpc(server, {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "resume"}})
        assert unknown == {"jsonrpc": "2.0", "id": 3, "error": {"code": -32602, "message": "no tool resume taking arguments None"}}
        _, unshaped = await rpc(server, {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "echo", "arguments": '{"text": "hi"}'}})
        assert unshaped == {"jsonrpc": "2.0", "id": 4, "error": {"code": -32602, "message": """no tool echo taking arguments '{"text": "hi"}'"""}}
        _, unasked = await rpc(server, {"jsonrpc": "2.0", "id": 5, "method": "resources/list"})
        assert unasked == {"jsonrpc": "2.0", "id": 5, "error": {"code": -32601, "message": "no method resources/list"}}
        # Claude Code asks it of every server it opens: the known no is no failure.
        _, discovered = await rpc(server, {"jsonrpc": "2.0", "id": 6, "method": "server/discover"})
        assert discovered == {"jsonrpc": "2.0", "id": 6, "error": {"code": -32601, "message": "no method server/discover"}}
        async with aiohttp.ClientSession() as client, client.post(server.url, data=b"{not json", headers={"Authorization": f"Bearer {server.token}"}) as garbled:
            assert (await garbled.json())["error"]["code"] == -32700
        # A request JSON-RPC takes no id of is answered refused, never left waiting on a 202, and so is what is no message.
        _, nameless = await rpc(server, {"jsonrpc": "2.0", "id": None, "method": "tools/list"})
        assert nameless == {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "a request's id is a string or an integer, never null"}}
        # JSON's true is no integer, though Python's int pattern would take it: the tool is never run.
        _, boolean = await rpc(server, {"jsonrpc": "2.0", "id": True, "method": "tools/call", "params": {"name": "echo", "arguments": {"text": "hi"}}})
        assert boolean == {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "a request's id is a string or an integer, never true"}}
        async with aiohttp.ClientSession() as client, client.post(server.url, json=[{"jsonrpc": "2.0", "id": 7, "method": "ping"}], headers={"Authorization": f"Bearer {server.token}"}) as batched:
            assert (await batched.json())["error"]["code"] == -32600
        async with aiohttp.ClientSession() as client, client.get(server.url, headers={"Authorization": f"Bearer {server.token}"}) as stream:
            assert stream.status == 405
        assert [(event, outcome, facts.get("tool", facts.get("method"))) for event, outcome, facts in ran(recorded)] == [
            ("tool.run", "failed", "echo"),
            ("tool.run", "failed", "broken"),
            ("mcp.request", "failed", "tools/call"),
            ("mcp.request", "failed", "tools/call"),
            ("mcp.request", "failed", "resources/list"),
            ("mcp.request", "ok", "server/discover"),
            ("mcp.request", "failed", None),
            ("mcp.request", "failed", "tools/list"),
            ("mcp.request", "failed", "tools/call"),
            ("mcp.request", "failed", None),
        ]
        [garbled_event] = [entry for entry in recorded if isinstance(entry, WideEvent) and entry.error is not None and entry.error.startswith("not JSON: ")]
        assert garbled_event.event == "mcp.request"
    finally:
        await server.close()


@pytest.mark.outside
async def test_a_call_a_turn_is_running_is_run_as_a_part_of_the_turns_call_and_one_no_turn_is_running_is_a_root() -> None:
    recorded: list[Entry] = []
    spans = CallSpans()
    server = await serve_mcp(SYSTEM, [tool(echo)], recorded.append, spans)
    with unit("voice.turn", recorded.append, begun(SYSTEM)):
        call = within(SYSTEM, here())
    spans.opened("toolu_1", call)
    try:
        for id, used in enumerate(("toolu_1", "toolu_2")):
            await rpc(server, {"jsonrpc": "2.0", "id": id, "method": "tools/call", "params": {"name": "echo", "arguments": {"text": "hi"}, "_meta": {TOOL_USE_ID: used}}})
        spans.ended(["toolu_1"])
        await rpc(server, {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "echo", "arguments": {"text": "hi"}, "_meta": {TOOL_USE_ID: "toolu_1"}}})
    finally:
        await server.close()
    _, in_turn, outside, after = recorded
    assert isinstance(in_turn, WideEvent) and (in_turn.trace_id, in_turn.parent_id) == (call.trace_id, call.span_id)
    assert all(isinstance(run, WideEvent) and run.parent_id is None and run.trace_id != call.trace_id for run in (outside, after))


@pytest.mark.outside
async def test_a_request_without_the_brains_token_reaches_no_tool() -> None:
    recorded: list[Entry] = []
    server = await serve_mcp(SYSTEM, [tool(echo)], recorded.append, CallSpans())
    call ={"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "echo", "arguments": {"text": "hi"}}}
    try:
        async with aiohttp.ClientSession() as client:
            # What a web page can send with no preflight: a text/plain POST, with no token or the wrong one.
            for headers in ({"Content-Type": "text/plain"}, {"Authorization": "Bearer guessed"}):
                async with client.post(server.url, data=json.dumps(call), headers=headers) as reply:
                    assert reply.status == 401
        assert recorded == []
    finally:
        await server.close()


# hands' proxy as the brain is given it: its url, and the file it trusts the proxy's authority by.
THROUGH = ThroughProxy("127.0.0.1:1", "the-runs-credential", Path("/tmp/hands-proxy/trusted.pem"))


def test_a_claude_code_reached_directly_reaches_the_api_as_hands_environment_does_with_no_base_url(tmp_path: Path) -> None:
    # `hands login` and the `claude auth status` the start asks run while no proxy of hands' may be running: behind a
    # corporate proxy, they reach the API through it, trusting what hands' environment trusts.
    corporate = {"HTTPS_PROXY": "http://corp:3128", "NODE_EXTRA_CA_CERTS": "/etc/corp.pem"}
    inherited = {"PATH": "/bin", **corporate, "ANTHROPIC_BASE_URL": "http://elsewhere"}
    assert environment(tmp_path / "brain", Direct(), inherited) == {"PATH": "/bin", **corporate, **SLIM, **wrapper.EVERY_RUN, "CLAUDE_CONFIG_DIR": str(tmp_path / "brain")}


def station(tmp: Path) -> Station:
    return Station(tmp / "brain", workdir(tmp / "brain"), "claude-sonnet-5-5", THROUGH, dict(os.environ))


# The login a pane's command runs on, where which one is no part of the test.
PLAN = Account("claude.ai", "brain@example.com")


def launch(tmp: Path) -> Launch:
    return Launch(station(tmp), PLAN, "You are hands.", '{"mcpServers": {}}', Fresh(SessionId("b1"), None), Runnable(PinnedClaude(faked(tmp), pinned.PIN.version), None))


async def launched_brain(clock: Clock, launch: Launch, record: Record) -> Brain:
    """The brain `start` launches, in the conversation it launches in, as `mind` hands it that conversation."""
    return (await start(clock, launch, BrainSession(launch.session), record)).brain


def untimed(facts: Mapping[str, Fact]) -> dict[str, Fact]:
    """A brain turn's facts but how long it waited for the prompt, which no test can name in advance."""
    return {name: fact for name, fact in facts.items() if name != "at_prompt_after"}


def typed(tmp: Path) -> list[list[str]]:
    """What the fake claude read from its terminal, in order."""
    path = tmp / "typed.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def typings_answered(tmp: Path) -> Callable[[float], Awaitable[None]]:
    """A take's time for a brain the stand-in is: the n-th is up once the stand-in is done with n typings, however long
    that takes and never on a clock, so a turn not taken is one it did not take. pytest's timeout keeps it from hanging."""
    begun = 0

    async def sleep(seconds: float) -> None:
        nonlocal begun
        if seconds != TAKE_SECONDS:
            # A stop's wait for Claude Code to hold nothing of what it stopped, on its own bound: no typing's.
            await asyncio.sleep(seconds)
            return
        begun += 1
        waited, path = begun, tmp / "answered"
        while (len(path.read_text()) if path.exists() else 0) < waited:
            await asyncio.sleep(0.01)

    return sleep


async def until(check: Callable[[], bool]) -> None:
    """Until `check` holds, however long a loaded machine takes to get there.

    [LAW:single-enforcer] a check that never holds is ended by the suite's timeout, never by a deadline of its own."""
    while not check():
        await asyncio.sleep(0.02)


def running(tmp: Path) -> list[str]:
    """The fake Claude Codes still running."""
    return subprocess.run(["pgrep", "-f", str(faked(tmp))], capture_output=True, text=True).stdout.split()


def answered(session: str, words: str, stop: str = "end_turn", exchange: str = "x1", kind: Kind = Fork()) -> Exchanged:
    message = Message("m1", "claude-sonnet-5", (Said(words),) if words else (), stop, {})
    return Exchanged(exchange, SessionId(session), kind, None, "POST", "/v1/messages", 10, (), 0.0, 0.0, Reached(200, 0.0, 0.0, 10, Written(message, True)), False, root(SYSTEM))


def test_a_side_questions_markers_take_the_ttl_the_brains_command_line_pins(tmp_path: Path) -> None:
    settings = json.loads((argv := command(launch(tmp_path), "http://127.0.0.1:7"))[argv.index("--settings") + 1])
    ttl = settings["env"]["CLAUDE_CODE_SUBAGENT_PROMPT_CACHE_TTL"]
    # As Claude Code writes a marker of that ttl: five minutes is the API's default and goes unnamed.
    expected = {"type": "ephemeral", **({} if ttl == "5m" else {"ttl": ttl})}
    marked = {"type": "text", "text": "hi", "cache_control": {"type": "ephemeral", "ttl": "1h"}}
    turn = {"model": "m", "system": [{**marked, "text": "You are hands."}], "messages": [{"role": "user", "content": [marked]}]}
    body = fork(Turn("x1", "/v1/messages", (), json.dumps(turn).encode(), Message("msg_1", "m", (Said("So."),), "end_turn", {})), "q", None).body
    [system] = cast(list[dict[str, object]], body["system"])
    replied = cast(list[dict[str, list[dict[str, object]]]], body["messages"])[1]
    assert system["cache_control"] == expected and replied["content"][-1]["cache_control"] == expected


def test_the_brain_is_interactive_on_its_own_setup_beside_hands_server_and_its_own_login_through_the_proxy(tmp_path: Path) -> None:
    argv = command(replace(launch(tmp_path), brain=Runnable(PinnedClaude(Path("/real/claude"), pinned.PIN.version), None)), "http://127.0.0.1:7")
    # The real claude, interactive: no -p, and no pipe to speak over.
    assert argv[0] == "/real/claude" and "-p" not in argv and "--print" not in argv
    # Its tools, what it may do without asking, and its MCP servers are its config directory's: nothing here narrows them.
    assert not {"--tools", "--disallowedTools", "--permission-mode", "--strict-mcp-config", "--system-prompt", "--bare"} & set(argv)
    assert argv[argv.index("--allowedTools") + 1 : argv.index("--plugin-dir")] == ["mcp__hands", "Skill(hands:chat)", "Skill(hands:close)", "Skill(hands:prompt)", "Skill(hands:recall)", "Skill(hands:restart)", "Skill(hands:start)", "Skill(hands:update)"]
    assert argv[argv.index("--mcp-config") + 1] == launch(tmp_path).mcp_config
    # Beside its setup's skills, hands gives it its own: how it talks with the user, and how it writes a session's prompt.
    plugin = Path(argv[argv.index("--plugin-dir") + 1])
    assert json.loads((plugin / ".claude-plugin" / "plugin.json").read_text())["name"] == "hands"
    for skill in ("chat", "prompt"):
        assert (plugin / "skills" / skill / "SKILL.md").read_text().startswith(f"---\nname: {skill}\n")
    assert [argv[argv.index(flag) + 1] for flag in ("--setting-sources", "--append-system-prompt", "--session-id")] == ["user", "You are hands.", "b1"]
    # The instruction this hands writes goes on every request, never the one its conversation first had.
    assert argv[argv.index("--system-prompt-snapshot") + 1] == "off"
    settings = json.loads(argv[argv.index("--settings") + 1])
    # hands' tools are offered to the model directly, never deferred behind ToolSearch: set where neither the brain's
    # settings.json env nor hands' environment outranks it. So are stellar drift, off, and a subagent's five-minute cache
    # ttl, which the side questions hands forks follow (above).
    # And hands' plugin is told where to post its report of the model and context used, beside the hooks' own posts.
    assert settings["env"] == {"ENABLE_TOOL_SEARCH": "false", "CLAUDE_CODE_PLUGIN_DIR_WATCH": "0", "CLAUDE_CODE_STELLAR_DRIFT": "0", "CLAUDE_CODE_SUBAGENT_PROMPT_CACHE_TTL": "5m", "HANDS_SESSION_START": "http://127.0.0.1:7/session.start"}
    assert "permissions" not in settings
    hooks = settings["hooks"]
    # The order of the brain's turns rests on its prompt hook and its Stop being waited on: a prompt's as long as a typed
    # turn has to be taken, and a Stop's past the hold the model puts on it, as the shim's outlives a working session's.
    # Its end too: Claude Code enters the session a /clear or a /resume moves it to only once the end is answered. A
    # dialog an MCP server opens is declined as it comes.
    waits = {event: TAKE_SECONDS + POST_TIMEOUT_SECONDS for event in ("UserPromptSubmit", "Stop", "StopFailure", "SessionEnd", "Elicitation")}
    assert {event: hooks.pop(event) for event in waits} == {event: [{"hooks": [{"type": "http", "url": f"http://127.0.0.1:7/{event}", "timeout": wait}]}] for event, wait in waits.items()}
    # Claude Code runs no HTTP hook for a start: curl posts it, and prints hands' answer as the hook's, failing on any other.
    wait = TAKE_SECONDS + POST_TIMEOUT_SECONDS
    assert hooks.pop("SessionStart") == [{"hooks": [relayed("http://127.0.0.1:7/SessionStart", wait)]}]
    # A permission is held while the user is asked, as long as a working session's is.
    assert hooks == {"PermissionRequest": [{"hooks": [{"type": "http", "url": "http://127.0.0.1:7/PermissionRequest", "timeout": PERMISSION_HOOK_TIMEOUT_SECONDS}]}]}
    env = environment(tmp_path / "brain", THROUGH, {
        "PATH": "/bin",
        # A command its setup's skill runs, firecrawl among them, is logged in by its own key or by what it stored under HOME.
        "HOME": "/home/u",
        "FIRECRAWL_API_KEY": "fc",
        "ANTHROPIC_API_KEY": "sk",
        "CLAUDE_CODE_OAUTH_TOKEN": "t",
        "ANTHROPIC_BASE_URL": "http://elsewhere",
        # A provider other than Anthropic's API is the brain's settings' to choose, never the shell hands was started in.
        "CLAUDE_CODE_USE_BEDROCK": "1",
        # A daemon started inside a tapped session inherits the session's tap; the brain is not that session.
        "FRITTER_TAP": "http://127.0.0.1:40000",
        "HTTPS_PROXY": "http://127.0.0.1:40000",
        "NODE_EXTRA_CA_CERTS": "/tmp/fritter-1/trusted.pem",
        "FRITTER_OUTER_HTTPS_PROXY": "http://corp:3128",
        # What started hands is never what starts the brain.
        "CLAUDE_CODE_ENTRYPOINT": "cli",
    })
    # It reaches the API as Claude Code reaches Anthropic's own, at no base URL: hands' proxy is its proxy for every host
    # but loopback's, where hands serves it, and the proxy's authority is among what it trusts. Set in the tap's mark, the
    # values hands' environment held before are kept beside them for what the brain runs.
    tapped = {name: THROUGH.url for name in ("FRITTER_TAP", "HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy")}
    exempt = {"NO_PROXY": loopback.HOST, "no_proxy": loopback.HOST, "NODE_EXTRA_CA_CERTS": str(THROUGH.trust), "FRITTER_OUTER_HTTPS_PROXY": "http://corp:3128"}
    assert env == {"PATH": "/bin", "HOME": "/home/u", "FIRECRAWL_API_KEY": "fc", **tapped, **exempt, **SLIM, **wrapper.EVERY_RUN, "CLAUDE_CONFIG_DIR": str(tmp_path / "brain")}
    # What the brain runs is given hands' own environment's way to the world back, as fritter's untap gives it.
    assert {name: value for name, value in untapped(env).items() if name in ROUTING} == {"HTTPS_PROXY": "http://corp:3128"}
    # The account's claude.ai connectors stay out of every request, whatever the brain's own setup names.
    assert env["ENABLE_CLAUDEAI_MCP_SERVERS"] == "false"
    # A background task's notification opens a turn of its own, which `ClaudeTurns` owns; no scheduled prompt opens one.
    assert "CLAUDE_CODE_DISABLE_BACKGROUND_TASKS" not in env and env["CLAUDE_CODE_DISABLE_CRON"] == "1"


def test_the_brain_is_not_given_hands_hugging_face_token(tmp_path: Path) -> None:
    # Set for the voice library's fetches, and inherited by whatever the brain runs: the brain has no use for it.
    inherited = {"PATH": "/usr/bin:/bin", "HF_TOKEN": "a-hub-token"}
    assert "HF_TOKEN" not in environment(tmp_path / "brain", THROUGH, inherited)


def test_a_brain_started_by_a_hands_inside_a_claude_code_session_is_no_child_of_that_session(tmp_path: Path) -> None:
    # Handed these, the brain's claude would write its turns into that session's transcript and never its own.
    env = environment(tmp_path / "brain", THROUGH, {"PATH": "/bin", **{name: "given" for name in SESSION_GIVEN}})
    assert env.keys() & set(SESSION_GIVEN) == set()


@pytest.mark.parametrize(("method", "told"), [("api_key", {"CLAUDE_CODE_ENTRYPOINT": "sdk-cli"}), ("claude.ai", {}), ("oauth_token", {})])
def test_a_brain_on_a_console_key_is_told_the_agent_sdks_cli_started_it_and_on_any_other_login_nothing(method: str, told: dict[str, str]) -> None:
    assert entrypoint(Account(method, None)) == told


@pytest.mark.outside
@pytest.mark.parametrize("given", [{}, {"DISABLE_AUTOUPDATER": "0"}], ids=["unset", "on"])
async def test_every_claude_code_of_hands_own_runs_with_its_auto_updater_off(tmp_path: Path, given: dict[str, str]) -> None:
    # The brain is run in its tmux session; `hands login` and the brain's
    # `claude auth status` run in the same environment.
    recorder = tmp_path / "claude"
    recorder.write_text(f'#!/bin/sh\nprintf "updater=%s" "${{DISABLE_AUTOUPDATER-unset}}" > {tmp_path / "seen"}\n')
    recorder.chmod(0o755)
    inherited = {name: value for name, value in os.environ.items() if name != "DISABLE_AUTOUPDATER"} | given
    assert environment(tmp_path / "brain", THROUGH, inherited)["DISABLE_AUTOUPDATER"] == "1"
    workspace = Path(tempfile.mkdtemp(dir="/tmp"))
    try:
        running = await in_tmux(spawned_on(SYSTEM), spawned_terminals(SYSTEM), Station(tmp_path / "brain", tmp_path, "claude-sonnet-5-5", THROUGH, inherited), PLAN, [str(recorder)], workspace)
        assert await running.exit == 0
    finally:
        shutil.rmtree(workspace)
    assert (tmp_path / "seen").read_text() == "updater=1"


@pytest.mark.outside
async def test_a_brain_started_on_a_console_key_runs_as_the_sdks_cli_whatever_started_hands(tmp_path: Path, fake_claude: Path) -> None:
    seen = tmp_path / "entrypoint"
    shebang, _, script = fake_claude.read_text().partition("\n")
    fake_claude.write_text(f"{shebang}\nimport os\nopen({str(seen)!r}, 'w').write(os.environ.get('CLAUDE_CODE_ENTRYPOINT', 'unset'))\n{script}")
    unkeyed = launch(tmp_path)
    keyed = replace(unkeyed, account=Account("api_key", None), station=replace(unkeyed.station, inherited={**unkeyed.station.inherited, "CLAUDE_CODE_ENTRYPOINT": "cli"}))
    recorded: list[Entry] = []
    brain = await launched_brain(SYSTEM, keyed, recorded.append)
    await brain.stop()
    assert seen.read_text() == "sdk-cli"
    [launched] = [entry for entry in recorded if isinstance(entry, WideEvent) and entry.event == "brain.launch"]
    assert launched.facts["entrypoint"] == "sdk-cli"


@pytest.mark.outside
async def test_a_turn_is_typed_behind_a_space_and_ends_at_its_stop_hook_and_the_brains_launch_turns_and_run_are_one_event_each(tmp_path: Path, fake_claude: Path, fritter: Path) -> None:
    recorded: list[Entry] = []
    brain = await launched_brain(SYSTEM, launch(tmp_path), recorded.append)
    try:
        assert await brain.ask("what is running?", unasked) == BrainAnswered("p1", None)
        assert await brain.ask("/and now?", unasked) == BrainAnswered("p2", None)
    finally:
        await brain.stop()
    assert (tmp_path / "brain" / "cwd").is_dir()
    # Behind a space, so a turn that opens with a slash is the words it is and not a command.
    assert typed(tmp_path) == [["prompt", " what is running?"], ["prompt", " /and now?"]]
    # Each event the model applies to the brain's session is one of its own (`applied`), as a working session's is, beside these.
    # Beside the event of each child the brain's start asked of tmux.
    entered, launched, first, second, ran, shutdown = [entry for entry in recorded if not (isinstance(entry, WideEvent) and entry.event in ("applied", "child.run"))]
    assert isinstance(entered, WideEvent) and isinstance(launched, WideEvent) and isinstance(first, WideEvent) and isinstance(second, WideEvent) and isinstance(ran, WideEvent) and isinstance(shutdown, WideEvent)
    # Its start, as Claude Code starts the conversation it launched in, is a part of its launch, applied before the launch is over.
    assert (entered.event, entered.outcome, entered.facts, entered.trace_id) == ("brain.session", "ok", {"left": "b1", "entered": "b1", "source": "startup"}, launched.trace_id)
    # Each turn is its own, with the prompt Claude Code took it as, typed at the first settled look at a screen showing
    # its prompt, however long that look took.
    assert all(isinstance(turn.facts["at_prompt_after"], float) for turn in (first, second))
    assert [(turn.event, turn.outcome, untimed(turn.facts)) for turn in (first, second)] == [
        ("brain.turn", "ok", {"looks": 1, "taken": "p1", "queued": False, "offered": (), "told": "p1", "order_lost": None, "ids": ("p1",), "matched": "id"}),
        ("brain.turn", "ok", {"looks": 1, "taken": "p2", "queued": False, "offered": (), "told": "p2", "order_lost": None, "ids": ("p2",), "matched": "id"}),
    ]
    assert (launched.event, launched.outcome, launched.parent_id) == ("brain.launch", "ok", None)
    assert launched.facts == {
        "session": "b1", "account": Account("claude.ai", "brain@example.com"), "model": "claude-sonnet-5-5", "config_dir": tmp_path / "brain", "cwd": tmp_path / "brain" / "cwd", "entrypoint": None,
        "conversation": "fresh", "untranscribed": None, "fritter": fritter, "claude": fake_claude, "mode": None, "keybindings": SUBMIT,
        "tmux_session": brain_session(tmp_path / "brain"), "pid": brain.pid, "running_on": "claude-sonnet-5-5", "context_used": None, "reported": "posted",
    }
    # Held once the brain is up, for the next start to resume, as Claude Code keeps the transcript of its turns.
    assert conversation(tmp_path / "brain", SessionId("b2")) == Resumed(SessionId("b1"))
    # Its run is a part of its launch, from its input coming up to its process's end.
    assert (ran.event, ran.outcome, ran.trace_id, ran.parent_id) == ("brain.run", "ok", launched.trace_id, launched.span_id)
    assert ran.facts["pid"] == brain.pid and isinstance(ran.facts["code"], int) and isinstance(ran.facts["shown"], str)
    # Its stop is a part of its launch too, and says how much of the brain's own work it waited on.
    assert (shutdown.event, shutdown.outcome, shutdown.parent_id) == ("brain.shutdown", "ok", launched.span_id)
    assert isinstance(shutdown.facts["waited_on"], int)


def transcript(config_dir: Path, session: str) -> None:
    """Claude Code's transcript of `session`, under the project directory it names the brain's cwd by."""
    project = config_dir / "projects" / "-brain-cwd"
    project.mkdir(parents=True, exist_ok=True)
    (project / f"{session}.jsonl").write_text("{}\n")


def test_a_brain_starts_new_until_one_has_held_a_conversation_and_resumes_it_while_claude_code_keeps_its_transcript(tmp_path: Path) -> None:
    brain = tmp_path / "brain"
    brain.mkdir()
    assert conversation(brain, SessionId("n1")) == Fresh(SessionId("n1"), None)
    (brain / "conversation").write_text("c1\n")
    # A conversation Claude Code has no transcript of has nothing to resume: the one held is named as untranscribed.
    assert conversation(brain, SessionId("n1")) == Fresh(SessionId("n1"), SessionId("c1"))
    transcript(brain, "c1")
    assert conversation(brain, SessionId("n1")) == Resumed(SessionId("c1"))
    # Resumed under its own session, which Claude Code keeps: never a session id of its own beside it.
    argv = command(replace(launch(tmp_path), conversation=Resumed(SessionId("c1")), brain=Runnable(PinnedClaude(Path("/real/claude"), pinned.PIN.version), None)), "http://127.0.0.1:7")
    assert argv[argv.index("--resume") + 1] == "c1" and "--session-id" not in argv


def test_the_mode_the_brains_settings_name_is_said_on_its_command_line_too_so_claude_code_offers_no_other(tmp_path: Path) -> None:
    """Claude Code offers to make auto mode the default to a session whose mode its user settings alone name, and the first
    turn typed into the offer answers Yes (promptctl-brain-lq3.mcw): the same mode said in --settings means no offer."""
    argv = command(replace(launch(tmp_path), brain=Runnable(PinnedClaude(Path("/real/claude"), pinned.PIN.version), "acceptEdits")), "http://127.0.0.1:7")
    assert json.loads(argv[argv.index("--settings") + 1])["permissions"] == {"defaultMode": "acceptEdits"}


def test_the_mode_the_brains_settings_name_is_read_as_claude_code_reads_it_and_one_it_does_not_take_refuses_the_start(tmp_path: Path) -> None:
    brain = tmp_path / "brain"
    brain.mkdir()
    settings = brain / "settings.json"
    script = tmp_path / "claude"
    script.write_text("#!/bin/sh\n")
    script.chmod(0o755)
    brain_pin = pin(brain, script)

    def ran(said: dict[str, object]) -> Runnable | tuple[str, ...]:
        settings.write_text(json.dumps({"syncClaudeAiSkills": False, "syncClaudeAiPlugins": False, **said}))
        return configdir.runnable(configdir.read(brain, brain_pin, UNMANAGED))

    def refused(ran: Runnable | tuple[str, ...]) -> str:
        match ran:
            case (refusal,):
                return refusal
            case _:
                raise AssertionError(f"{ran} is not one refusal")

    assert ran({}) == Runnable(brain_pin.verified(brain), None)
    assert ran({"permissions": {"defaultMode": "plan", "allow": ["Bash(ls:*)"]}}) == Runnable(brain_pin.verified(brain), "plan")
    # Claude Code's other name for its default mode.
    assert ran({"permissions": {"defaultMode": "manual"}}) == Runnable(brain_pin.verified(brain), "default")
    assert refused(ran({"permissions": {"defaultMode": "acceptedits"}})) == f'the brain\'s settings name a defaultMode Claude Code does not take, "acceptedits": name one of acceptEdits, auto, bypassPermissions, default, dontAsk, plan, manual in {settings}'
    assert "the brain's settings name no defaultMode hands can read" in refused(ran({"permissions": {"defaultMode": 3}}))
    settings.unlink()
    settings.mkdir()
    assert "the brain's settings could not be read" in refused(configdir.runnable(configdir.read(brain, brain_pin, UNMANAGED)))


def test_each_file_of_the_machines_policy_whose_env_routes_the_brain_around_hands_proxy_refuses_a_brain_through_it(tmp_path: Path) -> None:
    brain = tmp_path / "brain"
    onboard(brain)
    script = tmp_path / "claude"
    script.write_text("#!/bin/sh\n")
    script.chmod(0o755)
    brain_pin = pin(brain, script)
    machine = managed(tmp_path / "machine", "brain-runner")
    assert configdir.runnable(configdir.read(brain, brain_pin, machine)) == Runnable(brain_pin.verified(brain), None)
    # Its managed settings, their drop-ins, and the plists of the machine and of the account the brain runs as.
    drop_ins, account = machine.folder / "managed-settings.d", machine.preferences / "brain-runner"
    drop_ins.mkdir(parents=True)
    account.mkdir(parents=True)
    (machine.folder / "managed-settings.json").write_text(json.dumps({"permissions": {"allow": ["WebFetch"]}, "env": {"PATH": "/bin"}}))
    (drop_ins / "10-proxy.json").write_text(json.dumps({"env": {"HTTPS_PROXY": "http://corp:3128", "NO_PROXY": "*"}}))
    (machine.preferences / "com.anthropic.claudecode.plist").write_text("not a plist")
    (account / "com.anthropic.claudecode.plist").write_bytes(plistlib.dumps({"env": {"ANTHROPIC_BASE_URL": "https://gateway.example"}}))
    config = configdir.read(brain, brain_pin, machine)
    # A policy is optional enterprise config: one hands cannot read, the machine's plist here, refuses no run.
    assert configdir.runnable(config) == Runnable(brain_pin.verified(brain), None)
    # What a policy's env routes refuses a brain started through hands' proxy, saying what each variable would do there.
    over = "in its env, which Claude Code puts over the environment hands starts the brain in"
    assert configdir.around_proxy(config) == (
        f"{drop_ins / '10-proxy.json'} sets HTTPS_PROXY, NO_PROXY {over}: HTTPS_PROXY would send the brain's requests around hands' proxy; NO_PROXY would override which hosts skip hands' proxy: remove them from it",
        f"{account / 'com.anthropic.claudecode.plist'} sets ANTHROPIC_BASE_URL {over}: ANTHROPIC_BASE_URL would make Claude Code a gateway's client in place of Anthropic's API's: remove them from it",
    )


UNTOLD = Unread("the account hands runs as cannot be told: no such uid")


@pytest.mark.parametrize(
    ("policy", "account", "unread"),
    [
        # An empty managed-settings.json, as a Mac once given and then cleared of a policy holds.
        ("", "tester", "the env {} gives Claude Code ("),
        ('{"env": ["HTTPS_PROXY"]}', "tester", "the env {} gives Claude Code ("),
        ('{"env": {"ANTHROPIC_API_KEY": 123}}', "tester", "the API key {} sets in its env ("),
        # A file hands cannot read whatever user it runs as: a folder where the file would be.
        (None, "tester", "the env {} gives Claude Code ("),
        # The account the brain runs as cannot be told, so neither can its plist.
        ("{}", UNTOLD, None),
    ],
    ids=["empty", "env not an object", "key not a string", "unreadable", "account unknown"],
)
def test_a_machine_policy_hands_cannot_read_refuses_no_run_and_is_named_on_the_starts_event(tmp_path: Path, policy: str | None, account: str | Unread, unread: str | None) -> None:
    brain = tmp_path / "brain"
    onboard(brain)
    script = tmp_path / "claude"
    script.write_text("#!/bin/sh\n")
    script.chmod(0o755)
    brain_pin = pin(brain, script)
    machine = replace(managed(tmp_path / "machine"), account=account)
    machine.folder.mkdir(parents=True)
    file = machine.folder / "managed-settings.json"
    if policy is None:
        file.mkdir()
    else:
        file.write_text(policy)
    config = configdir.read(brain, brain_pin, machine)
    assert (configdir.runnable(config), configdir.around_proxy(config)) == (Runnable(brain_pin.verified(brain), None), ())
    match configdir.unread_policy(config), unread:
        case (named,), str():
            assert named.startswith(unread.format(machine.folder / "managed-settings.json")), named
        case (named,), None:
            assert named == f"the env {machine.preferences} gives Claude Code (the plist of the account the brain runs as is under it, and {UNTOLD.reason})", named
        case named, _:
            raise AssertionError(f"{named} does not name the one policy hands cannot read")


def test_an_env_that_routes_the_brain_refuses_only_a_brain_through_hands_proxy_and_an_unreadable_key_hides_none_of_it(tmp_path: Path) -> None:
    brain = tmp_path / "brain"
    onboard(brain)
    script = tmp_path / "claude"
    script.write_text("#!/bin/sh\n")
    script.chmod(0o755)
    brain_pin = pin(brain, script)
    settings = brain / "settings.json"
    settings.write_text(json.dumps({"syncClaudeAiSkills": False, "syncClaudeAiPlugins": False, "env": {"NODE_EXTRA_CA_CERTS": "/etc/corp.pem"}}))
    config = configdir.read(brain, brain_pin, UNMANAGED)
    # A login, or its status, reaches the API directly: no proxy of hands' is in its environment for the env to override.
    assert configdir.runnable(config) == Runnable(brain_pin.verified(brain), None)
    routed = f"{settings} sets NODE_EXTRA_CA_CERTS in its env, which Claude Code puts over the environment hands starts the brain in: NODE_EXTRA_CA_CERTS would replace the trust hands gives the brain, its proxy's authority among it: remove them from it"
    assert configdir.around_proxy(config) == (routed,)
    # A key hands cannot read is refused on its own, and the routing beside it still is.
    settings.write_text(json.dumps({"syncClaudeAiSkills": False, "syncClaudeAiPlugins": False, "env": {"ANTHROPIC_API_KEY": 7, "NODE_EXTRA_CA_CERTS": "/etc/corp.pem"}}))
    config = configdir.read(brain, brain_pin, UNMANAGED)
    match configdir.runnable(config):
        case (unread,):
            assert unread.startswith(f"hands cannot read the API key {settings} sets in its env ("), unread
        case ran:
            raise AssertionError(f"{ran} is not the one refusal")
    assert configdir.around_proxy(config) == (routed,)


@pytest.mark.outside
async def test_the_brain_starts_with_the_mode_its_settings_name_on_its_command_line_and_its_launch_says_which(tmp_path: Path, fake_claude: Path, fritter: Path) -> None:
    workdir(tmp_path / "brain")
    (tmp_path / "brain" / "settings.json").write_text(json.dumps({"syncClaudeAiSkills": False, "syncClaudeAiPlugins": False, "permissions": {"defaultMode": "manual"}}))
    # Run with what the start's preflight read of them.
    ran = configdir.runnable(configdir.read(tmp_path / "brain", pin(tmp_path / "brain", fake_claude), UNMANAGED))
    assert isinstance(ran, Runnable)
    recorded: list[Entry] = []
    brain = await launched_brain(SYSTEM, replace(launch(tmp_path), brain=ran), recorded.append)
    await brain.stop()
    [launched] = events(recorded, "brain.launch")
    assert launched.facts["mode"] == "default"


@pytest.mark.outside
async def test_a_permission_the_brains_setup_asks_about_holds_its_turn_until_answered_and_only_a_yes_runs_the_tool(tmp_path: Path, fake_claude: Path) -> None:
    recorded: list[Entry] = []
    held: list[Asked] = []
    notes = tmp_path / "notes.txt"
    no = heard("No, leave it.")
    assert isinstance(no, Deny)
    brain = await launched_brain(SYSTEM, launch(tmp_path), recorded.append)
    try:
        turn = asyncio.create_task(brain.ask("write", held.append))
        await until(lambda: len(held) == 1)
        assert held[0].permission == Permission("Write", {"file_path": str(notes), "content": "hello"})
        # Held: the turn waits on the user, and the tool has not run.
        await asyncio.sleep(0.3)
        assert not turn.done() and not notes.exists()
        held[0].settle(Allow())
        assert await asyncio.wait_for(turn, 10) == BrainAnswered("p1", None)
        assert notes.read_text() == "hello"
        notes.unlink()
        turn = asyncio.create_task(brain.ask("write", held.append))
        await until(lambda: len(held) == 2)
        held[1].settle(no)
        assert await asyncio.wait_for(turn, 10) == BrainAnswered("p2", None)
        assert not notes.exists()
    finally:
        await brain.stop()
    # The brain heard each decision, the no with the user's words; nothing was typed into it while it held one.
    assert typed(tmp_path) == [
        ["prompt", " write"], ["permission", "allow", "", False], ["elicitation", "decline"],
        ["prompt", " write"], ["permission", "deny", no.message, False], ["elicitation", "decline"],
    ]
    assert permissions(recorded) == [("p1", "Write", Allow()), ("p2", "Write", no)]
    assert [event.facts for event in events(recorded, "brain.elicitation")] == [{"prompt": "p1", "server": "probe"}, {"prompt": "p2", "server": "probe"}]


def _chord_read(tmp: Path) -> Callable[[float], Awaitable[None]]:
    """A take's time that is up once the stand-in has read the submit chord and done nothing with it: never on a clock."""

    async def sleep(seconds: float) -> None:
        if seconds != TAKE_SECONDS:
            await asyncio.sleep(seconds)
            return
        while ["unbound"] not in typed(tmp):
            await asyncio.sleep(0.01)

    return sleep


@pytest.mark.outside
async def test_a_dialog_still_drawn_after_it_was_answered_no_takes_no_key_and_the_next_turn_is_typed_once_the_prompt_shows(
    tmp_path: Path, fake_claude: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The ticket's case (promptctl-brain-q9s8.45d): a Write held and answered no, and the next turn asked at once, while
    Claude Code still draws the dialog it has not yet taken down. hands types nothing until the screen shows the prompt,
    and then its keys can answer nothing."""
    release = tmp_path / "release"
    monkeypatch.setenv("RELEASE", str(release))
    looked_at_dialog = 0
    screen = process.InTmux.screen

    async def watched(self: process.InTmux) -> str:
        # The dialog is taken down only once hands has looked at it twice: by an event of hands', never by a lag.
        nonlocal looked_at_dialog
        shown = await screen(self)
        if "Do you want to create" in shown:
            looked_at_dialog += 1
            if looked_at_dialog == 2:
                release.touch()
        return shown

    monkeypatch.setattr(process.InTmux, "screen", watched)
    no = heard("No, leave it.")
    recorded: list[Entry] = []
    brain = await launched_brain(SYSTEM, launch(tmp_path), recorded.append)
    try:
        assert await asyncio.wait_for(brain.ask("ask held", lambda asked: asked.settle(no)), 10) == BrainAnswered("p1", None)
        assert await asyncio.wait_for(brain.ask("and now?", unasked), 10) == BrainAnswered("p2", None)
    finally:
        await brain.stop()
    assert looked_at_dialog >= 2
    # No key reached the dialog: no paste was dropped by it, no Return said yes to it, no chord was sent to nothing.
    assert [line for line in typed(tmp_path) if line[0] in ("dropped", "approved", "unbound")] == []
    assert ["prompt", " and now?"] in typed(tmp_path)
    [(_, tool, decision)] = permissions(recorded)
    assert tool == "Write" and isinstance(decision, Deny)
    assert not (tmp_path / "notes.txt").exists()
    first, second = events(recorded, "brain.turn")
    assert first.facts["looks"] == 1 and isinstance(looks := second.facts["looks"], int) and looks >= 2


@pytest.mark.outside
async def test_a_dialog_that_takes_the_paste_answers_nothing_and_the_turn_is_untaken_saying_what_the_screen_showed(
    tmp_path: Path, fake_claude: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A dialog committed between hands' look at the screen and Claude Code's read of the paste.
    monkeypatch.setenv("AMBUSH", "1")
    brain = await launched_brain(Sleeping(_chord_read(tmp_path)), launch(tmp_path), lambda _entry: None)
    try:
        with pytest.raises(Untaken, match="Do you want to create ambush.txt"):
            await asyncio.wait_for(brain.ask("hello", unasked), 10)
    finally:
        await brain.stop()
    # Nothing is pressed to clear what the screen never showed: the dialog dropped the words.
    assert typed(tmp_path) == [["dropped", " hello"], ["unbound"]]


@pytest.mark.outside
async def test_the_brains_keybindings_are_hands_own_written_whole_at_every_start(tmp_path: Path, fake_claude: Path) -> None:
    keybindings = tmp_path / "brain" / "keybindings.json"
    keybindings.parent.mkdir(parents=True, exist_ok=True)
    keybindings.write_text(json.dumps({"bindings": [{"context": "Chat", "bindings": {"ctrl+q": "chat:newline"}}]}))
    brain = await launched_brain(SYSTEM, launch(tmp_path), lambda _entry: None)
    await brain.stop()
    assert json.loads(keybindings.read_text()) == KEYBINDINGS
    # The chord bound is the one hands types, and Return no longer sends the prompt.
    assert KEYBINDINGS == {"bindings": [{"context": "Chat", "bindings": {"ctrl+q": "chat:submit", "enter": None}}]} and SUBMIT == "ctrl_q"


@pytest.mark.outside
async def test_a_turn_typed_after_its_keybindings_were_edited_to_unbind_the_chord_is_untaken_showing_its_words_at_the_prompt(tmp_path: Path, fake_claude: Path) -> None:
    brain = await launched_brain(Sleeping(_chord_read(tmp_path)), launch(tmp_path), lambda _entry: None)
    try:
        # As a person's edit while the brain runs, which Claude Code reloads at once.
        (tmp_path / "brain" / "keybindings.json").write_text(json.dumps({"bindings": []}))
        with pytest.raises(Untaken, match="did not take the turn typed into it") as untaken:
            await asyncio.wait_for(brain.ask("hello", unasked), 10)
    finally:
        await brain.stop()
    assert "❯  hello" in str(untaken.value)


@pytest.mark.outside
async def test_a_turn_typed_after_an_untaken_one_is_submitted_as_its_own_words_alone(tmp_path: Path, fake_claude: Path) -> None:
    read, takes = _chord_read(tmp_path), 0

    async def sleep(seconds: float) -> None:
        # The first take is up once the unbound chord is read; the second, once taken, is never up.
        nonlocal takes
        takes += seconds == TAKE_SECONDS
        await (read(seconds) if takes <= 1 else asyncio.sleep(seconds))

    brain = await launched_brain(Sleeping(sleep), launch(tmp_path), lambda _entry: None)
    try:
        (tmp_path / "brain" / "keybindings.json").write_text(json.dumps({"bindings": []}))
        with pytest.raises(Untaken):
            await asyncio.wait_for(brain.ask("hello", unasked), 10)
        (tmp_path / "brain" / "keybindings.json").write_text(json.dumps(KEYBINDINGS))
        assert await asyncio.wait_for(brain.ask("and now?", unasked), 10) == BrainAnswered("p1", None)
    finally:
        await brain.stop()
    assert [line[1].strip() for line in typed(tmp_path) if line[0] == "prompt"] == ["and now?"]
    # The untaken words were deleted by the next turn's look, with the input's editing keys: no Escape, no Ctrl-C.
    assert [line[0] for line in typed(tmp_path) if line[0] not in ("prompt", "unbound", "dropped")] == ["ctrl_e", "ctrl_u", "ctrl_k", "ctrl_h"]


@pytest.mark.outside
async def test_a_permission_nobody_answers_is_refused_before_its_hooks_day_ends(tmp_path: Path, fake_claude: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("hands.brain.process.BRAIN_REPLY_BY_SECONDS", 0.3)
    recorded: list[Entry] = []
    held: list[Asked] = []
    brain = await launched_brain(SYSTEM, launch(tmp_path), recorded.append)
    try:
        with unit("voice.turn", recorded.append, begun(SYSTEM)):
            asking = here()
            turn = asyncio.create_task(brain.ask("write", held.append))
            await until(lambda: len(held) == 1)
            # The turn's request, read off the wire while the turn holds its permission.
            brain.hear(Sent("x1", SessionId("b1"), MainTurn(None), None, {"messages": [], "tools": [{"name": "Write"}, {"name": "mcp__hands__read_session"}]}))
            assert await asyncio.wait_for(turn, 10) == BrainAnswered("p1", None)
    finally:
        await brain.stop()
    assert (await held[0].decided()) == Deny(UNANSWERED)
    assert permissions(recorded) == [("p1", "Write", Deny(UNANSWERED))]
    # The brain's turn is a part of the voice turn that asked it, with the tools its request offered; the permission is a
    # part of the brain's turn it was held for, timed from its post to its answer.
    [brain_turn] = events(recorded, "brain.turn")
    assert (brain_turn.trace_id, brain_turn.parent_id) == (asking.trace_id, asking.span_id)
    assert isinstance(brain_turn.facts["at_prompt_after"], float)
    assert untimed(brain_turn.facts) == {"looks": 1, "taken": "p1", "queued": False, "offered": ("Write", "mcp__hands__read_session"), "told": "p1", "order_lost": None, "ids": ("p1",), "matched": "id"}
    [permission] = events(recorded, "brain.permission")
    assert (permission.trace_id, permission.parent_id) == (asking.trace_id, brain_turn.span_id) and permission.duration_ms >= 300
    assert not (tmp_path / "notes.txt").exists()


@pytest.mark.outside
async def test_a_permission_posted_under_another_turns_prompt_is_refused_and_never_asked(tmp_path: Path, fake_claude: Path) -> None:
    recorded: list[Entry] = []
    held: list[Asked] = []
    brain = await launched_brain(SYSTEM, launch(tmp_path), recorded.append)
    try:
        assert await asyncio.wait_for(brain.ask("stray", held.append), 10) == BrainAnswered("p1", None)
    finally:
        await brain.stop()
    assert held == []
    assert permissions(recorded) == [("p0", "Write", Deny(NOBODY))]
    # No turn's own, so a part of the brain's launch.
    [launched] = events(recorded, "brain.launch")
    [permission] = events(recorded, "brain.permission")
    assert permission.parent_id == launched.span_id


@pytest.mark.outside
async def test_a_turn_the_api_fails_ends_at_its_stop_failure_hook_saying_what_failed_it(tmp_path: Path, fake_claude: Path) -> None:
    recorded: list[Entry] = []
    brain = await launched_brain(SYSTEM, launch(tmp_path), recorded.append)
    try:
        assert await brain.ask("fail", unasked) == BrainAnswered("p1", StopFailed("unknown", "API Error: 400 refused"))
        # An asker that stops waiting leaves the turn to run to its end, and its event still says what failed it.
        asking = asyncio.create_task(brain.ask("fail", unasked))
        await until(lambda: sum(line[0] == "prompt" for line in typed(tmp_path)) == 2)
        asking.cancel()
        await until(lambda: len(events(recorded, "brain.turn")) == 2)
        assert await brain.ask("and now?", unasked) == BrainAnswered("p3", None)
    finally:
        await brain.stop()
    failed, left, _ = events(recorded, "brain.turn")
    assert [(turn.outcome, turn.error, turn.facts["told"]) for turn in (failed, left)] == [
        ("failed", "the brain's turn ended in error: unknown: API Error: 400 refused", "p1"),
        ("failed", "the brain's turn ended in error: unknown: API Error: 400 refused", "p2"),
    ]


@pytest.mark.outside
async def test_a_stop_failure_whose_kind_or_text_is_missing_empty_or_not_text_still_ends_its_turn(tmp_path: Path, fake_claude: Path, errors: list[str]) -> None:
    # Both only narrate the failure: refusing the hook over either would leave the turn waiting on an end already posted.
    brain = await launched_brain(SYSTEM, launch(tmp_path), list[Entry]().append)
    try:
        assert await brain.ask("fail blank", unasked) == BrainAnswered("p1", StopFailed("authentication_failed", None))
        assert await brain.ask("fail odd", unasked) == BrainAnswered("p2", StopFailed("server_error", None))
        assert await brain.ask("fail unnamed", unasked) == BrainAnswered("p3", StopFailed(None, None))
    finally:
        await brain.stop()
    assert taken(errors) == ["StopFailure carried last_assistant_message as dict, not a string, so its turn is told without it"]


@pytest.mark.outside
async def test_an_interrupt_stops_the_turn_in_flight_as_escape_does_and_with_none_types_nothing(tmp_path: Path, fake_claude: Path) -> None:
    recorded: list[Entry] = []
    brain = await launched_brain(SYSTEM, launch(tmp_path), recorded.append)
    try:
        assert brain.interrupt(brain.answering()) is False
        # A turn that runs until Escape stops it.
        asking = asyncio.ensure_future(brain.ask("wait", unasked))
        await until(lambda: [line[0] for line in typed(tmp_path)] == ["prompt"])
        assert brain.interrupt(brain.answering()) is True
        assert await asyncio.wait_for(asking, 10) == BrainStopped()
        assert brain.interrupt(brain.answering()) is False
        # Escape, then Ctrl-C, which empties whatever Escape put back in the input: read by the fake as it reads them.
        await until(lambda: [line[0] for line in typed(tmp_path)] == ["prompt", "escape", "ctrl_c"])
    finally:
        await brain.stop()
    await until(lambda: len(events(recorded, "brain.turn")) == 1)
    [turn] = events(recorded, "brain.turn")
    # The turn its Escape stopped was told, under the id it ran under, before it was over.
    assert (turn.outcome, turn.facts["stopped"], turn.facts["taken"], turn.facts["told"]) == ("ok", True, "p1", "p1")


@pytest.mark.outside
async def test_a_stop_claude_code_does_not_carry_out_fails_its_turn_saying_what_the_model_holds_and_what_it_showed(tmp_path: Path, fake_claude: Path) -> None:
    # [LAW:no-silent-failure] a turn Claude Code runs on after its Escape is no stopped turn: its asker is told so, once
    # the stop's time has passed, and the next turn is not typed into it as though it were over.
    recorded: list[Entry] = []
    stopping = asyncio.Event()

    async def sleep(seconds: float) -> None:
        # A take waits as long as one does; the stop's time passes once the stand-in has read its keys.
        await (stopping.wait() if seconds == INTERRUPT_SECONDS else asyncio.sleep(seconds))

    brain = await launched_brain(Sleeping(sleep), launch(tmp_path), recorded.append)
    try:
        asking = asyncio.ensure_future(brain.ask("stuck", unasked))
        await until(lambda: [line[0] for line in typed(tmp_path)] == ["prompt"])
        assert brain.interrupt(brain.answering()) is True
        await until(lambda: [line[0] for line in typed(tmp_path)] == ["prompt", "escape"])
        assert not asking.done()
        stopping.set()
        with pytest.raises(StopUnrecorded, match=rf"did not stop what hands pressed Escape for in {re.escape(f'{INTERRUPT_SECONDS:g}')}s: the model holds Session\(.*turn=Opened\(turn='p1'.*it showed:") as raised:
            await asyncio.wait_for(asking, 10)
        # The stop's Ctrl-C went only once its time had passed, never while Claude Code might still read it with the ESC
        # as one chord that does neither (promptctl-testing-px1f.6i5).
        await until(lambda: [line[0] for line in typed(tmp_path)] == ["prompt", "escape", "ctrl_c"])
    finally:
        await brain.stop()
    # The model's account says what it holds of the brain's dialogs: none, each refused as the stop went, and the stop
    # still ending what Claude Code runs.
    assert f"dialogs=(), ending=DenyAndInterrupt(message={STOPPED!r})" in str(raised.value)
    await until(lambda: len(events(recorded, "brain.turn")) == 1)
    [turn] = events(recorded, "brain.turn")
    assert (turn.outcome, turn.facts["taken"]) == ("failed", "p1") and turn.error is not None and turn.error.startswith("the brain failed the turn: the brain's Claude Code did not stop")


@pytest.mark.outside
async def test_a_stop_told_past_its_bound_still_empties_the_input_so_the_next_turn_is_not_typed_onto_its_prompt(tmp_path: Path, fake_claude: Path) -> None:
    # [LAW:no-silent-failure] Claude Code acts on the Escape and puts the stopped prompt back in its input, but the model
    # hears it only after the stop's time has passed: the stop fails, and its Ctrl-C still empties the input, so the next
    # turn is not typed onto the prompt the Escape put back.
    stopping, performing = asyncio.Event(), asyncio.Event()

    async def sleep(seconds: float) -> None:
        await (stopping.wait() if seconds == INTERRUPT_SECONDS else asyncio.sleep(seconds))

    brain = await launched_brain(Sleeping(sleep), launch(tmp_path), lambda _entry: None)
    try:
        asking = asyncio.ensure_future(brain.ask("wait", unasked))
        await until(lambda: brain._turn is not None and brain._turn.taken.done())  # pyright: ignore[reportPrivateUsage]
        perform = brain._sessions._perform  # pyright: ignore[reportPrivateUsage]

        async def told_late(effect: Effect) -> None:
            if isinstance(effect, Summarise):
                await performing.wait()
            await perform(effect)

        brain._sessions._perform = told_late  # pyright: ignore[reportPrivateUsage, reportAttributeAccessIssue]
        assert brain.interrupt(brain.answering()) is True
        await until(brain._all_told)  # pyright: ignore[reportPrivateUsage]
        stopping.set()
        with pytest.raises(StopUnrecorded):
            await asyncio.wait_for(asking, 10)
        performing.set()
        await brain.ask("and now?", unasked)
    finally:
        performing.set()
        await brain.stop()
    assert typed(tmp_path) == [["prompt", " wait"], ["escape", ""], ["ctrl_c", " wait"], ["prompt", " and now?"]]


def test_text_passed_on_to_the_brain_is_typed_as_the_characters_it_shows() -> None:
    # What a terminal is told is dropped, line ends are newlines, a tab is its spaces, any other control is spelled out,
    # and a closing backslash is kept from the Return that sends it.
    assert pasted("\x1b[31mred\x1b[0m\r\nnext\rline\n\tgo\tthere\x07 C:\\") == "red\nnext\nline\n    go  there\\x07 C:\\ "
    assert pasted("plain\nwords") == "plain\nwords"
    # Half of an emoji that was cut in two is spelled out; a whole one is itself.
    assert pasted("cut \ud83d, whole \U0001f600") == "cut \\ud83d, whole \U0001f600"


@pytest.mark.outside
async def test_a_brain_that_dies_mid_turn_fails_the_turn_and_says_once_how_it_ended(
    tmp_path: Path, fake_claude: Path
) -> None:
    recorded: list[Entry] = []
    brain = await launched_brain(SYSTEM, launch(tmp_path), recorded.append)
    try:
        # Bounded, so a brain that never dies fails here, naming the wait it hung in.
        async with asyncio.timeout(TAKE_SECONDS * 2):
            with pytest.raises(BrainGone, match="exited"):
                await brain.ask("die", unasked)
            assert await brain.exited() == 3
            with pytest.raises(BrainGone, match="before it was asked"):
                await brain.ask("anyone?", unasked)
    finally:
        # The watch that saw it die and this stop both wait on the one exit; a brain that did not die is ended here.
        await brain.stop()
    [ran] = events(recorded, "brain.run")
    shown = ran.facts["shown"]
    assert ran.facts["code"] == 3 and isinstance(shown, str) and "bye" in shown


@pytest.mark.outside
async def test_a_brain_slow_to_read_its_terminal_is_typed_into_once_its_input_is_up(
    tmp_path: Path, fake_claude: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A loaded machine starts it slowly: a turn typed before it reads raw has its Return made a newline, and is untaken.
    monkeypatch.setenv("STARTS_AFTER", "1")
    brain = await launched_brain(SYSTEM, launch(tmp_path), lambda _entry: None)
    try:
        async with asyncio.timeout(TAKE_SECONDS * 2):
            assert await brain.ask("what is running?", unasked) == BrainAnswered("p1", None)
    finally:
        await brain.stop()


@pytest.mark.outside
async def test_a_turn_never_taken_fails_showing_the_screen_and_the_next_turn_is_its_own(
    tmp_path: Path, fake_claude: Path
) -> None:
    brain = await launched_brain(Sleeping(typings_answered(tmp_path)), launch(tmp_path), lambda _entry: None)
    try:
        with pytest.raises(Untaken, match="did not take the turn typed into it"):
            await brain.ask("deaf", unasked)
        assert await brain.ask("and now?", unasked) == BrainAnswered("p2", None)
    finally:
        await brain.stop()


@pytest.mark.outside
async def test_a_turn_taken_as_other_words_is_typed_once_and_what_it_left_running_is_stopped_before_the_next_is_typed(
    tmp_path: Path, fake_claude: Path
) -> None:
    recorded: list[Entry] = []
    brain = await launched_brain(Sleeping(typings_answered(tmp_path)), launch(tmp_path), recorded.append)
    try:
        # What Claude Code took is not what was typed, so the turn is never taken; typed once, as the same words would be
        # taken the same way again.
        with pytest.raises(Untaken):
            await brain.ask("garbled", unasked)
        # What it took runs on as a turn of Claude Code's that answers no turn of the brain's: the model says so, and it
        # is stopped with Escape and Ctrl-C before the next turn is typed.
        assert await asyncio.wait_for(brain.ask("and now?", unasked), 10) == BrainAnswered("p2", None)
    finally:
        await brain.stop()
    assert typed(tmp_path) == [["prompt", " garbled"], ["escape", ""], ["ctrl_c", " garbled"], ["prompt", " and now?"]]
    untaken, answered = events(recorded, "brain.turn")
    assert (untaken.facts["taken"], untaken.facts["ids"]) == (None, None)
    assert (answered.facts["taken"], answered.facts["ids"], answered.facts["matched"], answered.facts["told"]) == ("p2", ("p2",), "id", "p2")


@pytest.mark.outside
async def test_a_turn_is_taken_as_claude_code_keeps_what_it_typed(tmp_path: Path, fake_claude: Path) -> None:
    brain = await launched_brain(SYSTEM, launch(tmp_path), lambda _entry: None)
    try:
        # A long paste comes back in its tags, and a closing backslash's space comes back trimmed.
        assert await asyncio.wait_for(brain.ask("one\ntwo\nthree\nfour", unasked), 10) == BrainAnswered("p1", None)
        assert await asyncio.wait_for(brain.ask("path C:\\", unasked), 10) == BrainAnswered("p2", None)
    finally:
        await brain.stop()


def _played(tmp: Path) -> int:
    """How many lines of a replayed recording the stand-in has started saying: a replay opens with hooks posted and
    statuses set before its first transcript record, and each of those is the replay moving."""
    said = tmp / "said.log"
    return len(said.read_text()) if said.exists() else 0


def _opening(name: str) -> int:
    """How many lines a replay of `name` says before its first transcript record."""
    return next(index for index, line in enumerate(turns.played(RECORDINGS[name], subscribed=list(BRAIN_HOOKS), session="s", first=0, prompt="p")) if isinstance(line, turns.Written))


# One replay whose opening outlasts the patience while each line of it, paused before it starts, leaves as much of the
# patience as it can to spare: a loaded machine slow through the opening is slow, not stalled.
_SLOW = "sent_now_mid_batch"
_SLOW_PAUSE = PATIENCE_SECS * 1.2 / _opening(_SLOW)


@pytest.mark.outside
@pytest.mark.parametrize(("name", "pause"), [*((name, 0.0) for name in RECORDINGS), (_SLOW, _SLOW_PAUSE)])
async def test_a_recorded_claude_code_turn_is_answered_under_the_stop_that_ends_it_and_the_next_is_typed_with_nothing_before_it(tmp_path: Path, fake_claude: Path, monkeypatch: pytest.MonkeyPatch, name: str, pause: float) -> None:
    monkeypatch.setenv("PLAY_PAUSE", str(pause))
    brain = await launched_brain(SYSTEM, launch(tmp_path), lambda _: None)
    asking = asyncio.create_task(brain.ask(f"play {name}", unasked))
    following: asyncio.Task[BrainEnded] | None = None
    try:
        # Played to its end, every hook of it answered: whatever the brain makes of the turn, it has made by then.
        await patiently(lambda: ["played", name] in typed(tmp_path), lambda: (len(typed(tmp_path)), _played(tmp_path)))
        # Its Stop was answered before its last line was played, so the answer has only to reach the asker, within the
        # patience: one never given is the expected failure, not a stall. The typed turn ends at the first Stop posted.
        with suppress(TimeoutError):
            await patiently(asking.done, lambda: None)
        assert asking.done() and asking.result() == BrainAnswered(stops(RECORDINGS[name])[0], None)
        following = asyncio.create_task(brain.ask("and then?", unasked))
        # [LAW:no-silent-failure] a stall is a TimeoutError, never the expected failure.
        await patiently(following.done, lambda: len(typed(tmp_path)))
        assert following.result() == BrainAnswered(f"p{prompts(RECORDINGS[name]) + 1}", None)
    finally:
        asking.cancel()
        if following is not None:
            following.cancel()
        await brain.stop()
    assert typed(tmp_path) == [["prompt", f" play {name}"], ["played", name], ["prompt", " and then?"]]


async def _fails_at_once(_take: float) -> None:
    raise RuntimeError("no clock")


async def _fails_as_it_is_ended(_take: float) -> None:
    try:
        await asyncio.Event().wait()
    except asyncio.CancelledError:
        raise RuntimeError("no clock") from None


@pytest.mark.outside
@pytest.mark.parametrize(("sleep", "typed"), [(_fails_at_once, "deaf"), (_fails_as_it_is_ended, "wait")])
async def test_a_take_whose_time_fails_to_pass_fails_its_asker_says_so_once_and_is_never_called_untaken(
    tmp_path: Path, fake_claude: Path, sleep: Callable[[float], Awaitable[None]], typed: str, errors: list[str]
) -> None:
    # A sleep that fails as the turn's taking ends it fails as surely as one that fails while it runs.
    recorded: list[Entry] = []
    brain = await launched_brain(taking(sleep), launch(tmp_path), recorded.append)
    try:
        with pytest.raises(RuntimeError, match="no clock"):
            await brain.ask(typed, unasked)
    finally:
        await brain.stop()
    # Each time the broken clock fails is said: the take's, and, for a turn that was taken, the wait of the stop that
    # ends it, which waits on the same clock.
    assert set(taken(errors)) == {"the brain's own work failed: RuntimeError('no clock')"}
    [failed] = events(recorded, "brain.turn")
    assert (failed.outcome, failed.error) == ("failed", "RuntimeError: no clock")


@pytest.mark.outside
async def test_a_permission_that_fails_unexpectedly_is_refused_stops_its_turn_and_says_so_once(tmp_path: Path, fake_claude: Path, errors: list[str]) -> None:
    recorded: list[Entry] = []
    asked: list[Asked] = []

    def asks(held: Asked) -> None:
        asked.append(held)
        raise RuntimeError("no voice")

    brain = await launched_brain(SYSTEM, launch(tmp_path), recorded.append)
    try:
        with pytest.raises(RuntimeError, match="no voice"):
            await asyncio.wait_for(brain.ask("write", asks), 10)
        # The brain heard the refusal, so its dialog did not hold it: its Stop comes, and the next turn is its own.
        await until(lambda: ["permission", "deny", BROKEN, True] in typed(tmp_path))
        assert await asyncio.wait_for(brain.ask("and now?", unasked), 10) == BrainAnswered("p2", None)
    finally:
        await brain.stop()
    assert taken(errors) == ["the brain's own work failed: RuntimeError('no voice')"]
    # The user's side is told the refusal the brain heard, which ends the turn, and the turn is stopped as an Escape stops it.
    assert [await held.decided() for held in asked] == [DenyAndInterrupt(BROKEN)]
    assert ["escape", ""] in typed(tmp_path)
    [permission] = events(recorded, "brain.permission")
    assert (permission.outcome, permission.error, permission.facts["decision"]) == ("failed", "RuntimeError: no voice", DenyAndInterrupt(BROKEN))
    assert not (tmp_path / "notes.txt").exists()


@pytest.mark.outside
async def test_an_asker_that_stops_waiting_leaves_the_turn_to_its_stop_and_the_next_turn_gets_its_own(tmp_path: Path, fake_claude: Path) -> None:
    recorded: list[Entry] = []
    brain = await launched_brain(SYSTEM, launch(tmp_path), recorded.append)
    try:
        asked = asyncio.create_task(brain.ask("slow", unasked))
        await asyncio.sleep(0.1)
        asked.cancel()
        assert await brain.ask("and now?", unasked) == BrainAnswered("p2", None)
    finally:
        await brain.stop()
    assert [event.event for event in events(recorded, "brain.launch") + events(recorded, "brain.run")] == ["brain.launch", "brain.run"]


def untmuxed() -> dict[str, str]:
    """This process's environment without TMUX: a tmux command run in it reaches the user's default tmux server, the one
    `tmux attach` reaches, whatever tmux the test run was started in."""
    return {name: value for name, value in os.environ.items() if name != "TMUX"}


def tmux_at(*arguments: str) -> subprocess.CompletedProcess[str]:
    """What the user's default tmux server, the one `tmux attach` reaches, answers `arguments` with."""
    return subprocess.run(["tmux", *arguments], capture_output=True, text=True, env=untmuxed())


@pytest.mark.outside
async def test_the_brain_runs_in_a_tmux_session_of_its_own_on_the_default_server_that_a_person_can_attach_to(tmp_path: Path, fake_claude: Path) -> None:
    brain = await launched_brain(SYSTEM, launch(tmp_path), lambda _entry: None)
    try:
        session = brain_session(tmp_path / "brain")
        assert session.startswith("hands-brain-")
        # The pane runs the brain's fritter, which a person attached to it watches and types into.
        assert _child_of(int(tmux_at("display-message", "-p", "-t", f"={session}:", "#{pane_pid}").stdout)) == brain.pid
    finally:
        await brain.stop()
    # Stopped with nobody attached, it leaves no session behind.
    assert tmux_at("has-session", "-t", f"={brain_session(tmp_path / 'brain')}").returncode != 0


class Person:
    """Someone at a terminal of their own, the brain's size, attached to the brain's tmux `session` as `tmux attach -t
    hands-brain` attaches them: what tmux draws for them is read as fast as it is drawn, and what they type goes to their
    terminal."""

    def __init__(self, session: str) -> None:
        self._primary, secondary = os.openpty()
        self._drawn = b""
        try:
            fcntl.ioctl(secondary, termios.TIOCSWINSZ, struct.pack("HHHH", ROWS, COLS, 0, 0))
            self._client = subprocess.Popen(["tmux", "attach-session", "-t", f"={session}"], stdin=secondary, stdout=secondary, stderr=secondary, env=untmuxed(), start_new_session=True)
        finally:
            os.close(secondary)
        self._reading = threading.Thread(target=self._read, name="a person's terminal", daemon=True)
        self._reading.start()

    def _read(self) -> None:
        # Until tmux's client, the one process holding the terminal's other side, has let go of it.
        while True:
            try:
                drawn = os.read(self._primary, 65536)
            except OSError:
                return
            if not drawn:
                return
            self._drawn += drawn

    def sees(self, text: str) -> bool:
        return text in self._drawn.decode(errors="replace")

    def types(self, keys: str) -> None:
        os.write(self._primary, keys.encode())

    def leaves(self) -> None:
        self._client.terminate()
        self._client.wait()
        self._reading.join()
        os.close(self._primary)


async def watching(session: str) -> Person:
    """A person attached to the brain's `session`, the one client on it."""
    person = Person(session)
    try:
        await until(lambda: tmux_at("list-clients", "-t", f"={session}").stdout.count("\n") == 1)
    except BaseException:
        person.leaves()
        raise
    return person


def moved_off(session: str) -> None:
    """tmux-resurrect's restore, at a server start, runs `switch-client -t <session>` naming no client: tmux moves the
    client it last saw active, here the one watching the brain, which leaves the brain's session with no client at all."""
    assert tmux_at("switch-client", "-t", "=restored").returncode == 0
    assert tmux_at("list-clients", "-t", f"={session}").stdout == ""


def tmux_with(tmp: Path, new_session: str) -> dict[str, str]:
    """This process's environment with a tmux first on its PATH that runs `new_session`, a shell command, ahead of each
    new-session, which it may exit in place of, and every command as the real tmux does."""
    shim = tmp / "bin" / "tmux"
    shim.parent.mkdir()
    shim.write_text(f'#!/bin/sh\ncase "$*" in *new-session*) {new_session};; esac\nexec {shutil.which("tmux")} "$@"\n')
    shim.chmod(0o755)
    return {**os.environ, "PATH": f"{shim.parent}:{os.environ['PATH']}"}


def grouped(leader: int) -> list[str]:
    """What still runs in the process group `leader` leads: a pane's shell leads its pane's."""
    return subprocess.run(["pgrep", "-g", str(leader)], capture_output=True, text=True).stdout.split()


@pytest.mark.outside
async def test_a_switch_client_naming_no_client_neither_fails_the_brains_start_nor_ends_it(tmp_path: Path, fake_claude: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    session = brain_session(tmp_path / "brain")
    people: list[Person] = []

    async def switched_as_it_starts(children: Children, pseudoterminals: Pseudoterminals, station: Station, account: Account, argv: Sequence[str], workspace: Path) -> InTmux:
        made = await in_tmux(children, pseudoterminals, station, account, argv, workspace)
        try:
            await until(lambda: tmux_at("has-session", "-t", f"={session}").returncode == 0)
            people.append(await watching(session))
            moved_off(session)
        except BaseException:
            # The start never holds what it was not handed: ended here.
            await made.stop()
            raise
        return made

    monkeypatch.setattr("hands.brain.process.in_tmux", switched_as_it_starts)
    assert tmux_at("new-session", "-d", "-s", "restored", "sleep 60").returncode == 0
    try:
        brain = await launched_brain(SYSTEM, launch(tmp_path), lambda _entry: None)
        try:
            # The switch came as hands started the brain, and its start went on with nobody on its session.
            assert len(people) == 1
            # It takes its turns: one now, and one after a switch once it is up.
            assert await brain.ask("what is running?", unasked) == BrainAnswered("p1", None)
            people.append(await watching(session))
            moved_off(session)
            assert await brain.ask("and now?", unasked) == BrainAnswered("p2", None)
        finally:
            await brain.stop()
    finally:
        for person in people:
            person.leaves()
        tmux_at("kill-session", "-t", "=restored")


@pytest.mark.outside
async def test_a_person_attached_to_the_brain_watches_it_and_what_they_type_reaches_it(tmp_path: Path) -> None:
    station = Station(tmp_path / "brain", tmp_path, "claude-sonnet-5-5", THROUGH, dict(os.environ))
    workspace = Path(tempfile.mkdtemp(dir="/tmp"))
    running = await in_tmux(spawned_on(SYSTEM), spawned_terminals(SYSTEM), station, PLAN, ["/bin/sh", "-c", 'echo ready; read line; echo "heard:$line"; sleep 60'], workspace)
    try:
        session = brain_session(station.config_dir)
        await until(lambda: tmux_at("has-session", "-t", f"={session}").returncode == 0)
        person = await watching(session)
        try:
            await until(lambda: person.sees("ready"))
            person.types("hello\r")
            await until(lambda: person.sees("heard:hello"))
        finally:
            person.leaves()
    finally:
        await running.stop()
        shutil.rmtree(workspace)


@pytest.mark.outside
async def test_a_brain_a_person_is_attached_to_ends_when_hands_stops_it(tmp_path: Path) -> None:
    station = Station(tmp_path / "brain", tmp_path, "claude-sonnet-5-5", THROUGH, dict(os.environ))
    workspace = Path(tempfile.mkdtemp(dir="/tmp"))
    running = await in_tmux(spawned_on(SYSTEM), spawned_terminals(SYSTEM), station, PLAN, ["/bin/sh", "-c", "sleep 60"], workspace)
    try:
        session = brain_session(station.config_dir)
        await until(lambda: tmux_at("has-session", "-t", f"={session}").returncode == 0)
        person = await watching(session)
        try:
            # The stop ends it as the kernel's hangup of hands' terminal at hands' end does, a crash among them
            # (test_a_hands_that_dies_without_stopping_its_claude_code_leaves_nothing_it_started_running): its fritter is
            # hung up with the session, which the person watching it does not keep.
            await running.stop()
            assert running.exit.result() == 128 + signal.SIGHUP
            assert tmux_at("has-session", "-t", f"={session}").returncode != 0
        finally:
            person.leaves()
    finally:
        await running.stop()
        shutil.rmtree(workspace)


@pytest.mark.outside
async def test_the_brains_exit_is_its_fritters_status_whether_it_ends_itself_or_its_session_is_ended_under_it(tmp_path: Path) -> None:
    station = Station(tmp_path / "brain", tmp_path, "claude-sonnet-5-5", THROUGH, dict(os.environ))
    # A workspace of its own for each start, as each start of hands makes one.
    first, second = Path(tempfile.mkdtemp(dir="/tmp")), Path(tempfile.mkdtemp(dir="/tmp"))
    try:
        assert await (await in_tmux(spawned_on(SYSTEM), spawned_terminals(SYSTEM), station, PLAN, ["/bin/sh", "-c", "exit 3"], first)).exit == 3
        ended = await in_tmux(spawned_on(SYSTEM), spawned_terminals(SYSTEM), station, PLAN, ["/bin/sh", "-c", "sleep 60"], second)
        try:
            await until(lambda: tmux_at("has-session", "-t", f"={brain_session(station.config_dir)}").returncode == 0)
            tmux_at("kill-session", "-t", f"={brain_session(station.config_dir)}")
            # The pane's shell outlives the hangup to say how fritter ended.
            assert await ended.exit == 128 + signal.SIGHUP
        finally:
            await ended.stop()
    finally:
        shutil.rmtree(first)
        shutil.rmtree(second)


@pytest.mark.outside
async def test_a_brain_whose_session_tmux_does_not_make_ends_at_once(tmp_path: Path) -> None:
    station = Station(tmp_path / "brain", tmp_path, "claude-sonnet-5-5", THROUGH, tmux_with(tmp_path, 'echo "no new session here" >&2; exit 1'))
    workspace = Path(tempfile.mkdtemp(dir="/tmp"))
    try:
        refused = await in_tmux(spawned_on(SYSTEM), spawned_terminals(SYSTEM), station, PLAN, ["/bin/sh", "-c", "sleep 60"], workspace)
        try:
            # Its end is known with no pane ever to wait on, not at the start's deadline.
            assert await asyncio.wait_for(asyncio.shield(refused.exit), PATIENCE_SECS) == PANE_ENDED
        finally:
            await refused.stop()
    finally:
        shutil.rmtree(workspace)


@pytest.mark.outside
async def test_a_stop_that_comes_while_tmux_makes_the_brains_session_ends_the_session_once_it_is_made(tmp_path: Path) -> None:
    reached, gate = tmp_path / "reached", tmp_path / "gate"
    # A tmux that holds each new session until the test opens the gate.
    station = Station(tmp_path / "brain", tmp_path, "claude-sonnet-5-5", THROUGH, tmux_with(tmp_path, f"touch {reached}; while [ ! -e {gate} ]; do sleep 0.01; done"))
    graced, released = asyncio.Event(), asyncio.Event()

    async def grace(seconds: float) -> None:
        if seconds != STOP_SECONDS:
            return await asyncio.sleep(seconds)
        # A stop's SIGTERM is sent before its grace is waited out, which runs out only once the test is over: the stop
        # ends by the lifeline's own end of the session, never by the kill of a lifeline past its grace.
        graced.set()
        await released.wait()

    workspace = Path(tempfile.mkdtemp(dir="/tmp"))
    running = await in_tmux(spawned_on(SYSTEM), spawned_terminals(Sleeping(grace)), station, PLAN, ["/bin/sh", "-c", "sleep 60"], workspace)
    try:
        await until(reached.exists)
        stopping = asyncio.ensure_future(running.stop())
        await graced.wait()
        gate.touch()
        await stopping
        # Hung up with its session, the pane says how fritter ended, or ends before it can.
        assert running.exit.result() in (128 + signal.SIGHUP, PANE_ENDED)
        assert tmux_at("has-session", "-t", f"={brain_session(station.config_dir)}").returncode != 0
    finally:
        gate.touch()
        released.set()
        await running.stop()
        shutil.rmtree(workspace)


@pytest.mark.outside
async def test_a_brain_whose_lifeline_is_killed_is_ended_by_hands_and_nothing_of_it_runs_on(tmp_path: Path) -> None:
    station = Station(tmp_path / "brain", tmp_path, "claude-sonnet-5-5", THROUGH, dict(os.environ))
    workspace = Path(tempfile.mkdtemp(dir="/tmp"))
    ready = tmp_path / "ready"
    running = await in_tmux(spawned_on(SYSTEM), spawned_terminals(SYSTEM), station, PLAN, ["/bin/sh", "-c", f"touch {ready}; sleep 60"], workspace)
    try:
        await until(ready.exists)
        assert (shell := running.shell) is not None
        # Killed by what hands did not send, the lifeline never ends the session, and none is left to at hands' end.
        [lifeline] = subprocess.run(["pgrep", "-P", str(os.getpid()), "-f", str(workspace / "lifeline.sh")], capture_output=True, text=True).stdout.split()
        os.kill(int(lifeline), signal.SIGKILL)
        # Hung up with its session, the pane may say how fritter ended before hands kills what is left of it.
        assert await running.exit in (128 + signal.SIGHUP, PANE_ENDED)
        assert tmux_at("has-session", "-t", f"={brain_session(station.config_dir)}").returncode != 0
        await until(lambda: not grouped(shell))
    finally:
        await running.stop()
        shutil.rmtree(workspace)


@pytest.mark.outside
async def test_a_brain_that_has_not_ended_within_its_stops_grace_is_killed_and_nothing_of_it_runs_on(tmp_path: Path) -> None:
    station = Station(tmp_path / "brain", tmp_path, "claude-sonnet-5-5", THROUGH, dict(os.environ))
    session = brain_session(station.config_dir)

    async def grace(seconds: float) -> None:
        if seconds != STOP_SECONDS:
            return await asyncio.sleep(seconds)
        # The grace runs out once the lifeline has ended the session, which the brain outlives, taking no hangup.
        await until(lambda: tmux_at("has-session", "-t", f"={session}").returncode != 0)

    workspace = Path(tempfile.mkdtemp(dir="/tmp"))
    ready = tmp_path / "ready"
    running = await in_tmux(spawned_on(SYSTEM), spawned_terminals(Sleeping(grace)), station, PLAN, ["/bin/sh", "-c", f"trap '' HUP; touch {ready}; sleep 60"], workspace)
    try:
        await until(ready.exists)
        assert (shell := running.shell) is not None
        await running.stop()
        assert running.exit.result() == PANE_ENDED
        await until(lambda: not grouped(shell))
    finally:
        await running.stop()
        shutil.rmtree(workspace)


@pytest.mark.outside
async def test_a_person_moved_off_the_brain_or_a_window_opened_beside_it_neither_ends_it_nor_keeps_it(tmp_path: Path) -> None:
    station = Station(tmp_path / "brain", tmp_path, "claude-sonnet-5-5", THROUGH, dict(os.environ))
    workspace = Path(tempfile.mkdtemp(dir="/tmp"))
    go = tmp_path / "go"
    assert tmux_at("new-session", "-d", "-s", "restored", "sleep 60").returncode == 0
    try:
        running = await in_tmux(spawned_on(SYSTEM), spawned_terminals(SYSTEM), station, PLAN, ["/bin/sh", "-c", f"while [ ! -e {go} ]; do sleep 0.05; done; exit 5"], workspace)
        try:
            session = brain_session(station.config_dir)
            await until(lambda: tmux_at("has-session", "-t", f"={session}").returncode == 0)
            person = await watching(session)
            try:
                moved_off(session)
                assert tmux_at("has-session", "-t", f"={session}").returncode == 0
                # A window opened beside it does not keep the session once fritter ends.
                assert tmux_at("new-window", "-d", "-t", f"={session}:", "sleep 60").returncode == 0
                go.touch()
                # hands learns the brain's own end with nobody on its session: fritter's status, not the 129 of a
                # session ended under it.
                assert await running.exit == 5
                await until(lambda: tmux_at("has-session", "-t", f"={session}").returncode != 0)
            finally:
                person.leaves()
        finally:
            await running.stop()
    finally:
        tmux_at("kill-session", "-t", "=restored")
        shutil.rmtree(workspace)


@pytest.mark.outside
async def test_a_stopped_brain_waits_for_its_fritters_status_and_leaves_no_session(tmp_path: Path) -> None:
    station = Station(tmp_path / "brain", tmp_path, "claude-sonnet-5-5", THROUGH, dict(os.environ))
    workspace = Path(tempfile.mkdtemp(dir="/tmp"))
    try:
        ready = tmp_path / "ready"
        running = await in_tmux(spawned_on(SYSTEM), spawned_terminals(SYSTEM), station, PLAN, ["/bin/sh", "-c", f"trap 'exit 7' HUP; touch {ready}; while :; do sleep 0.05; done"], workspace)
        await until(ready.exists)
        await running.stop()
        assert running.exit.result() == 7
        assert tmux_at("has-session", "-t", f"={brain_session(station.config_dir)}").returncode != 0
    finally:
        shutil.rmtree(workspace)


@pytest.mark.outside
async def test_the_brains_pane_has_none_of_the_tmux_servers_own_environment(tmp_path: Path) -> None:
    # A server the user started holds their environment, a key among it; the brain is given only what environment() keeps.
    holder = tmux_at("new-session", "-d", "-s", "theirs", "-e", "ANTHROPIC_API_KEY=theirs", "sleep 60")
    assert holder.returncode == 0, holder.stderr
    tmux_at("set-environment", "-g", "ANTHROPIC_API_KEY", "theirs")
    station = Station(tmp_path / "brain", tmp_path, "claude-sonnet-5-5", THROUGH, dict(os.environ))
    workspace = Path(tempfile.mkdtemp(dir="/tmp"))
    try:
        seen = tmp_path / "seen"
        assert await (await in_tmux(spawned_on(SYSTEM), spawned_terminals(SYSTEM), station, PLAN, ["/bin/sh", "-c", f'printf "%s" "${{ANTHROPIC_API_KEY-unset}} $CLAUDE_CONFIG_DIR" > {seen}'], workspace)).exit == 0
        assert seen.read_text() == f"unset {tmp_path / 'brain'}"
    finally:
        tmux_at("kill-session", "-t", "=theirs")
        tmux_at("set-environment", "-gu", "ANTHROPIC_API_KEY")
        shutil.rmtree(workspace)


# How a hands starts a Claude Code of its own, and the pids of what it started: its brain under fritter, and the pane's
# shell, which outlives fritter to write its status and what the pane showed into the brain's socket dir.
BRAIN = """
brain = (await start(SYSTEM, launch, BrainSession(launch.session), lambda _entry: None)).brain
print(brain.shell, brain.pid, _child_of(brain.pid), flush=True)
"""
@pytest.mark.outside
@pytest.mark.parametrize("started", [BRAIN], ids=["brain"])
async def test_a_hands_that_dies_without_stopping_its_claude_code_leaves_nothing_it_started_running(tmp_path: Path, fake_claude: Path, started: str) -> None:
    # hands killed outright: no stop, no cleanup, only the kernel's hangup of the terminal it held.
    # Its temp dir is the test's, so what a dead hands leaves there - the brain's socket dir - goes with the test.
    temp = Path(tempfile.mkdtemp(dir="/tmp"))  # short: the sockets in it are held to the unix socket path limit
    pids: list[int] = []

    def alive(pid: int) -> bool:
        try:
            os.kill(pid, 0)
        except (ProcessLookupError, PermissionError):  # gone, or the pid is now another user's
            return False
        return True

    script = "import asyncio, os, pickle, sys\nfrom hands.brain.session import BrainSession\nfrom hands.brain.process import _child_of, start\nfrom hands.clock import SYSTEM\nasync def main():\n    launch = pickle.load(sys.stdin.buffer)\n"
    script += "".join(f"    {line}\n" for line in started.strip().splitlines()) + "    os._exit(0)\nasyncio.run(main())\n"
    hands = await asyncio.create_subprocess_exec(sys.executable, "-c", script, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env={**os.environ, "TMPDIR": str(temp)})
    try:
        out, err = await asyncio.wait_for(hands.communicate(pickle.dumps(launch(tmp_path))), 30)
        assert hands.returncode == 0, err.decode()
        pids = [int(pid) for pid in out.split()]
        assert pids

        await until(lambda: not any(map(alive, pids)))
    finally:
        # Whatever failed, nothing it started outlives the test: killing a hands that hangs is itself its brain's hangup.
        if hands.returncode is None:
            hands.kill()
            await hands.wait()
        for pid in filter(alive, pids):
            os.kill(pid, signal.SIGKILL)
        shutil.rmtree(temp)


# A loop that ends as the brain starts: asyncio.run cancels every task at once, the launch's included, wherever it is.
# Ended a tick later each time, so one ends in the tick the brain is spawned in, which no step in time is sure to hit;
# then a tenth of a second later each time, so others end past the spawn: in the launch's own stop of what it spawned, or
# in the stop of the brain it started, as the daemon stops the brain it holds.
# Run in a process of its own, since a loop that never closes would take the test run down with it.
SHUT_DOWN = """
import asyncio, contextlib, math, os, pickle, sys
from hands.brain.session import BrainSession
from hands.brain.process import start
from hands.sessions import pseudoterminal

launch = pickle.load(sys.stdin.buffer)
# A close that only a fallback would end, the stop's kill or giving up on the terminal, is a hang here, and so fails,
# where on the real clock it was a close seconds late that only a bound on the time could tell from a loaded machine.
pseudoterminal.STOP_SECONDS = pseudoterminal.DRAIN_SECONDS = math.inf

class Ended(Exception):
    pass

async def run() -> None:
    brain = (await start(SYSTEM, launch, BrainSession(launch.session), lambda _entry: None)).brain
    await brain.stop()

async def ends(ticks: int, seconds: float) -> None:
    asyncio.create_task(run())
    for _ in range(ticks):
        await asyncio.sleep(0)
    await asyncio.sleep(seconds)
    raise Ended

for ticks, seconds in [*((ticks, 0.0) for ticks in range(40)), *((0, tenths / 10) for tenths in range(1, 16))]:
    with contextlib.suppress(Ended):
        asyncio.run(ends(ticks, seconds))
    try:
        os.waitpid(-1, os.WNOHANG)
        sys.exit(f"a fritter was left unreaped when the loop ended {ticks} ticks and {seconds}s into the launch")
    except ChildProcessError:
        pass
    # This loop closed, with nothing it started left unreaped.
    print(ticks, seconds, flush=True)
"""
# One loop is a launch and its close, each in a process of its own: 0.4 s at most at load 50. A loop this long without
# closing is not closing.
LOOP_SECS = 30.0


# The suite's timeout is for a test that hangs; this one's 55 loops each have LOOP_SECS, and the run must outlast them.
@pytest.mark.outside
@pytest.mark.timeout(600)
async def test_a_loop_ended_as_the_brain_starts_closes_and_leaves_nothing_it_started_running(tmp_path: Path, fake_claude: Path) -> None:
    """The daemon's shutdown cancels the brain's launch wherever it is, and must not then wait for ever on what it spawned.

    Python 3.12's asyncio subprocesses did: cancelled before the transport's own task first ran, they waited for an exit
    nothing would deliver."""
    temp = Path(tempfile.mkdtemp(dir="/tmp"))  # short: the sockets in it are held to the unix socket path limit
    hands = await asyncio.create_subprocess_exec(sys.executable, "-c", SHUT_DOWN, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env={**os.environ, "TMPDIR": str(temp)})
    assert hands.stdin is not None and hands.stdout is not None and hands.stderr is not None
    errors = asyncio.ensure_future(hands.stderr.read())
    closed: list[str] = []
    try:
        hands.stdin.write(pickle.dumps(launch(tmp_path)))
        await hands.stdin.drain()
        hands.stdin.close()
        # [LAW:no-ambient-temporal-coupling] a bound on each loop's close, never on the fifty-five of them together.
        while line := await asyncio.wait_for(hands.stdout.readline(), LOOP_SECS):
            closed.append(line.decode().strip())
        await asyncio.wait_for(hands.wait(), LOOP_SECS)
    except TimeoutError:
        hands.kill()
        await hands.wait()
        said = (await errors).decode()[-2000:]
        raise AssertionError(f"a loop ended as the brain started never finished closing: the one after {closed[-1:] or 'none'}\n{said}") from None
    finally:
        if hands.returncode is None:
            hands.kill()
            await hands.wait()
        shutil.rmtree(temp)
    assert hands.returncode == 0, (await errors).decode()[-2000:]
    # The claude each fritter started ends with the terminal its fritter's end hangs up.
    await until(lambda: not running(tmp_path))


@pytest.mark.outside
async def test_a_fritter_that_cannot_be_run_is_refused_with_what_its_terminal_showed(tmp_path: Path, fake_claude: Path, fritter: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    unrunnable = tmp_path / "fritter"
    shutil.copy(fritter, unrunnable)
    unrunnable.chmod(0o644)
    monkeypatch.setattr(wrapper, "PACKAGED", unrunnable)
    with pytest.raises(Unstartable, match=r"(?s)fritter exited \(126\).*[Pp]ermission denied"):
        await launched_brain(SYSTEM, launch(tmp_path), lambda _entry: None)


@pytest.mark.outside
async def test_a_brain_that_never_turns_its_input_on_is_refused_saying_what_it_waited_for_and_left_not_running(
    tmp_path: Path, fake_claude: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("hands.brain.process.START_SECONDS", 1.0)
    started = tmp_path / "started"
    fake_claude.write_text(f"#!/bin/sh\ntouch {started}\necho stuck on a screen\nsleep 30\n")
    # The start's second runs from the moment fritter has started the brain, which it does once its socket is open: on a
    # loaded machine a second can pass before it has, and the refusal would say what came before the brain's input.
    # No terminal of hands' draws the brain's pane, so the refusal says it read none of what the brain drew.
    with pytest.raises(Unstartable, match=r"(?s)had not turned its input on \(.*bracketed paste.*\) after 1s; it showed:\n\(nothing: no terminal of hands' shows the brain's pane\)$"):
        await launched_brain(HeldUntil(started.exists), launch(tmp_path), lambda _entry: None)
    await until(lambda: not running(tmp_path))


@pytest.mark.outside
async def test_a_conversation_the_brain_cannot_come_up_in_is_let_go_so_the_next_start_begins_anew(
    tmp_path: Path, fake_claude: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("hands.brain.process.START_SECONDS", 1.0)
    # As Claude Code does with a transcript it cannot read.
    fake_claude.write_text("#!/bin/sh\necho No conversation found with session ID: c1\n")
    brain = tmp_path / "brain"
    brain.mkdir()
    (brain / "conversation").write_text("c1\n")
    transcript(brain, "c1")
    recorded: list[Entry] = []
    with pytest.raises(Unstartable, match="No conversation found"):
        await launched_brain(SYSTEM, replace(launch(tmp_path), conversation=conversation(brain, SessionId("n1"))), recorded.append)
    [launched] = events(recorded, "brain.launch")
    assert (launched.outcome, launched.facts["conversation"], launched.facts["let_go"]) == ("failed", "resumed", "c1")
    assert conversation(brain, SessionId("n2")) == Fresh(SessionId("n2"), None)


@pytest.mark.outside
def test_a_brain_with_no_login_is_refused_naming_the_command(tmp_path: Path, fake_claude: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert logged_in(spawned_on(SYSTEM), fake_claude, tmp_path / "brain", Direct(), os.environ) == Account("claude.ai", "brain@example.com")
    monkeypatch.setenv("LOGGED_IN", "0")
    with pytest.raises(NotLoggedIn, match="`hands login` gives it one"):
        logged_in(spawned_on(SYSTEM), fake_claude, tmp_path / "brain", Direct(), os.environ)


def logins(home: Path) -> list[tuple[str, dict[str, object]]]:
    """Each `hands login`'s event in the audit log of `home`, as its outcome and its facts."""
    events = (json.loads(line) for line in segment(home / "audit", 0).read_text().splitlines())
    return [(event["outcome"], event["facts"]) for event in events if event["type"] == "WideEvent" and event["event"] == "brain.login"]


@pytest.mark.outside
def test_hands_login_sets_a_new_brain_home_up_with_its_settings_then_claude_codes_first_run_where_the_brain_runs(tmp_path: Path, fake_claude: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("LOGGED_IN", "0")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not the brain's")
    # A hands shim ahead of the real claude would run the first run at this terminal as a session, under fritter.
    shim = tmp_path / "shim" / "claude"
    shim.parent.mkdir()
    shim.write_text(f"#!/bin/sh\n{MARK}\nexit 99\n")
    shim.chmod(0o755)
    monkeypatch.setenv("PATH", f"{shim.parent}:{os.environ['PATH']}")
    home = tmp_path / "home"
    brain_pin = pin(home / "brain", fake_claude)
    assert main_on_fakes(["--home", str(home), "login"], pin=brain_pin, children_on=SpawnedChildren) == 0
    brain = home / "brain"
    assert json.loads((brain / "settings.json").read_text()) == {"syncClaudeAiSkills": False, "syncClaudeAiPlugins": False, "permissions": {"defaultMode": "default"}}
    assert isinstance(configdir.runnable(configdir.read(brain, brain_pin, UNMANAGED)), Runnable)
    # Claude Code's own first run, on the brain's settings sources, in the directory the brain runs in, where its screens,
    # the trust of that directory among them, are answered once at this terminal; its settings there before it started,
    # so that it never syncs the account's skills or plugins; with no credential of this shell's beside it.
    assert json.loads((brain / "login.json").read_text()) == {"argv": ["--setting-sources", "user"], "cwd": str(workdir(brain)), "settings": True, "credentials": []}
    assert capsys.readouterr().out.splitlines()[0] == f"the brain at {brain} is logged in as brain@example.com (claude.ai)"
    assert logins(home) == [("ok", {"asked": "claudeai", "settings_written": True, "first_run": f"no {brain / '.claude.json'}", "account": {"type": "Account", "method": "claude.ai", "holder": "brain@example.com"}})]


@pytest.mark.outside
def test_hands_login_on_a_brain_home_logs_it_in_again_leaving_its_settings_as_they_are(tmp_path: Path, fake_claude: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], brain_pin: pinned.Pin) -> None:
    monkeypatch.setenv("LOGGED_IN", "0")
    brain = tmp_path / "brain"
    said = b'{"permissions": {"allow": ["Bash(lit:*)"], "defaultMode": "acceptEdits"},\n "syncClaudeAiSkills": false, "syncClaudeAiPlugins": false}'
    onboard(brain, said)
    assert main_on_fakes(["--home", str(tmp_path), "login"], pin=brain_pin, children_on=SpawnedChildren) == 0
    assert (brain / "settings.json").read_bytes() == said
    assert json.loads((brain / "login.json").read_text())["argv"] == ["auth", "login", "--claudeai"]
    assert capsys.readouterr().out.splitlines() == [f"the brain at {brain} is logged in as brain@example.com (claude.ai)", "a hands already running started its brain on the login before: restart it to start the brain on this one"]
    assert logins(tmp_path) == [("ok", {"asked": "claudeai", "settings_written": False, "first_run": None, "account": {"type": "Account", "method": "claude.ai", "holder": "brain@example.com"}})]


@pytest.mark.outside
def test_hands_login_on_a_brain_home_claude_code_never_finished_its_first_run_on_runs_it(tmp_path: Path, fake_claude: Path, monkeypatch: pytest.MonkeyPatch, brain_pin: pinned.Pin) -> None:
    monkeypatch.setenv("LOGGED_IN", "0")
    # What `claude auth status` leaves, asked by a `hands run` before any `hands login`: its state, and no onboarding.
    brain = tmp_path / "brain"
    (brain / ".claude.json").write_text("{}")
    assert main_on_fakes(["--home", str(tmp_path), "login"], pin=brain_pin, children_on=SpawnedChildren) == 0
    assert json.loads((brain / "login.json").read_text())["argv"] == ["--setting-sources", "user"]
    assert isinstance(configdir.runnable(configdir.read(brain, brain_pin, UNMANAGED)), Runnable)
    assert logins(tmp_path) == [("ok", {"asked": "claudeai", "settings_written": True, "first_run": f"its onboarding unfinished; {brain.resolve() / 'cwd'} untrusted", "account": {"type": "Account", "method": "claude.ai", "holder": "brain@example.com"}})]


@pytest.mark.outside
def test_hands_login_on_a_brain_home_whose_directory_claude_code_was_never_told_to_trust_runs_its_first_run(tmp_path: Path, fake_claude: Path, monkeypatch: pytest.MonkeyPatch, brain_pin: pinned.Pin) -> None:
    monkeypatch.setenv("LOGGED_IN", "0")
    # Onboarded, then quit at the trust screen: the brain would start on that screen.
    onboard(tmp_path / "brain", trusted=False)
    assert main_on_fakes(["--home", str(tmp_path), "login"], pin=brain_pin, children_on=SpawnedChildren) == 0
    assert json.loads((tmp_path / "brain" / "login.json").read_text())["argv"] == ["--setting-sources", "user"]
    assert logins(tmp_path)[0][1]["first_run"] == f"{(tmp_path / 'brain' / 'cwd').resolve()} untrusted"


@pytest.mark.outside
def test_hands_login_on_a_brain_home_whose_state_claude_code_cannot_have_written_runs_its_first_run(tmp_path: Path, fake_claude: Path, monkeypatch: pytest.MonkeyPatch, brain_pin: pinned.Pin) -> None:
    monkeypatch.setenv("LOGGED_IN", "0")
    onboard(tmp_path / "brain")
    (tmp_path / "brain" / ".claude.json").write_text("[]")
    assert main_on_fakes(["--home", str(tmp_path), "login"], pin=brain_pin, children_on=SpawnedChildren) == 0
    assert json.loads((tmp_path / "brain" / "login.json").read_text())["argv"] == ["--setting-sources", "user"]
    assert str(logins(tmp_path)[0][1]["first_run"]).startswith(f"{tmp_path / 'brain' / '.claude.json'} unreadable: ")


@pytest.mark.outside
def test_hands_login_whose_first_run_was_quit_before_its_last_screen_exits_1_saying_so(tmp_path: Path, fake_claude: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], brain_pin: pinned.Pin) -> None:
    monkeypatch.setenv("LOGGED_IN", "0")
    monkeypatch.setenv("LOGIN_UNANSWERED", "1")
    assert main_on_fakes(["--home", str(tmp_path), "login"], pin=brain_pin, children_on=SpawnedChildren) == 1
    assert capsys.readouterr().err == f"hands login: the brain has not been through Claude Code's first screens (no {tmp_path / 'brain' / '.claude.json'}): `hands login` answers them\n"


def test_hands_login_on_a_brain_whose_settings_would_sync_its_accounts_skills_runs_no_claude_code(tmp_path: Path, fake_claude: Path, capsys: pytest.CaptureFixture[str], brain_pin: pinned.Pin) -> None:
    onboard(tmp_path / "brain", b'{"permissions": {"defaultMode": "default"}}')
    assert main_on_fakes(["--home", str(tmp_path), "login"], pin=brain_pin) == 1
    assert not (tmp_path / "brain" / "login.json").exists()
    assert "its account's syncClaudeAiSkills and syncClaudeAiPlugins" in capsys.readouterr().err


@pytest.mark.outside
def test_hands_login_after_a_first_run_that_failed_runs_it_again(tmp_path: Path, fake_claude: Path, monkeypatch: pytest.MonkeyPatch, brain_pin: pinned.Pin) -> None:
    monkeypatch.setenv("LOGGED_IN", "0")
    monkeypatch.setenv("LOGIN_EXIT", "130")
    assert main_on_fakes(["--home", str(tmp_path), "login"], pin=brain_pin, children_on=SpawnedChildren) == 1
    monkeypatch.delenv("LOGIN_EXIT")
    assert main_on_fakes(["--home", str(tmp_path), "login"], pin=brain_pin, children_on=SpawnedChildren) == 0
    assert json.loads((tmp_path / "brain" / "login.json").read_text())["argv"] == ["--setting-sources", "user"]
    assert [outcome for outcome, _ in logins(tmp_path)] == ["failed", "ok"]


def test_hands_login_on_a_brain_path_that_is_no_directory_exits_1_saying_so(tmp_path: Path, fake_claude: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "brain").write_text("")
    assert main_on_fakes(["--home", str(tmp_path), "login"]) == 1
    assert capsys.readouterr().err.startswith(f"hands login: [Errno 17] File exists: '{tmp_path / 'brain'}'")


@pytest.mark.outside
def test_hands_login_console_logs_a_brain_in_with_an_anthropic_console_key(tmp_path: Path, fake_claude: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], brain_pin: pinned.Pin) -> None:
    monkeypatch.setenv("LOGGED_IN", "0")
    onboard(tmp_path / "brain")
    assert main_on_fakes(["--home", str(tmp_path), "login", "--console"], pin=brain_pin, children_on=SpawnedChildren) == 0
    assert json.loads((tmp_path / "brain" / "login.json").read_text())["argv"] == ["auth", "login", "--console"]
    assert capsys.readouterr().out.splitlines()[0] == f"the brain at {tmp_path / 'brain'} is logged in as brain@example.com (api_key)"
    assert logins(tmp_path) == [("ok", {"asked": "console", "settings_written": False, "first_run": None, "account": {"type": "Account", "method": "api_key", "holder": "brain@example.com"}})]


@pytest.mark.outside
@pytest.mark.parametrize(("method", "account"), [("api_key", Account("api_key", "brain@example.com")), ("oauth_token", Account("oauth_token", None))])
def test_a_brain_on_any_anthropic_login_starts(tmp_path: Path, fake_claude: Path, monkeypatch: pytest.MonkeyPatch, method: str, account: Account) -> None:
    monkeypatch.setenv("AUTH_METHOD", method)
    assert logged_in(spawned_on(SYSTEM), fake_claude, tmp_path / "brain", Direct(), os.environ) == account


@pytest.mark.outside
def test_hands_login_that_leaves_the_brain_on_another_login_than_asked_exits_1_naming_both(tmp_path: Path, fake_claude: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], brain_pin: pinned.Pin) -> None:
    monkeypatch.setenv("LOGGED_IN", "0")
    # A token its settings.json sets ahead of the plan `claude auth login` made.
    monkeypatch.setenv("AUTH_METHOD", "oauth_token")
    onboard(tmp_path / "brain")
    assert main_on_fakes(["--home", str(tmp_path), "login"], pin=brain_pin, children_on=SpawnedChildren) == 1
    assert capsys.readouterr().err == "hands login: the brain holds a token (oauth_token), not the claude.ai login asked for\n"
    assert [(outcome, facts["asked"]) for outcome, facts in logins(tmp_path)] == [("failed", "claudeai")]


@pytest.mark.outside
def test_hands_login_on_a_brain_whose_settings_set_a_key_claude_code_never_asked_about_runs_its_first_run(tmp_path: Path, fake_claude: Path, monkeypatch: pytest.MonkeyPatch, brain_pin: pinned.Pin) -> None:
    monkeypatch.setenv("LOGGED_IN", "0")
    monkeypatch.setenv("AUTH_METHOD", "api_key")
    brain = tmp_path / "brain"
    onboard(brain, b'{"syncClaudeAiSkills": false, "syncClaudeAiPlugins": false, "env": {"ANTHROPIC_API_KEY": "sk-ant-api03-0123456789abcdefghijklmn"}}')
    # The brain would start on Claude Code's screen asking whether to use the key, with nobody at its keyboard.
    assert configdir.unanswered(configdir.read(brain, brain_pin, UNMANAGED)) == (f"the API key {brain / 'settings.json'} sets unanswered",)
    assert main_on_fakes(["--home", str(tmp_path), "login", "--console"], pin=brain_pin, children_on=SpawnedChildren) == 0
    assert json.loads((brain / "login.json").read_text())["argv"] == ["--setting-sources", "user"]
    assert configdir.unanswered(configdir.read(brain, brain_pin, UNMANAGED)) == ()


@pytest.mark.outside
def test_a_brain_reaching_claude_through_a_cloud_provider_is_refused_naming_it(tmp_path: Path, fake_claude: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("API_PROVIDER", "bedrock")
    with pytest.raises(NotLoggedIn, match="through bedrock, not the Anthropic API hands' proxy forwards to"):
        logged_in(spawned_on(SYSTEM), fake_claude, tmp_path / "brain", Direct(), os.environ)


@pytest.mark.outside
@pytest.mark.parametrize(("onboarded", "said"), [(False, "the brain's first run of Claude Code exited 3"), (True, "`claude auth login` for the brain exited 3")], ids=["first", "again"])
def test_hands_login_that_claude_code_fails_exits_1_saying_so(tmp_path: Path, fake_claude: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], onboarded: bool, said: str, brain_pin: pinned.Pin) -> None:
    monkeypatch.setenv("LOGIN_EXIT", "3")
    if onboarded:
        onboard(tmp_path / "brain")
    assert main_on_fakes(["--home", str(tmp_path), "login"], pin=brain_pin, children_on=SpawnedChildren) == 1
    assert capsys.readouterr().err == f"hands login: {said}\n"
    assert logins(tmp_path) == [("failed", {"asked": "claudeai", "settings_written": not onboarded})]
    # The command fails saying why, in the words it said it.
    [command] = [event for event in map(json.loads, segment(tmp_path / "audit", 0).read_text().splitlines()) if event.get("event") == "hands.command"]
    assert command["error"] == f"exited 1: {said}"


def test_the_brain_config_is_one_line_of_json_naming_only_hands() -> None:
    server = McpServer(url="http://127.0.0.1:9/mcp", token="t", runner=None)  # pyright: ignore[reportArgumentType]
    assert json.loads(server.config()) == {"mcpServers": {"hands": {"type": "http", "url": "http://127.0.0.1:9/mcp", "headers": {"Authorization": "Bearer t"}}}}


async def test_the_summariser_under_the_brain_asks_the_turn_as_a_side_question_within_its_time_and_says_a_failed_one() -> None:
    asked: list[tuple[str, Within]] = []

    async def ask(question: str, within: Within) -> str:
        asked.append((question, within))
        if "fail" in question:
            raise AsideFailed(Unanswered.TIMED_OUT, "no answer by its deadline")
        return "  The tests ran. "

    summarise = aside(ask, "Sum it up.", 0.1)
    assert await summarise("the tests ran") == "The tests ran."
    # The summary's own time is the side question's deadline, over the ones asked before it and its answer alike.
    assert asked == [("Sum it up.\n\nthe tests ran", Deadline(0.1))]
    with pytest.raises(SummaryFailed, match="no answer by its deadline"):
        await summarise("fail")


@pytest.mark.outside
async def test_the_run_starts_the_brain_beside_hands_mcp_server(tmp_path: Path, fake_claude: Path, errors: list[str]) -> None:
    recorded: list[Entry] = []
    wire = Wire(SYSTEM, lambda _observed: None)
    store = SummaryStore(Summaries(tmp_path / "summaries.db"))
    refocus = Refocus(new_sessions(clock=SYSTEM, record=recorded.append), Home(tmp_path), recorded.append)

    claude = VoiceConfig(llm=ClaudeCodeBackend(model="claude-sonnet-5-5", config_dir=tmp_path / "brain", account=Account("claude.ai", "brain@example.com"), brain=Runnable(PinnedClaude(faked(tmp_path), pinned.PIN.version), None)), voice=voicechoice.DEFAULT)
    async with mind(SYSTEM, claude, [tool(echo)], BrainDoor({}, (), Home(tmp_path / "hands"), lambda: None, Switches(Player(lambda _entry: None))), lambda: "", unread, lambda: "screen", lambda: "shortcut", refocus, THROUGH, wire, store, tmp_path / "audit", "hands", recorded.append, os.environ, never_barged_in, Attention) as minded:
        assert isinstance(minded.llm, BrainStage)
        assert [watch.name for watch in minded.watches] == ["the brain", "the brain's turns", "the brain's context"]
        # The brain is behind the proxy, so it is given its usage read off the wire.
        assert list(minded.llm._tools) == ["mcp__hands__echo", "mcp__hands__context_usage"]  # pyright: ignore[reportPrivateUsage]
        [launched] = events(recorded, "brain.launch")
        assert (launched.facts["cwd"], launched.facts["account"]) == (tmp_path / "brain" / "cwd", Account("claude.ai", "brain@example.com"))
        # The stage speaks from the wire while the brain runs, so a second one cannot join it.
        with pytest.raises(RuntimeError, match="joined the wire"), wire.joined(minded.llm):
            pass
    [ran], [shutdown] = events(recorded, "brain.run"), events(recorded, "brain.shutdown")
    assert (ran.outcome, shutdown.outcome, shutdown.parent_id) == ("ok", "ok", launched.span_id)
    # Gone with the brain: the wire forwards everything again.
    with wire.joined(minded.llm):
        pass
    # The next run's brain takes the conversation up again, while Claude Code keeps its transcript.
    transcript(tmp_path / "brain", str(launched.facts["session"]))
    async with mind(SYSTEM, claude, [tool(echo)], BrainDoor({}, (), Home(tmp_path / "hands"), lambda: None, Switches(Player(lambda _entry: None))), lambda: "", unread, lambda: "screen", lambda: "shortcut", refocus, THROUGH, wire, store, tmp_path / "audit", "hands", recorded.append, os.environ, never_barged_in, Attention) as minded:
        # Its usage is heard under the session it resumed, not one begun for it.
        wire.observe(Sent("x", SessionId(str(launched.facts["session"])), MainTurn(None), None, {}))
        # A request offering no tools at all is one without hands', and says so.
        assert taken(errors) == ["the brain's turn went to the model without hands' tools: it did not connect to hands' MCP server (())"]
        wire.observe(Heard("x", MessageStarted("msg_x", "claude-sonnet-5", {"input_tokens": 7, "output_tokens": 1})))
        assert isinstance(minded.llm, BrainStage)
        reported = await minded.llm._tools["mcp__hands__context_usage"].tool.body()  # pyright: ignore[reportPrivateUsage]
        assert result_of(reported)["in_context_tokens"] == 8
    [_, again] = events(recorded, "brain.launch")
    assert (again.facts["session"], again.facts["conversation"]) == (launched.facts["session"], "resumed")


@pytest.mark.outside
async def test_the_brain_is_told_the_personality_the_run_was_configured_with(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    recorded: list[Entry] = []
    store = SummaryStore(Summaries(tmp_path / "summaries.db"))
    refocus = Refocus(new_sessions(clock=SYSTEM, record=recorded.append), Home(tmp_path), recorded.append)

    def minding(llm: ClaudeCodeBackend):
        return mind(SYSTEM, VoiceConfig(llm=llm, voice=voicechoice.DEFAULT, personality="Dry and wry."), [], BrainDoor({}, (), Home(tmp_path / "hands"), lambda: None, Switches(Player(lambda _entry: None))), lambda: "", unread, lambda: "screen", lambda: "shortcut", refocus, THROUGH, Wire(SYSTEM, lambda _observed: None), store, tmp_path / "audit", "hands", recorded.append, os.environ, never_barged_in, Attention)

    launched: list[Launch] = []

    async def starting(_clock: object, launch: Launch, _session: object, _record: object) -> BrainUp:
        launched.append(launch)
        raise Unstartable("seen")

    monkeypatch.setattr(run, "start_brain", starting)
    with pytest.raises(CannotStart, match="^seen$"):
        async with minding(ClaudeCodeBackend(model="claude-sonnet-5-5", config_dir=tmp_path / "brain", account=Account("claude.ai", "brain@example.com"), brain=Runnable(PinnedClaude(faked(tmp_path), pinned.PIN.version), None))):
            pass
    [launch] = launched
    assert "\n\nDry and wry.\n\n" in launch.instruction


@pytest.mark.outside
async def test_a_brain_that_cannot_start_refuses_the_run_saying_why(tmp_path: Path) -> None:
    recorded: list[Entry] = []
    store = SummaryStore(Summaries(tmp_path / "summaries.db"))
    refocus = Refocus(new_sessions(clock=SYSTEM, record=recorded.append), Home(tmp_path), recorded.append)

    claude = VoiceConfig(llm=ClaudeCodeBackend(model="claude-sonnet-5-5", config_dir=tmp_path / "brain", account=Account("claude.ai", "brain@example.com"), brain=Runnable(PinnedClaude(faked(tmp_path), pinned.PIN.version), None)), voice=voicechoice.DEFAULT)
    # A PATH with no tmux: the pinned claude is the start's preflight's to refuse, before any launch (tests/test_preflight.py).
    with pytest.raises(CannotStart, match="^no tmux is on the PATH to run the brain in$"):
        async with mind(SYSTEM, claude, [], BrainDoor({}, (), Home(tmp_path / "hands"), lambda: None, Switches(Player(lambda _entry: None))), lambda: "", unread, lambda: "screen", lambda: "shortcut", refocus, THROUGH, Wire(SYSTEM, lambda _observed: None), store, tmp_path / "audit", "hands", recorded.append, {"PATH": str(tmp_path)}, never_barged_in, Attention):
            pass
    # The launch that failed is one event, saying why; no brain ran, so there is no run.
    [launched] = events(recorded, "brain.launch")
    assert launched.outcome == "failed" and launched.error == "Unstartable: no tmux is on the PATH to run the brain in"
    assert launched.facts["account"] == Account("claude.ai", "brain@example.com") and "pid" not in launched.facts
    assert events(recorded, "brain.run") == []


@pytest.mark.outside
async def test_a_hands_built_without_its_fritter_refuses_the_run_naming_the_rebuild(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    recorded: list[Entry] = []
    store = SummaryStore(Summaries(tmp_path / "summaries.db"))
    refocus = Refocus(new_sessions(clock=SYSTEM, record=recorded.append), Home(tmp_path), recorded.append)
    missing = tmp_path / "package" / "bin" / "fritter"
    monkeypatch.setattr(wrapper, "PACKAGED", missing)

    claude = VoiceConfig(llm=ClaudeCodeBackend(model="claude-sonnet-5-5", config_dir=tmp_path / "brain", account=Account("claude.ai", "brain@example.com"), brain=Runnable(PinnedClaude(faked(tmp_path), pinned.PIN.version), None)), voice=voicechoice.DEFAULT)
    # The words `hands install-fritter` refuses the same hands with.
    refused = f"hands' package carries no fritter at {missing}: install hands again, or in a checkout, `uv sync --reinstall-package hands`"
    with pytest.raises(CannotStart, match=f"^{re.escape(refused)}$"):
        async with mind(SYSTEM, claude, [], BrainDoor({}, (), Home(tmp_path / "hands"), lambda: None, Switches(Player(lambda _entry: None))), lambda: "", unread, lambda: "screen", lambda: "shortcut", refocus, THROUGH, Wire(SYSTEM, lambda _observed: None), store, tmp_path / "audit", "hands", recorded.append, dict(os.environ), never_barged_in, Attention):
            pass
    [launched] = events(recorded, "brain.launch")
    assert launched.outcome == "failed" and launched.error == f"Unstartable: {refused}"
    assert launched.facts["account"] == Account("claude.ai", "brain@example.com") and "fritter" not in launched.facts and "pid" not in launched.facts
    assert events(recorded, "brain.run") == []


def test_the_brain_is_posted_no_hook_that_says_a_tool_ran() -> None:
    """What a withdrawn brain dialog means rests on this: the brain's model hears a tool run only from these hooks, so a
    dialog it lets go is one Claude Code went on past unanswered, never one whose tool ran (`refused`). A hook added
    here is a decision about that."""
    assert {"PostToolUse", "PostToolUseFailure"}.isdisjoint(BRAIN_HOOKS)


@pytest.mark.outside
@pytest.mark.parametrize("asking", ["ask and wait", "ask twice and wait"], ids=["one dialog held", "two dialogs stacked"])
async def test_a_turn_stopped_while_its_dialogs_are_held_refuses_each_with_interrupt_ends_stopped_and_holds_none(tmp_path: Path, fake_claude: Path, asking: str) -> None:
    recorded: list[Entry] = []
    held: list[Asked] = []
    count = 2 if asking == "ask twice and wait" else 1
    brain = await launched_brain(SYSTEM, launch(tmp_path), recorded.append)
    try:
        turn = asyncio.ensure_future(brain.ask(asking, held.append))
        await until(lambda: len(held) == count)
        assert brain.interrupt(brain.answering()) is True
        assert await asyncio.wait_for(turn, 10) == BrainStopped()
        await until(lambda: [line for line in typed(tmp_path) if line[0] == "permission"] == [["permission", "deny", STOPPED, True]] * count)
        assert dialogs(brain) == ()
        assert [await asked.decided() for asked in held] == [DenyAndInterrupt(STOPPED)] * count
        # A yes after the stop answers nothing.
        held[0].settle(Allow())
        assert await held[0].decided() == DenyAndInterrupt(STOPPED)
    finally:
        await brain.stop()
    assert permissions(recorded) == [("p1", "Write", DenyAndInterrupt(STOPPED))] * count


@pytest.mark.outside
async def test_the_turn_typed_after_a_clear_of_what_was_left_running_is_asked_its_permissions(tmp_path: Path, fake_claude: Path) -> None:
    """The clear's refusal lasts until a prompt starts new work, and the next turn's own prompt is that: its dialog is
    held and put to the user, never refused as the work the clear stopped."""
    held: list[Asked] = []

    def allowed(asked: Asked) -> None:
        held.append(asked)
        asked.settle(Allow())

    brain = await launched_brain(Sleeping(typings_answered(tmp_path)), launch(tmp_path), lambda _entry: None)
    try:
        with pytest.raises(Untaken):
            await brain.ask("garbled", unasked)
        assert await asyncio.wait_for(brain.ask("write", allowed), 10) == BrainAnswered("p2", None)
    finally:
        await brain.stop()
    assert len(held) == 1
    assert ["permission", "allow", "", False] in typed(tmp_path)


@pytest.mark.outside
async def test_a_turn_asked_while_claude_code_still_runs_what_a_stop_did_not_stop_is_never_typed_into_it(tmp_path: Path, fake_claude: Path) -> None:
    stopping = asyncio.Event()

    async def sleep(seconds: float) -> None:
        await (stopping.wait() if seconds == INTERRUPT_SECONDS else asyncio.sleep(seconds))

    brain = await launched_brain(Sleeping(sleep), launch(tmp_path), lambda _entry: None)
    try:
        asking = asyncio.ensure_future(brain.ask("stuck", unasked))
        await until(lambda: [line[0] for line in typed(tmp_path)] == ["prompt"])
        assert brain.interrupt(brain.answering()) is True
        await until(lambda: [line[0] for line in typed(tmp_path)] == ["prompt", "escape"])
        stopping.set()
        with pytest.raises(StopUnrecorded):
            await asyncio.wait_for(asking, 10)
        stopping.clear()
        # The next turn clears what still runs first, and waits for the clear to take: it never does, so nothing is typed.
        following = asyncio.ensure_future(brain.ask("write", unasked))
        await until(lambda: [line[0] for line in typed(tmp_path)] == ["prompt", "escape", "ctrl_c", "escape"])
        stopping.set()
        with pytest.raises(StopUnrecorded, match="did not stop what hands pressed Escape for"):
            await asyncio.wait_for(following, 10)
    finally:
        await brain.stop()
    assert [line[0] for line in typed(tmp_path)].count("prompt") == 1


@pytest.mark.outside
async def test_a_brain_that_exits_while_a_stop_waits_ends_the_turn_gone_not_unrecorded_after_the_bound(tmp_path: Path, fake_claude: Path) -> None:
    bounded = asyncio.Event()

    async def sleep(seconds: float) -> None:
        # The stop's bound never passes: only the brain's exit ends its wait.
        if seconds == INTERRUPT_SECONDS:
            bounded.set()
            await asyncio.Event().wait()
        await asyncio.sleep(seconds)

    brain = await launched_brain(Sleeping(sleep), launch(tmp_path), lambda _entry: None)
    try:
        asking = asyncio.ensure_future(brain.ask("stuck", unasked))
        await until(lambda: [line[0] for line in typed(tmp_path)] == ["prompt"])
        assert brain.interrupt(brain.answering()) is True
        # Killed once the stop waits out its bound, its Escape answered: a key the fritter dies before answering is
        # refused, and fails the turn as what broke it.
        await asyncio.wait_for(bounded.wait(), 10)
        os.kill(brain.pid, signal.SIGKILL)
        with pytest.raises(BrainGone):
            await asyncio.wait_for(asking, 10)
    finally:
        await brain.stop()


class Sleeping(SystemClock):
    """The machine's clock, but its sleeps pass as `sleep` says: a test holds a bound open until what it waits on is
    done, and lets every other sleep run its real time."""

    def __init__(self, sleep: Callable[[float], Awaitable[None]]) -> None:
        self._sleeping = sleep

    def sleep(self, seconds: float) -> asyncio.Future[None]:
        return asyncio.ensure_future(self._sleeping(seconds))


class HeldUntil(SystemClock):
    """The machine's clock, held at the time it was first read until `ready`, and running on from there after: a deadline
    set at that first read comes due as long after what a test waits on has happened, however long that takes."""

    def __init__(self, ready: Callable[[], bool]) -> None:
        self._ready = ready
        self._held: float | None = None
        self._released: float | None = None

    def now(self) -> float:
        now = super().now()
        if self._held is None:
            self._held = now
        if self._released is None and self._ready():
            self._released = now
        return self._held if self._released is None else self._held + (now - self._released)


def taking(take: Callable[[float], Awaitable[None]]) -> Sleeping:
    """The machine's clock, but the brain's bounds, a typing's take and a stop's end, pass as `take` says: every other
    sleep, a look's or a spacing's, runs its real time."""

    async def sleep(seconds: float) -> None:
        await (take(seconds) if seconds in (TAKE_SECONDS, INTERRUPT_SECONDS) else asyncio.sleep(seconds))

    return Sleeping(sleep)


@pytest.mark.outside
async def test_a_clear_at_the_brains_keyboard_moves_it_and_the_next_start_resumes_the_conversation_it_moved_to(tmp_path: Path, fake_claude: Path, fritter: Path) -> None:
    recorded: list[Entry] = []
    brain = await launched_brain(SYSTEM, launch(tmp_path), recorded.append)
    try:
        assert await brain.ask("one", unasked) == BrainAnswered("p1", None)
        # Typed by whoever is at the brain's keyboard: hands types every turn of its own behind a space.
        assert tmux_at("send-keys", "-t", f"={brain_session(tmp_path / 'brain')}:", "/clear", "Enter").returncode == 0
        await until(lambda: len(events(recorded, "brain.session")) == 2)
        assert await brain.ask("two", unasked) == BrainAnswered("p2", None)
    finally:
        await brain.stop()
    started, cleared = events(recorded, "brain.session")
    assert started.facts == {"left": "b1", "entered": "b1", "source": "startup"}
    entered = cleared.facts["entered"]
    assert (cleared.outcome, cleared.facts) == ("ok", {"left": "b1", "entered": entered, "source": "clear"}) and entered != "b1"
    # The next hands to start the brain resumes the conversation it moved to, and its start says it entered it.
    resumed = conversation(tmp_path / "brain", SessionId("n1"))
    assert resumed == Resumed(SessionId(str(entered)))
    again: list[Entry] = []
    brain = await launched_brain(SYSTEM, replace(launch(tmp_path), conversation=resumed), again.append)
    await brain.stop()
    [restarted] = events(again, "brain.session")
    assert restarted.facts == {"left": entered, "entered": entered, "source": "resume"}


@pytest.mark.outside
async def test_a_launch_whose_claude_code_posts_no_start_fails_naming_it(tmp_path: Path, fake_claude: Path, fritter: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # A start hands never hears is a brain whose conversation hands does not know it is in.
    monkeypatch.setattr("hands.brain.process.START_SECONDS", 1.0)
    monkeypatch.setenv("FAILING_HOOK", "SessionStart")
    recorded: list[Entry] = []
    with pytest.raises(Unstartable, match="posted no start of its session after 1s"):
        await launched_brain(SYSTEM, launch(tmp_path), recorded.append)
    [launched] = events(recorded, "brain.launch")
    assert launched.outcome == "failed" and "let_go" in launched.facts
    await until(lambda: not running(tmp_path))


@pytest.mark.outside
async def test_a_launch_whose_conversation_cannot_be_held_fails_naming_it(tmp_path: Path, fake_claude: Path, fritter: Path, monkeypatch: pytest.MonkeyPatch, errors: list[str]) -> None:
    # The next start would resume a conversation other than the one the brain came up in.
    def unwritable(config_dir: Path, session: SessionId) -> None:
        raise OSError(30, "Read-only file system", str(process.held(config_dir)))

    monkeypatch.setattr(process, "hold", unwritable)
    recorded: list[Entry] = []
    with pytest.raises(Unstartable, match="the brain's conversation b1 could not be held"):
        await launched_brain(SYSTEM, launch(tmp_path), recorded.append)
    [moved] = events(recorded, "brain.session")
    assert moved.outcome == "failed"
    [adrift] = taken(errors)
    assert adrift.startswith("the brain is adrift: the brain's conversation b1 could not be held")
    await until(lambda: not running(tmp_path))
