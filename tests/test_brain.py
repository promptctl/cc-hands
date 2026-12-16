"""The brain: hands' tools over MCP as a Claude Code client reaches them, the brain's process as hands drives it, and the
side questions hands asks of a Claude Code of their own."""

import asyncio
import fcntl
import json
import math
import os
import pickle
import plistlib
import re
import shutil
import signal
import stat
import struct
import subprocess
import sys
import tempfile
import termios
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping, Sequence
from contextlib import AsyncExitStack, asynccontextmanager, suppress
from dataclasses import dataclass, replace
from pathlib import Path
from typing import cast, override

import pytest
import turns
from brains import dialogs, permissions, unasked
from conftest import (
    PATIENCE_SECS,
    events,
    faked,
    onboard,
    patiently,
    pin,
    spawned_brain,
    spawned_on,
    spawned_terminals,
    taken,
    unread,
)
from doorbell import Doorbell, Watch
from fakeparties import main_on_fakes
from fixtures.fakemachine import UNMANAGED, managed
from fixtures.sessionregistry import new_sessions
from loguru import logger
from posts import client_without_timeouts
from tmuxevents import session_gone, tmux_at, tmux_events
from turns import RECORDINGS, prompts, stops

from hands.brain import configdir, lifeline, mcp, pane, pinned, process
from hands.brain.asides import AsideFailed, Deadline, Unanswered, Within
from hands.brain.configdir import Unstartable
from hands.brain.fork import Turn, fork
from hands.brain.handover import Carried
from hands.brain.mcp import TOOL_USE_ID, CallSpans, McpServer, Request, Unanswerable, parse, serve_mcp
from hands.brain.process import (
    BROKEN,
    INTERRUPT_SECONDS,
    KEYBINDINGS,
    NOBODY,
    REQUEST_CLASS,
    SLIM,
    STOPPED,
    SUBMIT,
    TAKE_SECONDS,
    UNANSWERED,
    Asked,
    Brain,
    BrainAnswered,
    BrainEnded,
    BrainEnding,
    BrainGone,
    BrainStopped,
    BrainUp,
    Fresh,
    FritterEnded,
    HungUp,
    InTmux,
    KilledByHands,
    Launch,
    NeverRan,
    NotLoggedIn,
    Resumed,
    Station,
    StoppedByHands,
    StopUnrecorded,
    Untaken,
    _child_of,
    brain_session,
    command,
    conversation,
    entrypoint,
    environment,
    in_tmux,
    logged_in,
    workdir,
)
from hands.brain.session import BrainSession
from hands.brain.stage import BrainStage
from hands.clock import SYSTEM, Clock, SystemClock, Timeout
from hands.core import loopback
from hands.core.attention import Attention
from hands.core.effects import Allow, Deny, Effect, Summarise
from hands.core.permissions import heard
from hands.core.playback import InterruptedReadings
from hands.core.session import DenyAndInterrupt, Permission, PinnedClaude, Runnable, SessionId, pasted
from hands.core.stopfailure import LoginExpired, StopFailed
from hands.core.wire import (
    Direct,
    Exchanged,
    Fork,
    Heard,
    Kind,
    MainTurn,
    Message,
    MessageStarted,
    Reached,
    Sent,
    ThroughProxy,
    Written,
)
from hands.core.wire import Text as Said
from hands.daemon.run import mind
from hands.daemon.starting import CannotStart
from hands.sessions import wrapper
from hands.sessions.audit import Entry, Record, encoded, segment
from hands.sessions.autoupdater import UPDATER_OFF
from hands.sessions.child import SpawnedChildren
from hands.sessions.files import Unread
from hands.sessions.home import Home
from hands.sessions.hookconfig import BRAIN_HOOK_MARGIN_SECONDS, BRAIN_HOOKS, PERMISSION_HOOK_TIMEOUT_SECONDS, relayed
from hands.sessions.kernel import KERNEL
from hands.sessions.payload import Payload, Rejected
from hands.sessions.processes import Processes
from hands.sessions.proxy import Wire
from hands.sessions.proxyenv import ROUTING, restored
from hands.sessions.pseudoterminal import STOP_SECONDS, Pseudoterminals
from hands.sessions.startsession import SESSION_GIVEN
from hands.sessions.summaries import Summaries
from hands.sessions.terminals import Terminals
from hands.sessions.tmux import found_in, says_no_server
from hands.sessions.waitstatus import Exited, Signalled
from hands.sessions.wide import Fact, WideEvent, begun, here, root, unit, within
from hands.sessions.wrapper import MARK
from hands.virtualclock import VirtualClock
from hands.voice import voicechoice
from hands.voice.backends import Account, ClaudeCodeBackend
from hands.voice.braindoor import BrainDoor
from hands.voice.modelswitch import Switches
from hands.voice.pipeline import VoiceConfig
from hands.voice.player import Player
from hands.voice.refocus import Refocus
from hands.voice.summaries import SummaryStore
from hands.voice.summary import SummaryFailed, aside
from hands.voice.tool import After, Answer, Called, Result, Tool, result_of, tool


def real_tmux(terminal: Mapping[str, str]) -> Terminals:
    """The user's tmux servers, through the tmux a `tmux` run in `terminal` runs, as the root binds them."""
    return found_in(spawned_on(SYSTEM), terminal)


# [LAW:no-silent-failure] an error hands logs that a test does not take fails it (`errors`).
pytestmark = pytest.mark.usefixtures("errors")


def never_barged_in() -> asyncio.Future[InterruptedReadings]:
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
    async with (
        client_without_timeouts() as client,
        client.post(server.url, json=message, headers={"Authorization": f"Bearer {server.token}"}) as reply,
    ):
        return reply.status, (await reply.json() if reply.status == 200 else None)


def ran(recorded: Sequence[Entry]) -> list[tuple[str, str, Mapping[str, Fact]]]:
    return [(entry.event, entry.outcome, entry.facts) for entry in recorded if isinstance(entry, WideEvent)]


def test_a_posted_body_is_parsed_once_into_the_message_it_is() -> None:
    assert parse(
        b'{"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "echo", "_meta": {"k": 1}}}'
    ) == Request(3, "tools/call", Payload({"name": "echo", "_meta": {"k": 1}}), Payload({"k": 1}))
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
    assert refused(b'{"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": "echo"}') == (
        -32602,
        6,
        "tools/call",
    )
    assert refused(b'{"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"_meta": "toolu_1"}}') == (
        -32602,
        7,
        "tools/call",
    )


@pytest.mark.outside
async def test_a_client_opens_lists_and_calls_the_tools_and_each_request_is_one_event() -> None:
    recorded: list[Entry] = []
    server = await serve_mcp(SYSTEM, [tool(echo)], recorded.append, CallSpans())
    try:
        status, opened = await rpc(
            server,
            {
                "jsonrpc": "2.0",
                "id": 0,
                "method": "initialize",
                "params": {"protocolVersion": "2025-06-18", "clientInfo": {"name": "claude-code"}},
            },
        )
        assert status == 200
        assert opened == {
            "jsonrpc": "2.0",
            "id": 0,
            "result": {
                "protocolVersion": "2025-06-18",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "hands", "version": "0"},
            },
        }
        assert (await rpc(server, {"jsonrpc": "2.0", "method": "notifications/initialized"}))[0] == 202
        _, listed = await rpc(server, {"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        assert listed == {
            "jsonrpc": "2.0",
            "id": 1,
            "result": {
                "tools": [
                    {
                        "name": "echo",
                        "description": "Say it back.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "text": {"type": "string", "description": "What to say."},
                                "times": {"type": "integer", "description": "How many times."},
                            },
                            "required": ["text"],
                        },
                    }
                ]
            },
        }
        _, called = await rpc(
            server,
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "echo", "arguments": {"text": "hi", "times": 2}},
            },
        )
        assert called == {
            "jsonrpc": "2.0",
            "id": 2,
            "result": {"content": [{"type": "text", "text": '{"said": "hi hi"}'}], "isError": False},
        }
        assert ran(recorded) == [
            (
                "mcp.request",
                "ok",
                {
                    "method": "initialize",
                    "client": "claude-code",
                    "client_version": None,
                    "asked": "2025-06-18",
                    "protocol": "2025-06-18",
                },
            ),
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
            _, opened = await rpc(
                server, {"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {"protocolVersion": asked}}
            )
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
async def test_a_call_answered_with_an_effect_after_is_answered_before_the_effect_runs_and_the_effect_is_its_own_event_in_the_calls_trace(
    errors: list[str],
) -> None:
    """Keeping a model restarts hands, so the answer reaches the client first: the effect is held at a gate the test opens
    only once the client holds the answer."""
    recorded: list[Entry] = []
    ended = asyncio.Event()

    def record(entry: Entry) -> None:
        recorded.append(entry)
        if isinstance(entry, WideEvent) and entry.event == "tool.after":
            ended.set()

    for effect, outcome in (
        (Gated(asyncio.Event()), "ok"),
        (Gated(asyncio.Event(), "the file was saved by hand since"), "failed"),
    ):
        ended.clear()
        recorded.clear()
        spans = CallSpans()
        with unit("voice.turn", record, begun(SYSTEM)):
            call = within(SYSTEM, here())
        spans.opened("toolu_1", call)
        server = await serve_mcp(SYSTEM, [switching(effect)], record, spans)
        try:
            # An effect run before the answer is written would hold the answer at the gate, and this would never return.
            _, called = await rpc(
                server,
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {"name": "switch", "_meta": {TOOL_USE_ID: "toolu_1"}},
                },
            )
            assert called == {
                "jsonrpc": "2.0",
                "id": 1,
                "result": {
                    "content": [{"type": "text", "text": '{"switching_to": "claude-opus-5-5"}'}],
                    "isError": False,
                },
            }
            assert not effect.ran
            assert not ended.is_set()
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
async def test_a_call_the_tool_cannot_answer_is_told_to_the_model_and_one_the_server_cannot_is_an_error(
    errors: list[str],
) -> None:
    recorded: list[Entry] = []
    server = await serve_mcp(SYSTEM, [tool(echo), tool(broken)], recorded.append, CallSpans())
    try:
        _, wrong = await rpc(
            server,
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "echo", "arguments": {"words": "hi"}},
            },
        )
        refusal = "echo was called with the wrong arguments: missing a required argument: 'text'"
        # A refusal is a result, as Claude Code hands it to the model unwrapped; its event is what ends failed.
        assert wrong == {
            "jsonrpc": "2.0",
            "id": 1,
            "result": {"content": [{"type": "text", "text": json.dumps({"error": refusal})}], "isError": False},
        }
        _, failed = await rpc(server, {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "broken"}})
        assert failed == {
            "jsonrpc": "2.0",
            "id": 2,
            "result": {
                "content": [{"type": "text", "text": "broken failed: RuntimeError: the transcript went away"}],
                "isError": True,
            },
        }
        # What the tool raised ends where the model is told, so it is said there, on the terminal, once.
        assert taken(errors) == ["broken failed: RuntimeError: the transcript went away"]
        _, unknown = await rpc(
            server, {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "resume"}}
        )
        assert unknown == {
            "jsonrpc": "2.0",
            "id": 3,
            "error": {"code": -32602, "message": "no tool resume taking arguments None"},
        }
        _, unshaped = await rpc(
            server,
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "echo", "arguments": '{"text": "hi"}'},
            },
        )
        assert unshaped == {
            "jsonrpc": "2.0",
            "id": 4,
            "error": {"code": -32602, "message": """no tool echo taking arguments '{"text": "hi"}'"""},
        }
        _, unasked = await rpc(server, {"jsonrpc": "2.0", "id": 5, "method": "resources/list"})
        assert unasked == {"jsonrpc": "2.0", "id": 5, "error": {"code": -32601, "message": "no method resources/list"}}
        # Claude Code asks it of every server it opens: the known no is no failure.
        _, discovered = await rpc(server, {"jsonrpc": "2.0", "id": 6, "method": "server/discover"})
        assert discovered == {
            "jsonrpc": "2.0",
            "id": 6,
            "error": {"code": -32601, "message": "no method server/discover"},
        }
        async with (
            client_without_timeouts() as client,
            client.post(server.url, data=b"{not json", headers={"Authorization": f"Bearer {server.token}"}) as garbled,
        ):
            assert (await garbled.json())["error"]["code"] == -32700
        # A request JSON-RPC takes no id of is answered refused, never left waiting on a 202, and so is what is no message.
        _, nameless = await rpc(server, {"jsonrpc": "2.0", "id": None, "method": "tools/list"})
        assert nameless == {
            "jsonrpc": "2.0",
            "id": None,
            "error": {"code": -32600, "message": "a request's id is a string or an integer, never null"},
        }
        # JSON's true is no integer, though Python's int pattern would take it: the tool is never run.
        _, boolean = await rpc(
            server,
            {
                "jsonrpc": "2.0",
                "id": True,
                "method": "tools/call",
                "params": {"name": "echo", "arguments": {"text": "hi"}},
            },
        )
        assert boolean == {
            "jsonrpc": "2.0",
            "id": None,
            "error": {"code": -32600, "message": "a request's id is a string or an integer, never true"},
        }
        async with (
            client_without_timeouts() as client,
            client.post(
                server.url,
                json=[{"jsonrpc": "2.0", "id": 7, "method": "ping"}],
                headers={"Authorization": f"Bearer {server.token}"},
            ) as batched,
        ):
            assert (await batched.json())["error"]["code"] == -32600
        async with (
            client_without_timeouts() as client,
            client.get(server.url, headers={"Authorization": f"Bearer {server.token}"}) as stream,
        ):
            assert stream.status == 405
        assert [
            (event, outcome, facts.get("tool", facts.get("method"))) for event, outcome, facts in ran(recorded)
        ] == [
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
        [garbled_event] = [
            entry
            for entry in recorded
            if isinstance(entry, WideEvent) and entry.error is not None and entry.error.startswith("not JSON: ")
        ]
        assert garbled_event.event == "mcp.request"
    finally:
        await server.close()


@pytest.mark.outside
async def test_a_call_a_turn_is_running_is_run_as_a_part_of_the_turns_call_and_one_no_turn_is_running_is_a_root() -> (
    None
):
    recorded: list[Entry] = []
    spans = CallSpans()
    server = await serve_mcp(SYSTEM, [tool(echo)], recorded.append, spans)
    with unit("voice.turn", recorded.append, begun(SYSTEM)):
        call = within(SYSTEM, here())
    spans.opened("toolu_1", call)
    try:
        for id, used in enumerate(("toolu_1", "toolu_2")):
            await rpc(
                server,
                {
                    "jsonrpc": "2.0",
                    "id": id,
                    "method": "tools/call",
                    "params": {"name": "echo", "arguments": {"text": "hi"}, "_meta": {TOOL_USE_ID: used}},
                },
            )
        spans.ended(["toolu_1"])
        await rpc(
            server,
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "echo", "arguments": {"text": "hi"}, "_meta": {TOOL_USE_ID: "toolu_1"}},
            },
        )
    finally:
        await server.close()
    _, in_turn, outside, after = recorded
    assert isinstance(in_turn, WideEvent)
    assert (in_turn.trace_id, in_turn.parent_id) == (call.trace_id, call.span_id)
    assert all(
        isinstance(run, WideEvent) and run.parent_id is None and run.trace_id != call.trace_id
        for run in (outside, after)
    )


@pytest.mark.outside
async def test_a_request_without_the_brains_token_reaches_no_tool() -> None:
    recorded: list[Entry] = []
    server = await serve_mcp(SYSTEM, [tool(echo)], recorded.append, CallSpans())
    call = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "echo", "arguments": {"text": "hi"}}}
    try:
        async with client_without_timeouts() as client:
            # What a web page can send with no preflight: a text/plain POST, with no token or the wrong one.
            for headers in ({"Content-Type": "text/plain"}, {"Authorization": "Bearer guessed"}):
                async with client.post(server.url, data=json.dumps(call), headers=headers) as reply:
                    assert reply.status == 401
        assert recorded == []
    finally:
        await server.close()


# hands' proxy as the brain is given it: its url, and the file it trusts the proxy's authority by.
THROUGH = ThroughProxy("127.0.0.1:1", "the-runs-credential", Path("/tmp/hands-proxy/trusted.pem"))


def test_a_claude_code_reached_directly_reaches_the_api_as_hands_environment_does_with_no_base_url(
    tmp_path: Path,
) -> None:
    # `hands login` and the `claude auth status` the start asks run while no proxy of hands' may be running: behind a
    # corporate proxy, they reach the API through it, trusting what hands' environment trusts.
    corporate = {"HTTPS_PROXY": "http://corp:3128", "NODE_EXTRA_CA_CERTS": "/etc/corp.pem"}
    inherited = {"PATH": "/bin", **corporate, "ANTHROPIC_BASE_URL": "http://elsewhere"}
    assert environment(tmp_path / "brain", Direct(), inherited) == {
        "PATH": "/bin",
        **corporate,
        **SLIM,
        **UPDATER_OFF,
        **REQUEST_CLASS,
        "CLAUDE_CONFIG_DIR": str(tmp_path / "brain"),
    }


def stationed(tmp: Path) -> Station:
    """The brain stationed under `tmp`: its config directory made, as the brain's start always finds it."""
    return Station(tmp / "brain", workdir(tmp / "brain"), "claude-sonnet-5-5", THROUGH, dict(os.environ))


# The login a pane's command runs on, where which one is no part of the test.
PLAN = Account("claude.ai", "brain@example.com")


def launch(tmp: Path) -> Launch:
    return Launch(
        stationed(tmp),
        PLAN,
        "You are hands.",
        '{"mcpServers": {}}',
        Fresh(SessionId("b1"), None),
        Runnable(PinnedClaude(faked(tmp), pinned.PIN.version), None),
    )


async def launched_brain(clock: Clock, launch: Launch, record: Record) -> Brain:
    """The brain `start` launches on the real parties, in the conversation it launches in, as `mind` hands it that
    conversation."""
    return (await spawned_brain(launch, BrainSession(launch.session), clock, record)).brain


def untimed(facts: Mapping[str, Fact]) -> dict[str, Fact]:
    """A brain turn's facts but how long it waited for the prompt, which no test can name in advance."""
    return {name: fact for name, fact in facts.items() if name != "at_prompt_after"}


def typed(tmp: Path) -> list[list[str]]:
    """What the fake claude read from its terminal, in order."""
    path = tmp / "typed.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def typings_answered(watch: Watch, tmp: Path) -> Callable[[float], Awaitable[None]]:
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
        await watch.until(lambda: (len(path.read_text()) if path.exists() else 0) >= waited)

    return sleep


async def none_running(watch: Watch, tmp: Path) -> None:
    """Until each fake Claude Code that is running has exited."""
    await asyncio.gather(*(watch.exited(int(pid)) for pid in running(tmp)))


def running(tmp: Path) -> list[str]:
    """The fake Claude Codes still running."""
    return subprocess.run(["pgrep", "-f", str(faked(tmp))], capture_output=True, text=True).stdout.split()


async def lifeline_pid(workspace: Path) -> int:
    """The pid of the one process that runs the lifeline's script, in a workspace no other start shares."""
    pgrep = await asyncio.create_subprocess_exec(
        "pgrep", "-f", "-x", f"/bin/sh {workspace / lifeline.SCRIPT}", stdout=asyncio.subprocess.PIPE
    )
    found, _ = await pgrep.communicate()
    return int(found)


FORK = Fork()


def answered(session: str, words: str, stop: str = "end_turn", exchange: str = "x1", kind: Kind = FORK) -> Exchanged:
    message = Message("m1", "claude-sonnet-5", (Said(words),) if words else (), stop, {})
    return Exchanged(
        exchange,
        SessionId(session),
        kind,
        None,
        "POST",
        "/v1/messages",
        10,
        (),
        0.0,
        0.0,
        Reached(200, 0.0, 0.0, 10, Written(message, True)),
        False,
        root(SYSTEM),
    )


def test_a_side_questions_markers_take_the_ttl_the_brains_command_line_pins(tmp_path: Path) -> None:
    settings = json.loads((argv := command(launch(tmp_path), "http://127.0.0.1:7"))[argv.index("--settings") + 1])
    ttl = settings["env"]["CLAUDE_CODE_SUBAGENT_PROMPT_CACHE_TTL"]
    # As Claude Code writes a marker of that ttl: five minutes is the API's default and goes unnamed.
    expected = {"type": "ephemeral", **({} if ttl == "5m" else {"ttl": ttl})}
    marked = {"type": "text", "text": "hi", "cache_control": {"type": "ephemeral", "ttl": "1h"}}
    turn = {
        "model": "m",
        "system": [{**marked, "text": "You are hands."}],
        "messages": [{"role": "user", "content": [marked]}],
    }
    body = fork(
        Turn(
            "x1", "/v1/messages", (), json.dumps(turn).encode(), Message("msg_1", "m", (Said("So."),), "end_turn", {})
        ),
        "q",
        None,
    ).body
    [system] = cast(list[dict[str, object]], body["system"])
    replied = cast(list[dict[str, list[dict[str, object]]]], body["messages"])[1]
    assert system["cache_control"] == expected
    assert replied["content"][-1]["cache_control"] == expected


def test_the_brain_starts_interactively_with_the_hands_server_and_session_hooks(tmp_path: Path) -> None:
    argv = command(
        replace(launch(tmp_path), brain=Runnable(PinnedClaude(Path("/real/claude"), pinned.PIN.version), None)),
        "http://127.0.0.1:7",
    )
    # The real claude, interactive: no -p, and no pipe to speak over.
    assert argv[0] == "/real/claude"
    assert "-p" not in argv
    assert "--print" not in argv
    # Its tools, what it may do without asking, and its MCP servers are its config directory's: nothing here narrows them.
    assert not {
        "--tools",
        "--disallowedTools",
        "--permission-mode",
        "--strict-mcp-config",
        "--system-prompt",
        "--bare",
    } & set(argv)
    assert argv[argv.index("--allowedTools") + 1 : argv.index("--plugin-dir")] == ["mcp__hands", *process.PLUGIN_SKILLS]
    assert argv[argv.index("--mcp-config") + 1] == launch(tmp_path).mcp_config
    assert [argv[argv.index(flag) + 1] for flag in ("--setting-sources", "--append-system-prompt", "--session-id")] == [
        "user",
        "You are hands.",
        "b1",
    ]
    # The instruction this hands writes goes on every request, never the one its conversation first had.
    assert argv[argv.index("--system-prompt-snapshot") + 1] == "off"
    settings = json.loads(argv[argv.index("--settings") + 1])
    # hands' tools are offered to the model directly, never deferred behind ToolSearch: set where neither the brain's
    # settings.json env nor hands' environment outranks it. So are stellar drift, off, and a subagent's five-minute cache
    # ttl, which the side questions hands forks follow (above).
    # And hands' plugin is told where to post its report of the model and context used, beside the hooks' own posts.
    assert settings["env"] == {
        "ENABLE_TOOL_SEARCH": "false",
        "CLAUDE_CODE_PLUGIN_DIR_WATCH": "0",
        "CLAUDE_CODE_STELLAR_DRIFT": "0",
        "CLAUDE_CODE_SUBAGENT_PROMPT_CACHE_TTL": "5m",
        "HANDS_SESSION_START": "http://127.0.0.1:7/session.start",
    }
    assert "permissions" not in settings
    hooks = settings["hooks"]
    # The order of the brain's turns rests on its prompt hook and its Stop being waited on: a prompt's as long as a typed
    # turn has to be taken, and a Stop's past the hold the model puts on it.
    # Its end too: Claude Code enters the session a /clear or a /resume moves it to only once the end is answered. A
    # dialog an MCP server opens is declined as it comes.
    waits = dict.fromkeys(
        ("UserPromptSubmit", "Stop", "StopFailure", "SessionEnd", "Elicitation"),
        TAKE_SECONDS + BRAIN_HOOK_MARGIN_SECONDS,
    )
    assert {event: hooks.pop(event) for event in waits} == {
        event: [{"hooks": [{"type": "http", "url": f"http://127.0.0.1:7/{event}", "timeout": wait}]}]
        for event, wait in waits.items()
    }
    # Claude Code runs no HTTP hook for a start: curl posts it, and prints hands' answer as the hook's, failing on any other.
    wait = TAKE_SECONDS + BRAIN_HOOK_MARGIN_SECONDS
    assert hooks.pop("SessionStart") == [{"hooks": [relayed("http://127.0.0.1:7/SessionStart", wait)]}]
    # A permission is held while the user is asked, as long as a working session's is.
    assert hooks == {
        "PermissionRequest": [
            {
                "hooks": [
                    {
                        "type": "http",
                        "url": "http://127.0.0.1:7/PermissionRequest",
                        "timeout": PERMISSION_HOOK_TIMEOUT_SECONDS,
                    }
                ]
            }
        ]
    }


def test_the_brain_uses_its_own_login_and_restores_the_parent_proxy_for_child_commands(tmp_path: Path) -> None:
    env = environment(
        tmp_path / "brain",
        THROUGH,
        {
            "PATH": "/bin",
            # A command its setup's skill runs, firecrawl among them, is logged in by its own key or by what it stored under HOME.
            "HOME": "/home/u",
            "FIRECRAWL_API_KEY": "fc",
            "ANTHROPIC_API_KEY": "sk",
            "CLAUDE_CODE_OAUTH_TOKEN": "t",
            "ANTHROPIC_BASE_URL": "http://elsewhere",
            # A provider other than Anthropic's API is the brain's settings' to choose, never the shell hands was started in.
            "CLAUDE_CODE_USE_BEDROCK": "1",
            # A daemon started from a brain's shell inherits that brain's route through hands' proxy; this brain is not
            # that one.
            "PROXIED_THROUGH": "http://127.0.0.1:40000",
            "HTTPS_PROXY": "http://127.0.0.1:40000",
            "NODE_EXTRA_CA_CERTS": "/tmp/hands-1/trusted.pem",
            "PROXIED_OUTER_HTTPS_PROXY": "http://corp:3128",
            # What started hands is never what starts the brain.
            "CLAUDE_CODE_ENTRYPOINT": "cli",
        },
    )
    # It reaches the API as Claude Code reaches Anthropic's own, at no base URL: hands' proxy is its proxy for every host
    # but loopback's, where hands serves it, and the proxy's authority is among what it trusts. Marked, the values hands'
    # environment held before are kept beside them for what the brain starts.
    routed = dict.fromkeys(("PROXIED_THROUGH", "HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy"), THROUGH.url)
    exempt = {
        "NO_PROXY": loopback.HOST,
        "no_proxy": loopback.HOST,
        "NODE_EXTRA_CA_CERTS": str(THROUGH.trust),
        "PROXIED_OUTER_HTTPS_PROXY": "http://corp:3128",
    }
    assert env == {
        "PATH": "/bin",
        "HOME": "/home/u",
        "FIRECRAWL_API_KEY": "fc",
        **routed,
        **exempt,
        **SLIM,
        **UPDATER_OFF,
        **REQUEST_CLASS,
        "CLAUDE_CONFIG_DIR": str(tmp_path / "brain"),
    }
    # What the brain starts is given hands' own environment's way to the world back.
    assert {name: value for name, value in restored(env).items() if name in ROUTING} == {
        "HTTPS_PROXY": "http://corp:3128"
    }
    # The account's claude.ai connectors stay out of every request, whatever the brain's own setup names.
    assert env["ENABLE_CLAUDEAI_MCP_SERVERS"] == "false"
    # A background task's notification opens a turn of its own, which `ClaudeTurns` owns; no scheduled prompt opens one.
    assert "CLAUDE_CODE_DISABLE_BACKGROUND_TASKS" not in env
    assert env["CLAUDE_CODE_DISABLE_CRON"] == "1"


def test_the_brain_is_not_given_hands_hugging_face_token(tmp_path: Path) -> None:
    # Set for the voice library's fetches, and inherited by whatever the brain runs: the brain has no use for it.
    inherited = {"PATH": "/usr/bin:/bin", "HF_TOKEN": "a-hub-token"}
    assert "HF_TOKEN" not in environment(tmp_path / "brain", THROUGH, inherited)


def test_a_brain_started_by_a_hands_inside_a_claude_code_session_is_no_child_of_that_session(tmp_path: Path) -> None:
    # Handed these, the brain's claude would write its turns into that session's transcript and never its own.
    env = environment(tmp_path / "brain", THROUGH, {"PATH": "/bin", **dict.fromkeys(SESSION_GIVEN, "given")})
    assert env.keys() & set(SESSION_GIVEN) == set()


@pytest.mark.parametrize(
    ("method", "told"), [("api_key", {"CLAUDE_CODE_ENTRYPOINT": "sdk-cli"}), ("claude.ai", {}), ("oauth_token", {})]
)
def test_a_brain_on_a_console_key_is_told_the_agent_sdks_cli_started_it_and_on_any_other_login_nothing(
    method: str, told: dict[str, str]
) -> None:
    assert entrypoint(Account(method, None)) == told


@pytest.mark.outside
@pytest.mark.parametrize("given", [{}, {"DISABLE_AUTOUPDATER": "0"}], ids=["unset", "on"])
async def test_every_claude_code_of_hands_own_runs_with_its_auto_updater_off(
    tmp_path: Path, given: dict[str, str]
) -> None:
    # The brain is run in its tmux session; `hands login` and the brain's
    # `claude auth status` run in the same environment.
    recorder = tmp_path / "claude"
    recorder.write_text(f'#!/bin/sh\nprintf "updater=%s" "${{DISABLE_AUTOUPDATER-unset}}" > {tmp_path / "seen"}\n')
    recorder.chmod(0o755)
    inherited = {name: value for name, value in os.environ.items() if name != "DISABLE_AUTOUPDATER"} | given
    assert environment(tmp_path / "brain", THROUGH, inherited)["DISABLE_AUTOUPDATER"] == "1"
    workspace = Path(tempfile.mkdtemp(dir="/tmp"))
    try:
        running = await in_tmux(
            SYSTEM,
            spawned_terminals(SYSTEM),
            KERNEL,
            real_tmux,
            replace(stationed(tmp_path), inherited=inherited),
            PLAN,
            [str(recorder)],
            workspace,
        )
        try:
            assert await running.exit == FritterEnded(Exited(0))
        finally:
            # Its lifeline runs until the brain's stop.
            await running.stop()
    finally:
        shutil.rmtree(workspace)
    assert (tmp_path / "seen").read_text() == "updater=1"


@pytest.mark.outside
async def test_a_brain_started_on_a_console_key_runs_as_the_sdks_cli_whatever_started_hands(
    tmp_path: Path, fake_claude: Path
) -> None:
    seen = tmp_path / "entrypoint"
    shebang, _, script = (await asyncio.to_thread(fake_claude.read_text)).partition("\n")
    await asyncio.to_thread(
        fake_claude.write_text,
        f"{shebang}\nimport os\nopen({str(seen)!r}, 'w').write(os.environ.get('CLAUDE_CODE_ENTRYPOINT', 'unset'))\n{script}",
    )
    unkeyed = launch(tmp_path)
    keyed = replace(
        unkeyed,
        account=Account("api_key", None),
        station=replace(unkeyed.station, inherited={**unkeyed.station.inherited, "CLAUDE_CODE_ENTRYPOINT": "cli"}),
    )
    recorded: list[Entry] = []
    brain = await launched_brain(SYSTEM, keyed, recorded.append)
    await brain.stop()
    assert seen.read_text() == "sdk-cli"
    [launched] = [entry for entry in recorded if isinstance(entry, WideEvent) and entry.event == "brain.launch"]
    assert launched.facts["entrypoint"] == "sdk-cli"


@pytest.mark.outside
async def test_a_turn_is_typed_behind_a_space_and_ends_at_its_stop_hook_and_the_brains_launch_turns_and_run_are_one_event_each(
    tmp_path: Path, fake_claude: Path, fritter: Path
) -> None:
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
    entered, launched, first, second, ran, shutdown = [
        entry for entry in recorded if not (isinstance(entry, WideEvent) and entry.event in ("applied", "child.run"))
    ]
    assert isinstance(entered, WideEvent)
    assert isinstance(launched, WideEvent)
    assert isinstance(first, WideEvent)
    assert isinstance(second, WideEvent)
    assert isinstance(ran, WideEvent)
    assert isinstance(shutdown, WideEvent)
    # Its start, as Claude Code starts the conversation it launched in, is a part of its launch, applied before the launch is over.
    assert (entered.event, entered.outcome, entered.facts, entered.trace_id) == (
        "brain.session",
        "ok",
        {"left": "b1", "entered": "b1", "source": "startup"},
        launched.trace_id,
    )
    # Each turn is its own, with the prompt Claude Code took it as, typed at the first settled look at a screen showing
    # its prompt, however long that look took.
    assert all(isinstance(turn.facts["at_prompt_after"], float) for turn in (first, second))
    assert [(turn.event, turn.outcome, untimed(turn.facts)) for turn in (first, second)] == [
        (
            "brain.turn",
            "ok",
            {
                "looks": 1,
                "taken": "p1",
                "queued": False,
                "offered": (),
                "told": "p1",
                "order_lost": None,
                "ids": ("p1",),
                "matched": "id",
            },
        ),
        (
            "brain.turn",
            "ok",
            {
                "looks": 1,
                "taken": "p2",
                "queued": False,
                "offered": (),
                "told": "p2",
                "order_lost": None,
                "ids": ("p2",),
                "matched": "id",
            },
        ),
    ]
    assert (launched.event, launched.outcome, launched.parent_id) == ("brain.launch", "ok", None)
    assert launched.facts == {
        "session": "b1",
        "account": "claude.ai",
        "model": "claude-sonnet-5-5",
        "config_dir": tmp_path / "brain",
        "cwd": tmp_path / "brain" / "cwd",
        "entrypoint": None,
        "conversation": "fresh",
        "untranscribed": None,
        "fritter": fritter,
        "claude": fake_claude,
        "mode": None,
        "keybindings": SUBMIT,
        "tmux_session": brain_session(tmp_path / "brain"),
        "pid": brain.pid,
        "running_on": "claude-sonnet-5-5",
        "context_used": None,
        "reported": "posted",
    }
    # Held once the brain is up, for the next start to resume, as Claude Code keeps the transcript of its turns.
    assert conversation(tmp_path / "brain", SessionId("b2")) == Resumed(SessionId("b1"))
    # Its run is a part of its launch, from its input coming up to its process's end.
    assert (ran.event, ran.outcome, ran.trace_id, ran.parent_id) == (
        "brain.run",
        "ok",
        launched.trace_id,
        launched.span_id,
    )
    # Ended by hands' stop, which hung its pane up.
    assert ran.facts["pid"] == brain.pid
    assert ran.facts["ending"] == "stopped"
    assert isinstance(ran.facts["err"], str)
    assert "shown" not in ran.facts
    # Its stop is a part of its launch too, and says how much of the brain's own work it waited on.
    assert (shutdown.event, shutdown.outcome, shutdown.parent_id) == ("brain.shutdown", "ok", launched.span_id)
    assert isinstance(shutdown.facts["waited_on"], int)


def transcript(config_dir: Path, session: str) -> None:
    """Claude Code's transcript of `session`, under the project directory it names the brain's cwd by."""
    project = config_dir / "projects" / "-brain-cwd"
    project.mkdir(parents=True, exist_ok=True)
    (project / f"{session}.jsonl").write_text("{}\n")


def test_a_brain_starts_new_until_one_has_held_a_conversation_and_resumes_it_while_claude_code_keeps_its_transcript(
    tmp_path: Path,
) -> None:
    brain = tmp_path / "brain"
    brain.mkdir()
    assert conversation(brain, SessionId("n1")) == Fresh(SessionId("n1"), None)
    (brain / "conversation").write_text("c1\n")
    # A conversation Claude Code has no transcript of has nothing to resume: the one held is named as untranscribed.
    assert conversation(brain, SessionId("n1")) == Fresh(SessionId("n1"), SessionId("c1"))
    transcript(brain, "c1")
    assert conversation(brain, SessionId("n1")) == Resumed(SessionId("c1"))
    # Resumed under its own session, which Claude Code keeps: never a session id of its own beside it.
    argv = command(
        replace(
            launch(tmp_path),
            conversation=Resumed(SessionId("c1")),
            brain=Runnable(PinnedClaude(Path("/real/claude"), pinned.PIN.version), None),
        ),
        "http://127.0.0.1:7",
    )
    assert argv[argv.index("--resume") + 1] == "c1"
    assert "--session-id" not in argv


def test_the_mode_the_brains_settings_name_is_said_on_its_command_line_too_so_claude_code_offers_no_other(
    tmp_path: Path,
) -> None:
    """Claude Code offers to make auto mode the default to a session whose mode its user settings alone name, and the first
    turn typed into the offer answers Yes (promptctl-brain-lq3.mcw): the same mode said in --settings means no offer."""
    argv = command(
        replace(
            launch(tmp_path), brain=Runnable(PinnedClaude(Path("/real/claude"), pinned.PIN.version), "acceptEdits")
        ),
        "http://127.0.0.1:7",
    )
    assert json.loads(argv[argv.index("--settings") + 1])["permissions"] == {"defaultMode": "acceptEdits"}


def test_the_mode_the_brains_settings_name_is_read_as_claude_code_reads_it_and_one_it_does_not_take_refuses_the_start(
    tmp_path: Path,
) -> None:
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
    assert ran({"permissions": {"defaultMode": "plan", "allow": ["Bash(ls:*)"]}}) == Runnable(
        brain_pin.verified(brain), "plan"
    )
    # Claude Code's other name for its default mode.
    assert ran({"permissions": {"defaultMode": "manual"}}) == Runnable(brain_pin.verified(brain), "default")
    assert (
        refused(ran({"permissions": {"defaultMode": "acceptedits"}}))
        == f'the brain\'s settings name a defaultMode Claude Code does not take, "acceptedits": name one of acceptEdits, auto, bypassPermissions, default, dontAsk, plan, manual in {settings}'
    )
    assert "the brain's settings name no defaultMode hands can read" in refused(
        ran({"permissions": {"defaultMode": 3}})
    )
    settings.unlink()
    settings.mkdir()
    assert "the brain's settings could not be read" in refused(
        configdir.runnable(configdir.read(brain, brain_pin, UNMANAGED))
    )


def test_each_file_of_the_machines_policy_whose_env_routes_the_brain_around_hands_proxy_refuses_a_brain_through_it(
    tmp_path: Path,
) -> None:
    brain = tmp_path / "brain"
    onboard(brain)
    script = tmp_path / "claude"
    script.write_text("#!/bin/sh\n")
    script.chmod(0o755)
    brain_pin = pin(brain, script)
    machine = managed(tmp_path / "machine", "brain-runner")
    assert configdir.runnable(configdir.read(brain, brain_pin, machine)) == Runnable(brain_pin.verified(brain), None)
    # Its managed settings, their drop-ins, and the plists of the machine and of the account the brain runs as.
    assert machine.preferences is not None
    drop_ins, account = machine.folder / "managed-settings.d", machine.preferences / "brain-runner"
    drop_ins.mkdir(parents=True)
    account.mkdir(parents=True)
    (machine.folder / "managed-settings.json").write_text(
        json.dumps({"permissions": {"allow": ["WebFetch"]}, "env": {"PATH": "/bin"}})
    )
    (drop_ins / "10-proxy.json").write_text(json.dumps({"env": {"HTTPS_PROXY": "http://corp:3128", "NO_PROXY": "*"}}))
    (machine.preferences / "com.anthropic.claudecode.plist").write_text("not a plist")
    (account / "com.anthropic.claudecode.plist").write_bytes(
        plistlib.dumps({"env": {"ANTHROPIC_BASE_URL": "https://gateway.example"}})
    )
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
def test_a_machine_policy_hands_cannot_read_refuses_no_run_and_is_named_on_the_starts_event(
    tmp_path: Path, policy: str | None, account: str | Unread, unread: str | None
) -> None:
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
    assert (configdir.runnable(config), configdir.around_proxy(config)) == (
        Runnable(brain_pin.verified(brain), None),
        (),
    )
    match configdir.unread_policy(config), unread:
        case (named,), str():
            assert named.startswith(unread.format(machine.folder / "managed-settings.json")), named
        case (named,), None:
            assert (
                named
                == f"the env {machine.preferences} gives Claude Code (the plist of the account the brain runs as is under it, and {UNTOLD.reason})"
            ), named
        case named, _:
            raise AssertionError(f"{named} does not name the one policy hands cannot read")


def test_an_env_that_routes_the_brain_refuses_only_a_brain_through_hands_proxy_and_an_unreadable_key_hides_none_of_it(
    tmp_path: Path,
) -> None:
    brain = tmp_path / "brain"
    onboard(brain)
    script = tmp_path / "claude"
    script.write_text("#!/bin/sh\n")
    script.chmod(0o755)
    brain_pin = pin(brain, script)
    settings = brain / "settings.json"
    settings.write_text(
        json.dumps(
            {"syncClaudeAiSkills": False, "syncClaudeAiPlugins": False, "env": {"NODE_EXTRA_CA_CERTS": "/etc/corp.pem"}}
        )
    )
    config = configdir.read(brain, brain_pin, UNMANAGED)
    # A login, or its status, reaches the API directly: no proxy of hands' is in its environment for the env to override.
    assert configdir.runnable(config) == Runnable(brain_pin.verified(brain), None)
    routed = f"{settings} sets NODE_EXTRA_CA_CERTS in its env, which Claude Code puts over the environment hands starts the brain in: NODE_EXTRA_CA_CERTS would replace the trust hands gives the brain, its proxy's authority among it: remove them from it"
    assert configdir.around_proxy(config) == (routed,)
    # A key hands cannot read is refused on its own, and the routing beside it still is.
    settings.write_text(
        json.dumps(
            {
                "syncClaudeAiSkills": False,
                "syncClaudeAiPlugins": False,
                "env": {"ANTHROPIC_API_KEY": 7, "NODE_EXTRA_CA_CERTS": "/etc/corp.pem"},
            }
        )
    )
    config = configdir.read(brain, brain_pin, UNMANAGED)
    match configdir.runnable(config):
        case (unread,):
            assert unread.startswith(f"hands cannot read the API key {settings} sets in its env ("), unread
        case ran:
            raise AssertionError(f"{ran} is not the one refusal")
    assert configdir.around_proxy(config) == (routed,)


@pytest.mark.outside
async def test_the_brain_starts_with_the_mode_its_settings_name_on_its_command_line_and_its_launch_says_which(
    tmp_path: Path, fake_claude: Path, fritter: Path
) -> None:
    workdir(tmp_path / "brain")
    (tmp_path / "brain" / "settings.json").write_text(
        json.dumps(
            {"syncClaudeAiSkills": False, "syncClaudeAiPlugins": False, "permissions": {"defaultMode": "manual"}}
        )
    )
    # Run with what the start's preflight read of them.
    ran = configdir.runnable(configdir.read(tmp_path / "brain", pin(tmp_path / "brain", fake_claude), UNMANAGED))
    assert isinstance(ran, Runnable)
    recorded: list[Entry] = []
    brain = await launched_brain(SYSTEM, replace(launch(tmp_path), brain=ran), recorded.append)
    await brain.stop()
    [launched] = events(recorded, "brain.launch")
    assert launched.facts["mode"] == "default"


@pytest.mark.outside
async def test_a_permission_the_brains_setup_asks_about_holds_its_turn_until_answered_and_only_a_yes_runs_the_tool(
    tmp_path: Path, fake_claude: Path, watch: Watch
) -> None:
    recorded: list[Entry] = []
    held: list[Asked] = []
    notes = tmp_path / "notes.txt"
    no = heard("No, leave it.")
    assert isinstance(no, Deny)
    brain = await launched_brain(SYSTEM, launch(tmp_path), watch.after(recorded.append))
    try:
        turn = asyncio.create_task(brain.ask("write", watch.after(held.append)))
        await watch.until(lambda: len(held) == 1)
        assert held[0].permission == Permission("Write", {"file_path": str(notes), "content": "hello"})
        # Held: the turn waits on the user, and the tool has not run.
        await asyncio.sleep(0.3)
        assert not turn.done()
        assert not notes.exists()
        held[0].settle(Allow())
        assert await asyncio.wait_for(turn, 10) == BrainAnswered("p1", None)
        assert notes.read_text() == "hello"
        notes.unlink()
        turn = asyncio.create_task(brain.ask("write", watch.after(held.append)))
        await watch.until(lambda: len(held) == 2)
        held[1].settle(no)
        assert await asyncio.wait_for(turn, 10) == BrainAnswered("p2", None)
        assert not notes.exists()
    finally:
        await brain.stop()
    # The brain heard each decision, the no with the user's words; nothing was typed into it while it held one.
    assert typed(tmp_path) == [
        ["prompt", " write"],
        ["permission", "allow", "", False],
        ["elicitation", "decline"],
        ["prompt", " write"],
        ["permission", "deny", no.message, False],
        ["elicitation", "decline"],
    ]
    assert permissions(recorded) == [("p1", "Write", Allow()), ("p2", "Write", no)]
    assert [event.facts for event in events(recorded, "brain.elicitation")] == [
        {"prompt": "p1", "server": "probe"},
        {"prompt": "p2", "server": "probe"},
    ]


def _chord_read(watch: Watch, tmp: Path) -> Callable[[float], Awaitable[None]]:
    """A take's time that is up once the stand-in has read the submit chord and done nothing with it: never on a clock."""

    async def sleep(seconds: float) -> None:
        if seconds != TAKE_SECONDS:
            await asyncio.sleep(seconds)
            return
        await watch.until(lambda: ["unbound"] in typed(tmp))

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
        assert await asyncio.wait_for(brain.ask("ask held", lambda asked: asked.settle(no)), 10) == BrainAnswered(
            "p1", None
        )
        assert await asyncio.wait_for(brain.ask("and now?", unasked), 10) == BrainAnswered("p2", None)
    finally:
        await brain.stop()
    assert looked_at_dialog >= 2
    # No key reached the dialog: no paste was dropped by it, no Return said yes to it, no chord was sent to nothing.
    assert [line for line in typed(tmp_path) if line[0] in ("dropped", "approved", "unbound")] == []
    assert ["prompt", " and now?"] in typed(tmp_path)
    [(_, tool, decision)] = permissions(recorded)
    assert tool == "Write"
    assert isinstance(decision, Deny)
    assert not (tmp_path / "notes.txt").exists()
    first, second = events(recorded, "brain.turn")
    assert first.facts["looks"] == 1
    assert isinstance(looks := second.facts["looks"], int)
    assert looks >= 2


@pytest.mark.outside
async def test_a_dialog_that_takes_the_paste_answers_nothing_and_the_turn_is_untaken_saying_it_found_no_prompt_input(
    tmp_path: Path, fake_claude: Path, monkeypatch: pytest.MonkeyPatch, watch: Watch
) -> None:
    # A dialog committed between hands' look at the screen and Claude Code's read of the paste.
    monkeypatch.setenv("AMBUSH", "1")
    brain = await launched_brain(Sleeping(_chord_read(watch, tmp_path)), launch(tmp_path), lambda _entry: None)
    try:
        with pytest.raises(
            Untaken, match=r"did not take the turn typed into it in .*s; a look then found no prompt input"
        ) as untaken:
            await asyncio.wait_for(brain.ask("hello", unasked), 10)
    finally:
        await brain.stop()
    assert "ambush.txt" not in str(untaken.value)
    # Nothing is pressed to clear what the screen never showed: the dialog dropped the words.
    assert typed(tmp_path) == [["dropped", " hello"], ["unbound"]]


@pytest.mark.outside
async def test_the_brains_keybindings_are_hands_own_written_whole_at_every_start(
    tmp_path: Path, fake_claude: Path
) -> None:
    keybindings = tmp_path / "brain" / "keybindings.json"
    keybindings.parent.mkdir(parents=True, exist_ok=True)
    keybindings.write_text(json.dumps({"bindings": [{"context": "Chat", "bindings": {"ctrl+q": "chat:newline"}}]}))
    brain = await launched_brain(SYSTEM, launch(tmp_path), lambda _entry: None)
    await brain.stop()
    assert json.loads(keybindings.read_text()) == KEYBINDINGS
    # The chord bound is the one hands types, and Return no longer sends the prompt.
    assert KEYBINDINGS == {"bindings": [{"context": "Chat", "bindings": {"ctrl+q": "chat:submit", "enter": None}}]}
    assert SUBMIT == "ctrl_q"


@pytest.mark.outside
async def test_a_turn_typed_after_its_keybindings_were_edited_to_unbind_the_chord_is_untaken_saying_its_prompt_held_words(
    tmp_path: Path, fake_claude: Path, watch: Watch
) -> None:
    brain = await launched_brain(Sleeping(_chord_read(watch, tmp_path)), launch(tmp_path), lambda _entry: None)
    try:
        # As a person's edit while the brain runs, which Claude Code reloads at once.
        (tmp_path / "brain" / "keybindings.json").write_text(json.dumps({"bindings": []}))
        with pytest.raises(
            Untaken, match=r"did not take the turn typed into it in .*s; a look then found its prompt holding words$"
        ) as untaken:
            await asyncio.wait_for(brain.ask("hello", unasked), 10)
    finally:
        await brain.stop()
    assert "hello" not in str(untaken.value)


@pytest.mark.outside
async def test_a_turn_typed_after_an_untaken_one_is_submitted_as_its_own_words_alone(
    tmp_path: Path, fake_claude: Path, watch: Watch
) -> None:
    read, takes = _chord_read(watch, tmp_path), 0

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
    assert [line[0] for line in typed(tmp_path) if line[0] not in ("prompt", "unbound", "dropped")] == [
        "ctrl_e",
        "ctrl_u",
        "ctrl_k",
        "ctrl_h",
    ]


@pytest.mark.outside
async def test_a_permission_nobody_answers_is_refused_before_its_hooks_day_ends(
    tmp_path: Path, fake_claude: Path, monkeypatch: pytest.MonkeyPatch, watch: Watch
) -> None:
    monkeypatch.setattr("hands.brain.process.BRAIN_REPLY_BY_SECONDS", 0.3)
    recorded: list[Entry] = []
    held: list[Asked] = []
    brain = await launched_brain(SYSTEM, launch(tmp_path), watch.after(recorded.append))
    try:
        with unit("voice.turn", watch.after(recorded.append), begun(SYSTEM)):
            asking = here()
            turn = asyncio.create_task(brain.ask("write", watch.after(held.append)))
            await watch.until(lambda: len(held) == 1)
            # The turn's request, read off the wire while the turn holds its permission.
            brain.hear(
                Sent(
                    "x1",
                    SessionId("b1"),
                    MainTurn(None),
                    None,
                    {"messages": [], "tools": [{"name": "Write"}, {"name": "mcp__hands__read_session"}]},
                )
            )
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
    assert untimed(brain_turn.facts) == {
        "looks": 1,
        "taken": "p1",
        "queued": False,
        "offered": ("Write", "mcp__hands__read_session"),
        "told": "p1",
        "order_lost": None,
        "ids": ("p1",),
        "matched": "id",
    }
    [permission] = events(recorded, "brain.permission")
    assert (permission.trace_id, permission.parent_id) == (
        asking.trace_id,
        brain_turn.span_id,
    )
    assert permission.duration_ms >= 300
    assert not (tmp_path / "notes.txt").exists()


@pytest.mark.outside
async def test_a_permission_posted_under_another_turns_prompt_is_refused_and_never_asked(
    tmp_path: Path, fake_claude: Path
) -> None:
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
async def test_a_turn_the_api_fails_ends_at_its_stop_failure_hook_saying_what_failed_it(
    tmp_path: Path, fake_claude: Path, watch: Watch
) -> None:
    recorded: list[Entry] = []
    brain = await launched_brain(SYSTEM, launch(tmp_path), watch.after(recorded.append))
    try:
        assert await brain.ask("fail", unasked) == BrainAnswered("p1", StopFailed("unknown", None))
        # An asker that stops waiting leaves the turn to run to its end, and its event still says what failed it.
        asking = asyncio.create_task(brain.ask("fail", unasked))
        await watch.until(lambda: sum(line[0] == "prompt" for line in typed(tmp_path)) == 2)
        asking.cancel()
        await watch.until(lambda: len(events(recorded, "brain.turn")) == 2)
        assert await brain.ask("and now?", unasked) == BrainAnswered("p3", None)
    finally:
        await brain.stop()
    failed, left, _ = events(recorded, "brain.turn")
    assert [(turn.outcome, turn.error, turn.facts["told"]) for turn in (failed, left)] == [
        ("failed", "the brain's turn ended in error: unknown", "p1"),
        ("failed", "the brain's turn ended in error: unknown", "p2"),
    ]


@pytest.mark.outside
@pytest.mark.usefixtures("fake_claude")
async def test_expiry_is_classified_before_the_registry_and_its_effects_enter_the_audit(tmp_path: Path) -> None:
    recorded: list[Entry] = []
    brain = await launched_brain(SYSTEM, launch(tmp_path), recorded.append)
    try:
        assert await brain.ask("fail private", unasked) == BrainAnswered(
            "p1", LoginExpired(StopFailed("authentication_failed", None))
        )
    finally:
        await brain.stop()
    assert events(recorded, "applied")
    assert "private@example.org" not in json.dumps([encoded(entry) for entry in recorded])


@pytest.mark.outside
async def test_a_stop_failure_whose_kind_or_text_is_missing_empty_or_not_text_still_ends_its_turn(
    tmp_path: Path, fake_claude: Path, errors: list[str]
) -> None:
    # Both only narrate the failure: refusing the hook over either would leave the turn waiting on an end already posted.
    brain = await launched_brain(SYSTEM, launch(tmp_path), list[Entry]().append)
    try:
        assert await brain.ask("fail blank", unasked) == BrainAnswered(
            "p1", LoginExpired(StopFailed("authentication_failed", None))
        )
        assert await brain.ask("fail odd", unasked) == BrainAnswered("p2", StopFailed("server_error", None))
        assert await brain.ask("fail unnamed", unasked) == BrainAnswered("p3", StopFailed(None, None))
    finally:
        await brain.stop()
    assert taken(errors) == [
        "StopFailure carried last_assistant_message as dict, not a string, so its turn is told without it"
    ]


@pytest.mark.outside
async def test_an_interrupt_stops_the_turn_in_flight_as_escape_does_and_with_none_types_nothing(
    tmp_path: Path, fake_claude: Path, watch: Watch
) -> None:
    recorded: list[Entry] = []
    brain = await launched_brain(SYSTEM, launch(tmp_path), watch.after(recorded.append))
    try:
        assert brain.interrupt(brain.answering()) is False
        # A turn that runs until Escape stops it.
        asking = asyncio.ensure_future(brain.ask("wait", unasked))
        await watch.until(lambda: [line[0] for line in typed(tmp_path)] == ["prompt"])
        assert brain.interrupt(brain.answering()) is True
        assert await asyncio.wait_for(asking, 10) == BrainStopped()
        assert brain.interrupt(brain.answering()) is False
        # Escape, then Ctrl-C, which empties whatever Escape put back in the input: read by the fake as it reads them.
        await watch.until(lambda: [line[0] for line in typed(tmp_path)] == ["prompt", "escape", "ctrl_c"])
    finally:
        await brain.stop()
    await watch.until(lambda: len(events(recorded, "brain.turn")) == 1)
    [turn] = events(recorded, "brain.turn")
    # The turn its Escape stopped was told, under the id it ran under, before it was over.
    assert (turn.outcome, turn.facts["stopped"], turn.facts["taken"], turn.facts["told"]) == ("ok", True, "p1", "p1")


@pytest.mark.outside
async def test_a_stop_claude_code_does_not_carry_out_fails_its_turn_saying_what_the_model_holds_and_what_it_showed(
    tmp_path: Path, fake_claude: Path, watch: Watch
) -> None:
    # [LAW:no-silent-failure] a turn Claude Code runs on after its Escape is no stopped turn: its asker is told so, once
    # the stop's time has passed, and the next turn is not typed into it as though it were over.
    recorded: list[Entry] = []
    stopping = asyncio.Event()

    async def sleep(seconds: float) -> None:
        # A take waits as long as one does; the stop's time passes once the stand-in has read its keys.
        await (stopping.wait() if seconds == INTERRUPT_SECONDS else asyncio.sleep(seconds))

    brain = await launched_brain(Sleeping(sleep), launch(tmp_path), watch.after(recorded.append))
    try:
        asking = asyncio.ensure_future(brain.ask("stuck", unasked))
        await watch.until(lambda: [line[0] for line in typed(tmp_path)] == ["prompt"])
        assert brain.interrupt(brain.answering()) is True
        await watch.until(lambda: [line[0] for line in typed(tmp_path)] == ["prompt", "escape"])
        assert not asking.done()
        stopping.set()
        with pytest.raises(
            StopUnrecorded,
            match=rf"did not stop what hands pressed Escape for in {re.escape(f'{INTERRUPT_SECONDS:g}')}s: the model holds Session\(.*turn=Opened\(turn='p1'",
        ) as raised:
            await asyncio.wait_for(asking, 10)
        # The stop's Ctrl-C went only once its time had passed, never while Claude Code might still read it with the ESC
        # as one chord that does neither (promptctl-testing-px1f.6i5).
        await watch.until(lambda: [line[0] for line in typed(tmp_path)] == ["prompt", "escape", "ctrl_c"])
    finally:
        await brain.stop()
    # The model's account says what it holds of the brain's dialogs: none, each refused as the stop went, and the stop
    # still ending what Claude Code runs.
    assert f"dialogs=(), ending=DenyAndInterrupt(message={STOPPED!r})" in str(raised.value)
    await watch.until(lambda: len(events(recorded, "brain.turn")) == 1)
    [turn] = events(recorded, "brain.turn")
    assert (turn.outcome, turn.facts["taken"]) == ("failed", "p1")
    assert turn.error is not None
    assert turn.error.startswith("the brain failed the turn: the brain's Claude Code did not stop")


@pytest.mark.outside
async def test_a_stop_told_past_its_bound_still_empties_the_input_so_the_next_turn_is_not_typed_onto_its_prompt(
    tmp_path: Path, fake_claude: Path, watch: Watch
) -> None:
    # [LAW:no-silent-failure] Claude Code acts on the Escape and puts the stopped prompt back in its input, but the model
    # hears it only after the stop's time has passed: the stop fails, and its Ctrl-C still empties the input, so the next
    # turn is not typed onto the prompt the Escape put back.
    stopping, summarising, performing = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def sleep(seconds: float) -> None:
        await (stopping.wait() if seconds == INTERRUPT_SECONDS else asyncio.sleep(seconds))

    brain = await launched_brain(Sleeping(sleep), launch(tmp_path), lambda _entry: None)
    try:
        asking = asyncio.ensure_future(brain.ask("wait", unasked))
        await watch.until(lambda: brain._turn is not None)
        assert brain._turn is not None
        await brain._turn.taken
        perform = brain._sessions._perform

        async def told_late(effect: Effect) -> None:
            if isinstance(effect, Summarise):
                summarising.set()
                await performing.wait()
            await perform(effect)

        brain._sessions._perform = told_late
        assert brain.interrupt(brain.answering()) is True
        # The model has told the turn once it decides to summarise it, which is before the summary is performed.
        await summarising.wait()
        assert brain._all_told()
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
    assert (
        pasted("\x1b[31mred\x1b[0m\r\nnext\rline\n\tgo\tthere\x07 C:\\") == "red\nnext\nline\n    go  there\\x07 C:\\ "
    )
    assert pasted("plain\nwords") == "plain\nwords"
    # Half of an emoji that was cut in two is spelled out; a whole one is itself.
    assert pasted("cut \ud83d, whole \U0001f600") == "cut \\ud83d, whole \U0001f600"


# A Claude Code that exits, and one a signal ends, which fritter writes as its signal: never as the 137 it exits with.
@pytest.mark.outside
@pytest.mark.parametrize(
    ("turn", "ending", "said", "facts"),
    [
        ("die", Exited(3), "exited 3", {"ending": "exited", "exit_code": 3}),
        ("crash", Signalled(signal.SIGKILL), "was ended by SIGKILL", {"ending": "signalled", "signal": "SIGKILL"}),
    ],
)
async def test_a_brain_that_dies_mid_turn_fails_the_turn_and_says_once_how_it_ended(
    tmp_path: Path, fake_claude: Path, watch: Watch, turn: str, ending: BrainEnding, said: str, facts: dict[str, object]
) -> None:
    recorded: list[Entry] = []
    brain = await launched_brain(SYSTEM, launch(tmp_path), recorded.append)
    try:
        # Bounded, so a brain that never dies fails here, naming the wait it hung in.
        async with asyncio.timeout(TAKE_SECONDS * 2):
            with pytest.raises(BrainGone, match=f"^the brain {said} before it answered$"):
                await brain.ask(turn, unasked)
            assert await brain.exited() == ending
            with pytest.raises(BrainGone, match="before it was asked"):
                await brain.ask("anyone?", unasked)
    finally:
        # The watch that saw it die and this stop both wait on the one exit; a brain that did not die is ended here.
        await brain.stop()
    [ran] = events(recorded, "brain.run")
    assert {name: ran.facts[name] for name in facts} == facts
    # What its Claude Code drew as it ended is the screen's, and no event carries it.
    assert "bye" not in repr(recorded)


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
    tmp_path: Path, fake_claude: Path, watch: Watch
) -> None:
    brain = await launched_brain(Sleeping(typings_answered(watch, tmp_path)), launch(tmp_path), lambda _entry: None)
    try:
        with pytest.raises(Untaken, match="did not take the turn typed into it"):
            await brain.ask("deaf", unasked)
        assert await brain.ask("and now?", unasked) == BrainAnswered("p2", None)
    finally:
        await brain.stop()


@pytest.mark.outside
async def test_a_turn_taken_as_other_words_is_typed_once_and_what_it_left_running_is_stopped_before_the_next_is_typed(
    tmp_path: Path, fake_claude: Path, watch: Watch
) -> None:
    recorded: list[Entry] = []
    brain = await launched_brain(Sleeping(typings_answered(watch, tmp_path)), launch(tmp_path), recorded.append)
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
    assert (answered.facts["taken"], answered.facts["ids"], answered.facts["matched"], answered.facts["told"]) == (
        "p2",
        ("p2",),
        "id",
        "p2",
    )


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
    return next(
        index
        for index, line in enumerate(
            turns.played(RECORDINGS[name], subscribed=list(BRAIN_HOOKS), session="s", first=0, prompt="p")
        )
        if isinstance(line, turns.Written)
    )


# One replay whose opening outlasts the patience while each line of it, paused before it starts, leaves as much of the
# patience as it can to spare: a loaded machine slow through the opening is slow, not stalled.
_SLOW = "sent_now_mid_batch"
_SLOW_PAUSE = PATIENCE_SECS * 1.2 / _opening(_SLOW)


@pytest.mark.outside
@pytest.mark.parametrize(("name", "pause"), [*((name, 0.0) for name in RECORDINGS), (_SLOW, _SLOW_PAUSE)])
async def test_a_recorded_claude_code_turn_is_answered_under_the_stop_that_ends_it_and_the_next_is_typed_with_nothing_before_it(
    tmp_path: Path, fake_claude: Path, monkeypatch: pytest.MonkeyPatch, name: str, pause: float
) -> None:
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
        assert asking.done()
        assert asking.result() == BrainAnswered(stops(RECORDINGS[name])[0], None)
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
async def test_a_permission_that_fails_unexpectedly_is_refused_stops_its_turn_and_says_so_once(
    tmp_path: Path, fake_claude: Path, errors: list[str], watch: Watch
) -> None:
    recorded: list[Entry] = []
    asked: list[Asked] = []

    def asks(held: Asked) -> None:
        asked.append(held)
        raise RuntimeError("no voice")

    brain = await launched_brain(SYSTEM, launch(tmp_path), watch.after(recorded.append))
    try:
        with pytest.raises(RuntimeError, match="no voice"):
            await asyncio.wait_for(brain.ask("write", asks), 10)
        # The brain heard the refusal, so its dialog did not hold it: its Stop comes, and the next turn is its own.
        await watch.until(lambda: ["permission", "deny", BROKEN, True] in typed(tmp_path))
        assert await asyncio.wait_for(brain.ask("and now?", unasked), 10) == BrainAnswered("p2", None)
    finally:
        await brain.stop()
    assert taken(errors) == ["the brain's own work failed: RuntimeError('no voice')"]
    # The user's side is told the refusal the brain heard, which ends the turn, and the turn is stopped as an Escape stops it.
    assert [await held.decided() for held in asked] == [DenyAndInterrupt(BROKEN)]
    assert ["escape", ""] in typed(tmp_path)
    [permission] = events(recorded, "brain.permission")
    assert (permission.outcome, permission.error, permission.facts["decision"]) == (
        "failed",
        "RuntimeError: no voice",
        DenyAndInterrupt(BROKEN),
    )
    assert not (tmp_path / "notes.txt").exists()


@pytest.mark.outside
async def test_an_asker_that_stops_waiting_leaves_the_turn_to_its_stop_and_the_next_turn_gets_its_own(
    tmp_path: Path, fake_claude: Path
) -> None:
    recorded: list[Entry] = []
    brain = await launched_brain(SYSTEM, launch(tmp_path), recorded.append)
    try:
        asked = asyncio.create_task(brain.ask("slow", unasked))
        await asyncio.sleep(0.1)
        asked.cancel()
        assert await brain.ask("and now?", unasked) == BrainAnswered("p2", None)
    finally:
        await brain.stop()
    assert [event.event for event in events(recorded, "brain.launch") + events(recorded, "brain.run")] == [
        "brain.launch",
        "brain.run",
    ]


@pytest.mark.outside
async def test_the_brain_runs_in_a_tmux_session_of_its_own_on_the_default_server_that_a_person_can_attach_to(
    tmp_path: Path, fake_claude: Path
) -> None:
    brain = await launched_brain(SYSTEM, launch(tmp_path), lambda _entry: None)
    try:
        session = brain_session(tmp_path / "brain")
        assert session.startswith("hands-brain-")
        # The pane runs the brain's fritter, which a person attached to it watches and types into.
        assert (
            _child_of(KERNEL.table(), int(tmux_at("display-message", "-p", "-t", f"={session}:", "#{pane_pid}").stdout))
            == brain.pid
        )
    finally:
        await brain.stop()
    # Stopped with nobody attached, it leaves no session behind.
    assert session_gone(brain_session(tmp_path / "brain"))


class OwnTmux:
    """The test's own tmux server, the one conftest gives each test, as the people at it use it: clients on terminals of
    their own, as `tmux attach` attaches one, each typed into through its terminal's primary. `bell` rings as the server
    says its sessions and clients change (`own_tmux`), and as a person's client draws."""

    def __init__(self) -> None:
        self.bell = Doorbell()
        self._clients: list[asyncio.subprocess.Process] = []
        self._primaries: list[int] = []

    def clients(self, session: str | None = None) -> list[str]:
        """The terminals of the people's clients attached to `session`, or to any session of the server's: the control
        client its events are read from (tests/tmuxevents.py) is no person's, and is not one of them."""
        return tmux_at(
            "list-clients",
            "-F",
            "#{?client_control_mode,,#{client_tty}}",
            *(() if session is None else ("-t", f"={session}")),
        ).stdout.split()

    async def attach(self, session: str) -> int:
        """A person's client, attached to `session`: the primary of its terminal, which what they type is written to and
        what their client shows is read from."""
        primary, secondary = os.openpty()
        _ = fcntl.ioctl(secondary, termios.TIOCSWINSZ, struct.pack("HHHH", 50, 200, 0, 0))
        attached = len(self.clients())
        self._clients.append(
            await asyncio.create_subprocess_exec(
                "tmux",
                "attach-session",
                "-t",
                f"={session}",
                stdin=secondary,
                stdout=secondary,
                stderr=secondary,
                env={**os.environ, "TERM": "xterm-256color"},
                start_new_session=True,
            )
        )
        os.close(secondary)
        os.set_blocking(primary, False)
        self._primaries.append(primary)
        await self.bell.until(lambda: len(self.clients()) > attached)
        return primary

    async def sees(self, primary: int, drawn: bytes) -> None:
        """Until the client on `primary` has shown `drawn`, looked for again each time it draws."""
        shown = bytearray()

        def drew() -> None:
            with suppress(BlockingIOError):
                shown.extend(os.read(primary, 65536))
            self.bell.ring()

        loop = asyncio.get_running_loop()
        loop.add_reader(primary, drew)
        try:
            await self.bell.until(lambda: drawn in shown)
        finally:
            _ = loop.remove_reader(primary)

    async def close(self) -> None:
        for client in self._clients:
            # A client the server already let go of has exited, and is only reaped.
            with suppress(ProcessLookupError):
                client.kill()
            _ = await client.wait()
        for primary in self._primaries:
            os.close(primary)
        # The server ends with whatever the test left on it, the sessions a person was switched between among them.
        ended = tmux_at("kill-server")
        assert ended.returncode == 0 or says_no_server(ended.stderr.encode()), ended.stderr


@asynccontextmanager
async def own_tmux() -> AsyncGenerator[OwnTmux]:
    """The test's own tmux server while the block runs, which rings its bell as its sessions and clients change, and is
    ended as the block ends."""
    tmux = OwnTmux()
    try:
        async with tmux_events(tmux.bell):
            yield tmux
    finally:
        await tmux.close()


async def _group(leader: int) -> list[int]:
    """The processes of the group `leader` leads, as the kernel lists them now."""
    listed = await asyncio.create_subprocess_exec("pgrep", "-g", str(leader), stdout=subprocess.PIPE)
    out, _ = await listed.communicate()
    return [int(pid) for pid in out.split()]


def _gone(group: int) -> bool:
    """Whether no process of `group` is left."""
    try:
        os.killpg(group, 0)
    except ProcessLookupError:
        return True
    return False


@pytest.mark.outside
async def test_a_person_attached_to_the_brain_watches_and_types_into_it_and_neither_their_switch_away_nor_their_detach_ends_it(
    tmp_path: Path, watch: Watch
) -> None:
    workspace = Path(tempfile.mkdtemp(dir="/tmp"))
    typed = tmp_path / "typed"
    async with own_tmux() as tmux:
        station = stationed(tmp_path)
        # What a person types into the pane is kept, line by line, after a line drawn as it starts.
        # Read until the hangup, which alone ends it, `exit 7`: the end of its terminal ends no read of its loop.
        running = await in_tmux(
            SYSTEM,
            spawned_terminals(SYSTEM),
            KERNEL,
            real_tmux,
            station,
            PLAN,
            [
                "/bin/sh",
                "-c",
                f"trap 'exit 7' HUP; printf '%s-%s\\n' brain drawn; while :; do read line && echo \"$line\" >> {typed} || sleep 0.05; done",
            ],
            workspace,
        )
        try:
            session = brain_session(station.config_dir)
            # Another session of the person's own, as the one their terminal showed before.
            assert tmux_at("new-session", "-d", "-s", "theirs", "sleep 600").returncode == 0
            person = await tmux.attach(session)
            await tmux.sees(person, b"brain-drawn")
            _ = os.write(person, b"first\r")
            await watch.until(lambda: typed.exists() and typed.read_text() == "first\n")
            # tmux-resurrect's restore: a switch that names no client moves the one tmux takes for current, the person's.
            switched = tmux_at("switch-client", "-t", "=theirs")
            assert (switched.returncode, tmux.clients(session), len(tmux.clients("theirs"))) == (0, [], 1), (
                switched.stderr
            )
            # Back on it, the person types again: the brain ran on with no client attached to it.
            assert tmux_at("switch-client", "-t", f"={session}").returncode == 0
            _ = os.write(person, b"second\r")
            await watch.until(lambda: typed.read_text() == "first\nsecond\n")
            assert tmux_at("detach-client", "-s", f"={session}").returncode == 0
            await tmux.bell.until(lambda: tmux.clients() == [])
            # With no client left on the server, it runs on, and takes what is sent to its pane.
            assert tmux_at("send-keys", "-t", f"={session}:", "third", "Enter").returncode == 0
            await watch.until(lambda: typed.read_text() == "first\nsecond\nthird\n")
            assert not running.exit.done()
        finally:
            await running.stop()
            shutil.rmtree(workspace)
    # What it ran, no fritter, wrote no ending: it ended at hands' hangup.
    assert running.exit.result() == StoppedByHands(FritterEnded(Exited(7)))


@pytest.mark.outside
@pytest.mark.usefixtures("fake_claude")
async def test_a_switch_that_names_no_client_moves_a_persons_client_during_the_brains_start_and_once_it_is_up_and_the_brain_takes_its_turns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The brain's Claude Code is held as it starts, until the test lets it go: the switch lands inside the start.
    gate = tmp_path / "go"
    monkeypatch.setenv("STARTS_ONCE", str(gate))
    async with own_tmux() as tmux:
        launched = launch(tmp_path)
        session = brain_session(launched.station.config_dir)
        assert tmux_at("new-session", "-d", "-s", "theirs", "sleep 600").returncode == 0
        _ = await tmux.attach("theirs")

        def switched() -> None:
            # Onto the brain's session and off it again, each naming no client, as tmux-resurrect's restore does.
            for target in (session, "theirs"):
                moved = tmux_at("switch-client", "-t", f"={target}")
                assert (moved.returncode, len(tmux.clients(target))) == (0, 1), moved.stderr

        starting = asyncio.ensure_future(launched_brain(SYSTEM, launched, lambda _entry: None))
        try:
            await tmux.bell.until(lambda: tmux_at("has-session", "-t", f"={session}").returncode == 0)
            switched()
            assert not starting.done()
            gate.touch()
            brain = await starting
        finally:
            # A start the test fails within is cancelled, and lets go of all it took.
            if not starting.done():
                _ = starting.cancel()
                with suppress(asyncio.CancelledError):
                    _ = await starting
        try:
            assert await brain.ask("what is running?", unasked) == BrainAnswered("p1", None)
            switched()
            assert await brain.ask("and now?", unasked) == BrainAnswered("p2", None)
        finally:
            await brain.stop()


@pytest.mark.outside
async def test_the_brains_exit_is_its_fritters_status_whether_it_ends_itself_or_its_session_is_ended_under_it(
    tmp_path: Path,
) -> None:
    station = stationed(tmp_path)
    workspaces = [Path(tempfile.mkdtemp(dir="/tmp")) for _ in range(2)]
    # A line drawn on the pane and a line written to stderr, each made as it runs, so neither is in the scripts written.
    drawing = "printf '%s%s\\n' 'drawn on ' 'the pane'; printf '%s%s\\n' 'said on ' 'stderr' >&2; exit 3"
    exited = await in_tmux(
        SYSTEM,
        spawned_terminals(SYSTEM),
        KERNEL,
        real_tmux,
        station,
        PLAN,
        ["/bin/sh", "-c", drawing],
        workspaces[0],
    )
    try:
        try:
            assert (await exited.exit, exited.err) == (FritterEnded(Exited(3)), "said on stderr")
            # What the pane drew is kept nowhere: no file of the brain's workspace holds it.
            holding = await asyncio.to_thread(
                lambda: [
                    path.name
                    for path in workspaces[0].iterdir()
                    if path.is_file() and "drawn on the pane" in path.read_text(errors="replace")
                ]
            )
            assert holding == []
        finally:
            await exited.stop()
        with Watch(workspaces[1]) as written:
            ended = await in_tmux(
                SYSTEM,
                spawned_terminals(SYSTEM),
                KERNEL,
                real_tmux,
                station,
                PLAN,
                ["/bin/sh", "-c", "sleep 60"],
                workspaces[1],
            )
            try:
                await written.until(lambda: ended.fritter is not None)
                assert tmux_at("kill-session", "-t", f"={brain_session(station.config_dir)}").returncode == 0
                # The pane's process outlives the hangup to say what it ran was hung up, by something other than hands,
                # and how it ended.
                assert await ended.exit == HungUp(FritterEnded(Signalled(signal.SIGHUP)))
            finally:
                await ended.stop()
    finally:
        for workspace in workspaces:
            shutil.rmtree(workspace)


@pytest.mark.outside
async def test_the_brains_end_is_seen_with_a_window_open_beside_it_and_its_stop_ends_the_session_that_holds_the_window(
    tmp_path: Path,
) -> None:
    station = stationed(tmp_path)
    workspace = Path(tempfile.mkdtemp(dir="/tmp"))
    go = tmp_path / "go"
    running = await in_tmux(
        SYSTEM,
        spawned_terminals(SYSTEM),
        KERNEL,
        real_tmux,
        station,
        PLAN,
        ["/bin/sh", "-c", f"while [ ! -e {go} ]; do sleep 0.05; done; exit 5"],
        workspace,
    )
    session = brain_session(station.config_dir)
    try:
        assert tmux_at("new-window", "-d", "-t", f"={session}:", "sleep 60").returncode == 0
        go.touch()
        # The brain's end is its pane's, whatever else its session holds.
        assert await running.exit == FritterEnded(Exited(5))
        assert tmux_at("has-session", "-t", f"={session}").returncode == 0
    finally:
        await running.stop()
        shutil.rmtree(workspace)
    assert session_gone(session)


@pytest.mark.outside
async def test_a_brain_stopped_with_a_person_attached_waits_for_its_fritters_status_and_leaves_no_session(
    tmp_path: Path, watch: Watch
) -> None:
    workspace = Path(tempfile.mkdtemp(dir="/tmp"))
    try:
        async with own_tmux() as tmux:
            station = stationed(tmp_path)
            ready = tmp_path / "ready"
            running = await in_tmux(
                SYSTEM,
                spawned_terminals(SYSTEM),
                KERNEL,
                real_tmux,
                station,
                PLAN,
                ["/bin/sh", "-c", f"trap 'exit 7' HUP; touch {ready}; while :; do sleep 0.05; done"],
                workspace,
            )
            await watch.until(ready.exists)
            _ = await tmux.attach(brain_session(station.config_dir))
            await running.stop()
            # Stopped by hands, with the status what it ran ended with as the hangup reached it.
            assert running.exit.result() == StoppedByHands(FritterEnded(Exited(7)))
            assert session_gone(brain_session(station.config_dir))
    finally:
        shutil.rmtree(workspace)


@pytest.mark.outside
async def test_a_brain_that_ignores_its_hangup_is_killed_once_its_grace_runs_out_its_session_already_gone(
    tmp_path: Path, watch: Watch
) -> None:
    clock = VirtualClock()
    station = stationed(tmp_path)
    workspace = Path(tempfile.mkdtemp(dir="/tmp"))
    try:
        ready = tmp_path / "ready"
        # The grace is waited out on `clock`, which the test moves once the session is gone. What fritter runs, on a
        # terminal of its own outside the pane's group, ignores the hangup too, and ends once fritter is gone.
        running = await in_tmux(
            clock,
            spawned_terminals(SYSTEM),
            KERNEL,
            real_tmux,
            station,
            PLAN,
            ["/bin/sh", "-c", f"trap '' HUP; touch {ready}; while kill -0 $PPID 2>/dev/null; do sleep 0.05; done"],
            workspace,
        )
        await watch.until(ready.exists)
        group = running.pane_pid
        members = await _group(group)
        stopping = asyncio.ensure_future(running.stop())
        await clock.scheduled(STOP_SECONDS)
        assert (
            session_gone(brain_session(station.config_dir)),
            stopping.done(),
            _gone(group),
        ) == (True, False, False)
        clock.advance(STOP_SECONDS)
        await stopping
        assert running.exit.result() == KilledByHands()
        _ = await asyncio.gather(*(watch.exited(pid) for pid in members))
    finally:
        shutil.rmtree(workspace)


@pytest.mark.outside
async def test_a_pane_whose_process_fails_as_it_starts_is_heard_to_end_at_once_as_never_having_run(
    tmp_path: Path,
) -> None:
    station = stationed(tmp_path)
    workspace = Path(tempfile.mkdtemp(dir="/tmp"))
    started = tmp_path / "started"
    try:
        # Its stderr a directory: the pane's launch fails at its first step, putting its stderr there, before its Python
        # starts, so before it takes the claim or writes a word anywhere hands reads.
        (workspace / pane.ERR).mkdir()
        running = await in_tmux(
            SYSTEM,
            spawned_terminals(SYSTEM),
            KERNEL,
            real_tmux,
            station,
            PLAN,
            ["/bin/sh", "-c", f"touch {started}"],
            workspace,
        )
        assert await running.exit == NeverRan()
        await running.stop()
        assert (
            started.exists(),
            session_gone(brain_session(station.config_dir)),
        ) == (False, True)
    finally:
        shutil.rmtree(workspace)


@pytest.mark.outside
async def test_a_lifeline_killed_under_the_brain_is_said_and_the_brain_runs_on_until_its_stop(
    tmp_path: Path, errors: list[str], watch: Watch
) -> None:
    station = stationed(tmp_path)
    workspace = Path(tempfile.mkdtemp(dir="/tmp"))
    async with AsyncExitStack() as held:
        _ = held.callback(shutil.rmtree, workspace)
        ready = tmp_path / "ready"
        running = await in_tmux(
            SYSTEM,
            spawned_terminals(SYSTEM),
            KERNEL,
            real_tmux,
            station,
            PLAN,
            ["/bin/sh", "-c", f"trap 'exit 7' HUP; touch {ready}; while :; do sleep 0.05; done"],
            workspace,
        )
        # Once the test has killed its lifeline, nothing but the brain's stop ends its session: stopped however the test
        # ends.
        _ = held.push_async_callback(running.stop)
        await watch.until(ready.exists)
        found = await lifeline_pid(workspace)
        # Rung as the brain says it lost the lifeline, which it records first.
        rung = logger.add(lambda _message: watch.ring(), level="ERROR", filter="hands")
        try:
            os.kill(found, signal.SIGKILL)
            await watch.until(lambda: running.lifeline_lost is not None)
        finally:
            logger.remove(rung)
        assert taken(errors) == [
            "the lifeline of the brain's session was ended by SIGKILL: hands' end, a crash among them, no longer ends the brain's session"
        ]
        assert (
            running.lifeline_lost,
            running.exit.done(),
            tmux_at("has-session", "-t", f"={brain_session(station.config_dir)}").returncode,
        ) == ("was ended by SIGKILL", False, 0)
        await running.stop()
        assert running.exit.result() == StoppedByHands(FritterEnded(Exited(7)))


@pytest.mark.outside
async def test_a_pane_tmux_makes_after_hands_took_the_claim_ends_never_having_started_fritter(
    tmp_path: Path, watch: Watch
) -> None:
    workspace = Path(tempfile.mkdtemp(dir="/tmp"))
    started = tmp_path / "started"
    try:
        process.ready_workspace(workspace, pane.PaneCommand(["/bin/sh", "-c", f"touch {started}"], dict(os.environ)))
        # hands ended the brain, taking the claim, before tmux made the session it had been asked for.
        assert pane.claim(workspace, pane.Taker.HANDS)
        made = tmux_at(
            "new-session",
            "-d",
            "-P",
            "-F",
            "#{pane_pid}",
            "-s",
            "late",
            *process.pane_launch(workspace),
        )
        assert made.returncode == 0, made.stderr
        await watch.exited(int(made.stdout))
        assert (
            started.exists(),
            (workspace / pane.FRITTER).exists(),
            (workspace / pane.Told.STATUS).exists(),
            (workspace / pane.ERR).read_text(),
        ) == (False, False, False, "")
    finally:
        shutil.rmtree(workspace)


@pytest.mark.outside
async def test_the_brains_pane_has_none_of_the_tmux_servers_own_environment_and_the_terminal_tmux_gives_it(
    tmp_path: Path,
) -> None:
    # The test's server holds a key in its environment, as a server the user started holds theirs; the brain is given only
    # what environment() keeps, and what tmux gives each pane of its terminal (pane.TMUX_GIVEN), never hands' own.
    holder = tmux_at("new-session", "-d", "-s", "theirs", "-e", "ANTHROPIC_API_KEY=theirs", "sleep 60")
    assert holder.returncode == 0, holder.stderr
    tmux_at("set-environment", "-g", "ANTHROPIC_API_KEY", "theirs")
    station = stationed(tmp_path)
    workspace = Path(tempfile.mkdtemp(dir="/tmp"))
    try:
        seen = tmp_path / "seen"
        running = await in_tmux(
            SYSTEM,
            spawned_terminals(SYSTEM),
            KERNEL,
            real_tmux,
            station,
            PLAN,
            [
                "/bin/sh",
                "-c",
                f'printf "%s" "${{ANTHROPIC_API_KEY-unset}} $CLAUDE_CONFIG_DIR $TERM $TMUX_PANE" > {seen}',
            ],
            workspace,
        )
        try:
            assert await running.exit == FritterEnded(Exited(0))
        finally:
            # Its lifeline runs until the brain's stop.
            await running.stop()
        terminal = tmux_at("show-options", "-gv", "default-terminal").stdout.strip()
        assert re.fullmatch(rf"unset {re.escape(str(tmp_path / 'brain'))} {re.escape(terminal)} %\d+", seen.read_text())
    finally:
        tmux_at("kill-session", "-t", "=theirs")
        tmux_at("set-environment", "-gu", "ANTHROPIC_API_KEY")
        shutil.rmtree(workspace)


def modes(workspace: Path) -> dict[str, int]:
    """The mode of each file in `workspace`, by its name: never the claim's, a symbolic link, which holds no more than whose
    it is."""
    return {each.name: stat.S_IMODE(each.stat().st_mode) for each in workspace.iterdir() if not each.is_symlink()}


@pytest.mark.outside
async def test_each_file_hands_and_the_brains_pane_write_in_its_workspace_is_its_users_alone(tmp_path: Path) -> None:
    workspace = Path(tempfile.mkdtemp(dir="/tmp"))
    try:
        running = await in_tmux(
            SYSTEM,
            spawned_terminals(SYSTEM),
            KERNEL,
            real_tmux,
            stationed(tmp_path),
            PLAN,
            ["/usr/bin/true"],
            workspace,
        )
        try:
            assert await running.exit == FritterEnded(Exited(0))
        finally:
            await running.stop()
        assert modes(workspace) == dict.fromkeys(
            [pane.ERR, pane.COMMAND, pane.FRITTER, pane.Told.STATUS, pane.STOPPING, lifeline.ARMED, lifeline.SCRIPT],
            pane.PRIVATE,
        )
    finally:
        shutil.rmtree(workspace)


# Each run by the test it is named for, in a process of its own: a hands that dies, and loops that end as it starts.
FIXTURES = Path(__file__).resolve().parent / "fixtures"


@pytest.mark.outside
@pytest.mark.usefixtures("fake_claude")
@pytest.mark.parametrize("attached", [False, True])
async def test_a_hands_that_dies_without_stopping_its_brain_leaves_nothing_of_it_running_whether_or_not_a_person_is_attached(
    tmp_path: Path, attached: bool, watch: Watch
) -> None:
    temp = Path(tempfile.mkdtemp(dir="/tmp"))  # short: the sockets in it are held to the unix socket path limit
    pids: list[int] = []

    def alive(pid: int) -> bool:
        try:
            os.kill(pid, 0)
        except (ProcessLookupError, PermissionError):  # gone, or the pid is now another user's
            return False
        return True

    async with own_tmux() as tmux:
        launched = launch(tmp_path)
        session = brain_session(launched.station.config_dir)
        hands = await asyncio.create_subprocess_exec(
            sys.executable,
            str(FIXTURES / "brain_dies.py"),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env={**os.environ, "TMPDIR": str(temp)},
        )
        assert hands.stdin is not None
        assert hands.stdout is not None
        assert hands.stderr is not None
        try:
            hands.stdin.write(pickle.dumps(launched))
            await hands.stdin.drain()
            pids = [int(pid) for pid in (await hands.stdout.readline()).split()]
            assert pids, (await hands.stderr.read()).decode()
            if attached:
                # A person attached to the brain as hands dies: the session ends all the same.
                _ = await tmux.attach(session)
            hands.stdin.write(b"\n")
            hands.stdin.close()
            assert await hands.wait() == 0
            _ = await asyncio.gather(*(watch.exited(pid) for pid in pids))
            await tmux.bell.until(lambda: session_gone(session))
            # Its lifeline, at hands' end, found the claim the pane's, which went on to start fritter, and left it so.
            claimed = await asyncio.to_thread(
                lambda: [os.readlink(workspace / pane.Told.CLAIMED) for workspace in temp.glob("hands-brain-*")]
            )
            assert claimed == [pane.Taker.PANE]
        finally:
            # Whatever failed, nothing it started outlives the test: killing a hands that hangs is itself its brain's
            # hangup.
            if hands.returncode is None:
                hands.kill()
                _ = await hands.wait()
            for pid in filter(alive, pids):
                os.kill(pid, signal.SIGKILL)
            shutil.rmtree(temp)


@pytest.mark.outside
async def test_a_hands_that_dies_before_it_asks_for_the_session_leaves_the_claim_to_its_lifeline_and_no_pane_runs_fritter(
    tmp_path: Path, watch: Watch
) -> None:
    workspace = Path(tempfile.mkdtemp(dir="/tmp"))
    err = tmp_path / lifeline.ERR
    ended = tmp_path / "ended"
    started = tmp_path / "started"
    hands = await asyncio.create_subprocess_exec(
        sys.executable,
        str(FIXTURES / "lifeline_dies.py"),
        str(workspace),
        str(err),
        "/usr/bin/touch",
        str(ended),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert hands.stdin is not None
    assert hands.stdout is not None
    assert hands.stderr is not None
    try:
        assert await hands.stdout.readline() == b"armed\n", (await hands.stderr.read()).decode()
        found = await lifeline_pid(workspace)
        lifeline_ended = watch.exited(found)
        hands.stdin.write(b"\n")
        hands.stdin.close()
        assert await hands.wait() == 0
        await lifeline_ended
        # The pane of a session tmux makes after hands' end, from a request hands sent before it.
        process.ready_workspace(workspace, pane.PaneCommand(["/bin/sh", "-c", f"touch {started}"], dict(os.environ)))
        late = await asyncio.create_subprocess_exec(*process.pane_launch(workspace))
        assert await late.wait() == 0
        assert (os.readlink(workspace / pane.Told.CLAIMED), ended.exists(), err.read_text(), started.exists()) == (
            pane.Taker.LIFELINE,
            True,
            "",
            False,
        )
    finally:
        # Whatever failed, the lifeline outlives no test: hands' end is its own.
        if hands.returncode is None:
            hands.kill()
            _ = await hands.wait()
        shutil.rmtree(workspace)


@pytest.mark.outside
async def test_a_fritter_that_cannot_be_run_is_refused_with_how_it_ended_and_what_its_launch_said(
    tmp_path: Path, fake_claude: Path, fritter: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    unrunnable = tmp_path / "fritter"
    shutil.copy(fritter, unrunnable)
    unrunnable.chmod(0o644)
    monkeypatch.setattr(wrapper, "PACKAGED", unrunnable)
    with pytest.raises(
        Unstartable,
        match=rf"^the brain's pane could not start fritter while .*; its stderr: fritter could not be started: \[Errno 13\] Permission denied: '{re.escape(str(unrunnable))}'$",
    ):
        await launched_brain(SYSTEM, launch(tmp_path), lambda _entry: None)


@pytest.mark.outside
@pytest.mark.usefixtures("fake_claude")
async def test_a_brain_whose_environment_no_program_can_be_handed_is_refused_never_saying_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = "sk-ant-oat01-secret"

    def entrypoint(_account: Account) -> dict[str, str]:
        # A NUL, which no variable of a program's can hold, in what holds the brain's credentials.
        return {"CLAUDE_CODE_OAUTH_TOKEN": f"{secret}\0"}

    monkeypatch.setattr("hands.brain.process.entrypoint", entrypoint)
    with pytest.raises(
        Unstartable,
        match=r"^the brain's pane could not start fritter while .*; its stderr: fritter could not be started: embedded null byte$",
    ) as refused:
        await launched_brain(SYSTEM, launch(tmp_path), lambda _entry: None)
    assert secret not in str(refused.value)


@pytest.mark.outside
async def test_a_brain_that_never_turns_its_input_on_is_refused_saying_what_it_waited_for_and_left_not_running(
    tmp_path: Path, fake_claude: Path, monkeypatch: pytest.MonkeyPatch, watch: Watch
) -> None:
    monkeypatch.setattr("hands.brain.process.START_SECONDS", 1.0)
    began = tmp_path / "began"
    await asyncio.to_thread(fake_claude.write_text, f"#!/bin/sh\ntouch {began}\necho stuck on a screen\nsleep 30\n")
    # The start's second runs from when its Claude Code began: on a loaded machine a second can pass before fritter has
    # started it, and the refusal would say fritter had not started the brain.
    with pytest.raises(
        Unstartable, match=r"(?s)^the brain had not turned its input on \(.*bracketed paste.*\) after 1s"
    ) as unstartable:
        await launched_brain(Held(began.exists), launch(tmp_path), lambda _entry: None)
    assert "stuck on a screen" not in str(unstartable.value)
    await none_running(watch, tmp_path)


@pytest.mark.outside
async def test_a_conversation_the_brain_cannot_come_up_in_is_let_go_so_the_next_start_begins_from_scratch(
    tmp_path: Path, fake_claude: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("hands.brain.process.START_SECONDS", 1.0)
    # As Claude Code does with a transcript it cannot read.
    await asyncio.to_thread(fake_claude.write_text, "#!/bin/sh\necho No conversation found with session ID: c1\n")
    brain = tmp_path / "brain"
    brain.mkdir()
    (brain / "conversation").write_text("c1\n")
    transcript(brain, "c1")
    recorded: list[Entry] = []
    # The start's second runs from when hands has seen the brain end, so on a loaded machine its bound never runs out first.
    panes: list[InTmux] = []

    async def recording(
        clock: Clock,
        pseudoterminals: Pseudoterminals,
        processes: Processes,
        terminals_in: Callable[[Mapping[str, str]], Terminals],
        station: Station,
        account: Account,
        argv: Sequence[str],
        workspace: Path,
    ) -> InTmux:
        panes.append(await in_tmux(clock, pseudoterminals, processes, terminals_in, station, account, argv, workspace))
        return panes[-1]

    monkeypatch.setattr("hands.brain.process.in_tmux", recording)
    with pytest.raises(Unstartable, match=r"^the brain exited 0 while "):
        await launched_brain(
            Held(lambda: bool(panes) and panes[0].exit.done()),
            replace(launch(tmp_path), conversation=conversation(brain, SessionId("n1"))),
            recorded.append,
        )
    [launched] = events(recorded, "brain.launch")
    assert (launched.outcome, launched.facts["conversation"], launched.facts["let_go"]) == ("failed", "resumed", "c1")
    assert conversation(brain, SessionId("n2")) == Fresh(SessionId("n2"), None)


@pytest.mark.outside
def test_a_brain_with_no_login_is_refused_naming_the_command(
    tmp_path: Path, fake_claude: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert logged_in(spawned_on(SYSTEM), fake_claude, tmp_path / "brain", Direct(), os.environ) == Account(
        "claude.ai", "brain@example.com"
    )
    monkeypatch.setenv("LOGGED_IN", "0")
    with pytest.raises(NotLoggedIn, match="`hands login` gives it one"):
        logged_in(spawned_on(SYSTEM), fake_claude, tmp_path / "brain", Direct(), os.environ)


def logins(home: Path) -> list[tuple[str, dict[str, object]]]:
    """Each `hands login`'s event in the audit log of `home`, as its outcome and its facts."""
    events = (json.loads(line) for line in segment(home / "audit", 0).read_text().splitlines())
    return [
        (event["outcome"], event["facts"])
        for event in events
        if event["type"] == "WideEvent" and event["event"] == "brain.login"
    ]


@pytest.mark.outside
def test_hands_login_sets_a_new_brain_home_up_with_its_settings_then_claude_codes_first_run_where_the_brain_runs(
    tmp_path: Path, fake_claude: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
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
    assert main_on_fakes(["--home", str(home), "login"], clock=SYSTEM, pin=brain_pin, children_on=SpawnedChildren) == 0
    brain = home / "brain"
    assert json.loads((brain / "settings.json").read_text()) == {
        "syncClaudeAiSkills": False,
        "syncClaudeAiPlugins": False,
        "permissions": {"defaultMode": "default"},
    }
    assert isinstance(configdir.runnable(configdir.read(brain, brain_pin, UNMANAGED)), Runnable)
    # Claude Code's own first run, on the brain's settings sources, in the directory the brain runs in, where its screens,
    # the trust of that directory among them, are answered once at this terminal; its settings there before it started,
    # so that it never syncs the account's skills or plugins; with no credential of this shell's beside it.
    assert json.loads((brain / "login.json").read_text()) == {
        "argv": ["--setting-sources", "user"],
        "cwd": str(workdir(brain)),
        "settings": True,
        "credentials": [],
    }
    assert (
        capsys.readouterr().out.splitlines()[0] == f"the brain at {brain} is logged in as brain@example.com (claude.ai)"
    )
    assert logins(home) == [
        (
            "ok",
            {
                "asked": "claudeai",
                "settings_written": True,
                "first_run": f"no {brain / '.claude.json'}",
                "account": "claude.ai",
            },
        )
    ]


@pytest.mark.outside
def test_hands_login_on_a_brain_home_logs_it_in_again_leaving_its_settings_as_they_are(
    tmp_path: Path,
    fake_claude: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    brain_pin: pinned.Pin,
) -> None:
    monkeypatch.setenv("LOGGED_IN", "0")
    brain = tmp_path / "brain"
    said = b'{"permissions": {"allow": ["Bash(lit:*)"], "defaultMode": "acceptEdits"},\n "syncClaudeAiSkills": false, "syncClaudeAiPlugins": false}'
    onboard(brain, said)
    assert (
        main_on_fakes(["--home", str(tmp_path), "login"], clock=SYSTEM, pin=brain_pin, children_on=SpawnedChildren) == 0
    )
    assert (brain / "settings.json").read_bytes() == said
    assert json.loads((brain / "login.json").read_text())["argv"] == ["auth", "login", "--claudeai"]
    assert capsys.readouterr().out.splitlines() == [
        f"the brain at {brain} is logged in as brain@example.com (claude.ai)",
        "a hands already running started its brain on the login before: restart it to start the brain on this one",
    ]
    assert logins(tmp_path) == [
        (
            "ok",
            {
                "asked": "claudeai",
                "settings_written": False,
                "first_run": None,
                "account": "claude.ai",
            },
        )
    ]


@pytest.mark.outside
def test_hands_login_on_a_brain_home_claude_code_never_finished_its_first_run_on_runs_it(
    tmp_path: Path, fake_claude: Path, monkeypatch: pytest.MonkeyPatch, brain_pin: pinned.Pin
) -> None:
    monkeypatch.setenv("LOGGED_IN", "0")
    # What `claude auth status` leaves, asked by a `hands run` before any `hands login`: its state, and no onboarding.
    brain = tmp_path / "brain"
    (brain / ".claude.json").write_text("{}")
    assert (
        main_on_fakes(["--home", str(tmp_path), "login"], clock=SYSTEM, pin=brain_pin, children_on=SpawnedChildren) == 0
    )
    assert json.loads((brain / "login.json").read_text())["argv"] == ["--setting-sources", "user"]
    assert isinstance(configdir.runnable(configdir.read(brain, brain_pin, UNMANAGED)), Runnable)
    assert logins(tmp_path) == [
        (
            "ok",
            {
                "asked": "claudeai",
                "settings_written": True,
                "first_run": f"its onboarding unfinished; {brain.resolve() / 'cwd'} untrusted",
                "account": "claude.ai",
            },
        )
    ]


@pytest.mark.outside
def test_hands_login_on_a_brain_home_whose_directory_claude_code_was_never_told_to_trust_runs_its_first_run(
    tmp_path: Path, fake_claude: Path, monkeypatch: pytest.MonkeyPatch, brain_pin: pinned.Pin
) -> None:
    monkeypatch.setenv("LOGGED_IN", "0")
    # Onboarded, then quit at the trust screen: the brain would start on that screen.
    onboard(tmp_path / "brain", trusted=False)
    assert (
        main_on_fakes(["--home", str(tmp_path), "login"], clock=SYSTEM, pin=brain_pin, children_on=SpawnedChildren) == 0
    )
    assert json.loads((tmp_path / "brain" / "login.json").read_text())["argv"] == ["--setting-sources", "user"]
    assert logins(tmp_path)[0][1]["first_run"] == f"{(tmp_path / 'brain' / 'cwd').resolve()} untrusted"


@pytest.mark.outside
def test_hands_login_on_a_brain_home_whose_state_claude_code_cannot_have_written_runs_its_first_run(
    tmp_path: Path, fake_claude: Path, monkeypatch: pytest.MonkeyPatch, brain_pin: pinned.Pin
) -> None:
    monkeypatch.setenv("LOGGED_IN", "0")
    onboard(tmp_path / "brain")
    (tmp_path / "brain" / ".claude.json").write_text("[]")
    assert (
        main_on_fakes(["--home", str(tmp_path), "login"], clock=SYSTEM, pin=brain_pin, children_on=SpawnedChildren) == 0
    )
    assert json.loads((tmp_path / "brain" / "login.json").read_text())["argv"] == ["--setting-sources", "user"]
    assert str(logins(tmp_path)[0][1]["first_run"]).startswith(f"{tmp_path / 'brain' / '.claude.json'} unreadable: ")


@pytest.mark.outside
def test_hands_login_whose_first_run_was_quit_before_its_last_screen_exits_1_saying_so(
    tmp_path: Path,
    fake_claude: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    brain_pin: pinned.Pin,
) -> None:
    monkeypatch.setenv("LOGGED_IN", "0")
    monkeypatch.setenv("LOGIN_UNANSWERED", "1")
    assert (
        main_on_fakes(["--home", str(tmp_path), "login"], clock=SYSTEM, pin=brain_pin, children_on=SpawnedChildren) == 1
    )
    assert (
        capsys.readouterr().err
        == f"hands login: the brain has not been through Claude Code's first screens (no {tmp_path / 'brain' / '.claude.json'}): `hands login` answers them\n"
    )


def test_hands_login_on_a_brain_whose_settings_would_sync_its_accounts_skills_runs_no_claude_code(
    tmp_path: Path, fake_claude: Path, capsys: pytest.CaptureFixture[str], brain_pin: pinned.Pin
) -> None:
    onboard(tmp_path / "brain", b'{"permissions": {"defaultMode": "default"}}')
    assert main_on_fakes(["--home", str(tmp_path), "login"], clock=SYSTEM, pin=brain_pin) == 1
    assert not (tmp_path / "brain" / "login.json").exists()
    assert "its account's syncClaudeAiSkills and syncClaudeAiPlugins" in capsys.readouterr().err


@pytest.mark.outside
def test_hands_login_after_a_first_run_that_failed_runs_it_again(
    tmp_path: Path, fake_claude: Path, monkeypatch: pytest.MonkeyPatch, brain_pin: pinned.Pin
) -> None:
    monkeypatch.setenv("LOGGED_IN", "0")
    monkeypatch.setenv("LOGIN_EXIT", "130")
    assert (
        main_on_fakes(["--home", str(tmp_path), "login"], clock=SYSTEM, pin=brain_pin, children_on=SpawnedChildren) == 1
    )
    monkeypatch.delenv("LOGIN_EXIT")
    assert (
        main_on_fakes(["--home", str(tmp_path), "login"], clock=SYSTEM, pin=brain_pin, children_on=SpawnedChildren) == 0
    )
    assert json.loads((tmp_path / "brain" / "login.json").read_text())["argv"] == ["--setting-sources", "user"]
    assert [outcome for outcome, _ in logins(tmp_path)] == ["failed", "ok"]


def test_hands_login_on_a_brain_path_that_is_no_directory_exits_1_saying_so(
    tmp_path: Path, fake_claude: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "brain").write_text("")
    assert main_on_fakes(["--home", str(tmp_path), "login"], clock=SYSTEM) == 1
    assert capsys.readouterr().err.startswith(f"hands login: [Errno 17] File exists: '{tmp_path / 'brain'}'")


@pytest.mark.outside
def test_hands_login_console_logs_a_brain_in_with_an_anthropic_console_key(
    tmp_path: Path,
    fake_claude: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    brain_pin: pinned.Pin,
) -> None:
    monkeypatch.setenv("LOGGED_IN", "0")
    onboard(tmp_path / "brain")
    assert (
        main_on_fakes(
            ["--home", str(tmp_path), "login", "--console"], clock=SYSTEM, pin=brain_pin, children_on=SpawnedChildren
        )
        == 0
    )
    assert json.loads((tmp_path / "brain" / "login.json").read_text())["argv"] == ["auth", "login", "--console"]
    assert (
        capsys.readouterr().out.splitlines()[0]
        == f"the brain at {tmp_path / 'brain'} is logged in as brain@example.com (api_key)"
    )
    assert logins(tmp_path) == [
        (
            "ok",
            {
                "asked": "console",
                "settings_written": False,
                "first_run": None,
                "account": "api_key",
            },
        )
    ]


@pytest.mark.outside
@pytest.mark.parametrize(
    ("method", "account"),
    [
        ("api_key", Account("api_key", "brain@example.com", "/login managed key")),
        ("oauth_token", Account("oauth_token", None)),
    ],
)
def test_a_brain_on_any_anthropic_login_starts(
    tmp_path: Path, fake_claude: Path, monkeypatch: pytest.MonkeyPatch, method: str, account: Account
) -> None:
    monkeypatch.setenv("AUTH_METHOD", method)
    assert logged_in(spawned_on(SYSTEM), fake_claude, tmp_path / "brain", Direct(), os.environ) == account


@pytest.mark.outside
def test_hands_login_that_leaves_the_brain_on_another_login_than_asked_exits_1_naming_both(
    tmp_path: Path,
    fake_claude: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    brain_pin: pinned.Pin,
) -> None:
    monkeypatch.setenv("LOGGED_IN", "0")
    # A token its settings.json sets ahead of the plan `claude auth login` made.
    monkeypatch.setenv("AUTH_METHOD", "oauth_token")
    onboard(tmp_path / "brain")
    assert (
        main_on_fakes(["--home", str(tmp_path), "login"], clock=SYSTEM, pin=brain_pin, children_on=SpawnedChildren) == 1
    )
    assert (
        capsys.readouterr().err
        == "hands login: Claude Code reported oauth_token. Hands needs claude.ai.\n"
    )
    assert [(outcome, facts["asked"]) for outcome, facts in logins(tmp_path)] == [("failed", "claudeai")]


@pytest.mark.outside
def test_a_billing_mismatch_keeps_the_holder_out_of_both_login_and_command_events(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, brain_pin: pinned.Pin
) -> None:
    monkeypatch.setenv("AUTH_METHOD", "api_key")
    onboard(tmp_path / "brain")
    assert main_on_fakes(["--home", str(tmp_path), "login"], clock=SYSTEM, pin=brain_pin, children_on=SpawnedChildren) == 1
    audit = segment(tmp_path / "audit", 0).read_text()
    assert "brain@example.com" not in audit
    assert "Claude Code reported api_key" in audit


@pytest.mark.outside
def test_hands_login_on_a_brain_whose_settings_set_a_key_claude_code_never_asked_about_runs_its_first_run(
    tmp_path: Path, fake_claude: Path, monkeypatch: pytest.MonkeyPatch, brain_pin: pinned.Pin
) -> None:
    monkeypatch.setenv("LOGGED_IN", "0")
    monkeypatch.setenv("AUTH_METHOD", "api_key")
    brain = tmp_path / "brain"
    onboard(
        brain,
        b'{"syncClaudeAiSkills": false, "syncClaudeAiPlugins": false, "env": {"ANTHROPIC_API_KEY": "sk-ant-api03-0123456789abcdefghijklmn"}}',
    )
    # The brain would start on Claude Code's screen asking whether to use the key, with nobody at its keyboard.
    assert configdir.unanswered(configdir.read(brain, brain_pin, UNMANAGED)) == (
        f"the API key {brain / 'settings.json'} sets unanswered",
    )
    assert (
        main_on_fakes(
            ["--home", str(tmp_path), "login", "--console"], clock=SYSTEM, pin=brain_pin, children_on=SpawnedChildren
        )
        == 0
    )
    assert json.loads((brain / "login.json").read_text())["argv"] == ["--setting-sources", "user"]
    assert configdir.unanswered(configdir.read(brain, brain_pin, UNMANAGED)) == ()


@pytest.mark.outside
def test_a_brain_reaching_claude_through_a_cloud_provider_is_refused_naming_it(
    tmp_path: Path, fake_claude: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("API_PROVIDER", "bedrock")
    with pytest.raises(NotLoggedIn, match="through bedrock, not the Anthropic API hands' proxy forwards to"):
        logged_in(spawned_on(SYSTEM), fake_claude, tmp_path / "brain", Direct(), os.environ)


@pytest.mark.outside
@pytest.mark.parametrize(
    ("onboarded", "said"),
    [(False, "the brain's first run of Claude Code exited 3"), (True, "`claude auth login` for the brain exited 3")],
    ids=["first", "again"],
)
def test_hands_login_that_claude_code_fails_exits_1_saying_so(
    tmp_path: Path,
    fake_claude: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    onboarded: bool,
    said: str,
    brain_pin: pinned.Pin,
) -> None:
    monkeypatch.setenv("LOGIN_EXIT", "3")
    if onboarded:
        onboard(tmp_path / "brain")
    assert (
        main_on_fakes(["--home", str(tmp_path), "login"], clock=SYSTEM, pin=brain_pin, children_on=SpawnedChildren) == 1
    )
    assert capsys.readouterr().err == f"hands login: {said}\n"
    assert logins(tmp_path) == [("failed", {"asked": "claudeai", "settings_written": not onboarded})]
    # The command fails saying why, in the words it said it.
    [command] = [
        event
        for event in map(json.loads, segment(tmp_path / "audit", 0).read_text().splitlines())
        if event.get("event") == "hands.command"
    ]
    assert command["error"] == f"exited 1: {said}"


def test_the_brain_config_is_one_line_of_json_naming_only_hands() -> None:
    server = McpServer(url="http://127.0.0.1:9/mcp", token="t", runner=None)
    assert json.loads(server.config()) == {
        "mcpServers": {
            "hands": {"type": "http", "url": "http://127.0.0.1:9/mcp", "headers": {"Authorization": "Bearer t"}}
        }
    }


async def test_the_summariser_under_the_brain_asks_the_turn_as_a_side_question_within_its_time_and_says_a_failed_one() -> (
    None
):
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
async def test_the_run_starts_the_brain_beside_hands_mcp_server(
    tmp_path: Path, fake_claude: Path, errors: list[str], watch: Watch
) -> None:
    recorded: list[Entry] = []
    wire = Wire(SYSTEM, lambda _observed: None)
    store = SummaryStore(Summaries(tmp_path / "summaries.db"))
    refocus = Refocus(new_sessions(clock=SYSTEM, record=recorded.append), Home(tmp_path), recorded.append)

    claude = VoiceConfig(
        llm=ClaudeCodeBackend(
            model="claude-sonnet-5-5",
            config_dir=tmp_path / "brain",
            account=Account("claude.ai", "brain@example.com"),
            brain=Runnable(PinnedClaude(faked(tmp_path), pinned.PIN.version), None),
        ),
        voice=voicechoice.DEFAULT,
    )
    async with mind(
        SYSTEM,
        spawned_brain,
        claude,
        [tool(echo)],
        BrainDoor({}, (), Home(tmp_path / "hands"), lambda: None, Switches(Player(lambda _entry: None))),
        lambda: "",
        unread,
        lambda: "screen",
        lambda: "push-to-talk",
        refocus,
        THROUGH,
        wire,
        store,
        tmp_path / "audit",
        "hands",
        recorded.append,
        os.environ,
        never_barged_in,
        Attention,
        Carried(None).newest,
    ) as minded:
        assert isinstance(minded.llm, BrainStage)
        assert [watch.name for watch in minded.watches] == ["the brain", "the brain's turns", "the brain's context"]
        # The brain is behind the proxy, so it is given its usage read off the wire.
        assert list(minded.llm._tools) == ["mcp__hands__echo", "mcp__hands__context_usage"]
        [launched] = events(recorded, "brain.launch")
        assert (launched.facts["cwd"], launched.facts["account"]) == (
            tmp_path / "brain" / "cwd",
            "claude.ai",
        )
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
    async with mind(
        SYSTEM,
        spawned_brain,
        claude,
        [tool(echo)],
        BrainDoor({}, (), Home(tmp_path / "hands"), lambda: None, Switches(Player(lambda _entry: None))),
        lambda: "",
        unread,
        lambda: "screen",
        lambda: "push-to-talk",
        refocus,
        THROUGH,
        wire,
        store,
        tmp_path / "audit",
        "hands",
        recorded.append,
        os.environ,
        never_barged_in,
        Attention,
        Carried(None).newest,
    ) as minded:
        # Its usage is heard under the session it resumed, not one begun for it.
        wire.observe(Sent("x", SessionId(str(launched.facts["session"])), MainTurn(None), None, {}))
        # A request offering no tools at all is one without hands', and says so.
        assert taken(errors) == [
            "the brain's turn went to the model without hands' tools: it did not connect to hands' MCP server (())"
        ]
        wire.observe(Heard("x", MessageStarted("msg_x", "claude-sonnet-5", {"input_tokens": 7, "output_tokens": 1})))
        assert isinstance(minded.llm, BrainStage)
        reported = await minded.llm._tools["mcp__hands__context_usage"].tool.body()
        assert result_of(reported)["in_context_tokens"] == 8
    [_, again] = events(recorded, "brain.launch")
    assert (again.facts["session"], again.facts["conversation"]) == (launched.facts["session"], "resumed")


@pytest.mark.outside
async def test_the_brain_is_told_the_personality_the_run_was_configured_with(tmp_path: Path) -> None:
    recorded: list[Entry] = []
    store = SummaryStore(Summaries(tmp_path / "summaries.db"))
    refocus = Refocus(new_sessions(clock=SYSTEM, record=recorded.append), Home(tmp_path), recorded.append)
    launched: list[Launch] = []

    async def starting(launch: Launch, _session: BrainSession, _clock: Clock, _record: Record) -> BrainUp:
        launched.append(launch)
        raise Unstartable("seen")

    def minding(llm: ClaudeCodeBackend):
        return mind(
            SYSTEM,
            starting,
            VoiceConfig(llm=llm, voice=voicechoice.DEFAULT, personality="Dry and wry."),
            [],
            BrainDoor({}, (), Home(tmp_path / "hands"), lambda: None, Switches(Player(lambda _entry: None))),
            lambda: "",
            unread,
            lambda: "screen",
            lambda: "push-to-talk",
            refocus,
            THROUGH,
            Wire(SYSTEM, lambda _observed: None),
            store,
            tmp_path / "audit",
            "hands",
            recorded.append,
            os.environ,
            never_barged_in,
            Attention,
            Carried(None).newest,
        )

    with pytest.raises(CannotStart, match=r"^seen$"):
        async with minding(
            ClaudeCodeBackend(
                model="claude-sonnet-5-5",
                config_dir=tmp_path / "brain",
                account=Account("claude.ai", "brain@example.com"),
                brain=Runnable(PinnedClaude(faked(tmp_path), pinned.PIN.version), None),
            )
        ):
            pass
    [launch] = launched
    assert "\n\nDry and wry.\n\n" in launch.instruction


@pytest.mark.outside
async def test_a_brain_that_cannot_start_refuses_the_run_saying_why(tmp_path: Path) -> None:
    recorded: list[Entry] = []
    store = SummaryStore(Summaries(tmp_path / "summaries.db"))
    refocus = Refocus(new_sessions(clock=SYSTEM, record=recorded.append), Home(tmp_path), recorded.append)

    claude = VoiceConfig(
        llm=ClaudeCodeBackend(
            model="claude-sonnet-5-5",
            config_dir=tmp_path / "brain",
            account=Account("claude.ai", "brain@example.com"),
            brain=Runnable(PinnedClaude(faked(tmp_path), pinned.PIN.version), None),
        ),
        voice=voicechoice.DEFAULT,
    )
    # A PATH with no tmux: the pinned claude is the start's preflight's to refuse, before any launch (tests/test_preflight.py).
    with pytest.raises(
        CannotStart,
        match=rf"^tmux cannot end the brain's session at hands' end, so none is made: no tmux is on the PATH {re.escape(str(tmp_path))}$",
    ):
        async with mind(
            SYSTEM,
            spawned_brain,
            claude,
            [],
            BrainDoor({}, (), Home(tmp_path / "hands"), lambda: None, Switches(Player(lambda _entry: None))),
            lambda: "",
            unread,
            lambda: "screen",
            lambda: "push-to-talk",
            refocus,
            THROUGH,
            Wire(SYSTEM, lambda _observed: None),
            store,
            tmp_path / "audit",
            "hands",
            recorded.append,
            {"PATH": str(tmp_path)},
            never_barged_in,
            Attention,
            Carried(None).newest,
        ):
            pass
    # The launch that failed is one event, saying why; no brain ran, so there is no run.
    [launched] = events(recorded, "brain.launch")
    assert launched.outcome == "failed"
    assert launched.error == (
        f"Unstartable: tmux cannot end the brain's session at hands' end, so none is made: no tmux is on the PATH {tmp_path}"
    )
    assert launched.facts["account"] == "claude.ai"
    assert "pid" not in launched.facts
    assert events(recorded, "brain.run") == []


@pytest.mark.outside
async def test_a_hands_built_without_its_fritter_refuses_the_run_naming_the_rebuild(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorded: list[Entry] = []
    store = SummaryStore(Summaries(tmp_path / "summaries.db"))
    refocus = Refocus(new_sessions(clock=SYSTEM, record=recorded.append), Home(tmp_path), recorded.append)
    missing = tmp_path / "package" / "bin" / "fritter"
    monkeypatch.setattr(wrapper, "PACKAGED", missing)

    claude = VoiceConfig(
        llm=ClaudeCodeBackend(
            model="claude-sonnet-5-5",
            config_dir=tmp_path / "brain",
            account=Account("claude.ai", "brain@example.com"),
            brain=Runnable(PinnedClaude(faked(tmp_path), pinned.PIN.version), None),
        ),
        voice=voicechoice.DEFAULT,
    )
    # The words `hands install-fritter` refuses the same hands with.
    refused = f"hands' package carries no fritter at {missing}: install hands again, or in a checkout, `uv sync --reinstall-package hands`"
    with pytest.raises(CannotStart, match=f"^{re.escape(refused)}$"):
        async with mind(
            SYSTEM,
            spawned_brain,
            claude,
            [],
            BrainDoor({}, (), Home(tmp_path / "hands"), lambda: None, Switches(Player(lambda _entry: None))),
            lambda: "",
            unread,
            lambda: "screen",
            lambda: "push-to-talk",
            refocus,
            THROUGH,
            Wire(SYSTEM, lambda _observed: None),
            store,
            tmp_path / "audit",
            "hands",
            recorded.append,
            dict(os.environ),
            never_barged_in,
            Attention,
            Carried(None).newest,
        ):
            pass
    [launched] = events(recorded, "brain.launch")
    assert launched.outcome == "failed"
    assert launched.error == f"Unstartable: {refused}"
    assert launched.facts["account"] == "claude.ai"
    assert "fritter" not in launched.facts
    assert "pid" not in launched.facts
    assert events(recorded, "brain.run") == []


def test_the_brain_is_posted_no_hook_that_says_a_tool_ran() -> None:
    """What a withdrawn brain dialog means rests on this: the brain's model hears a tool run only from these hooks, so a
    dialog it lets go is one Claude Code went on past unanswered, never one whose tool ran (`refused`). A hook added
    here is a decision about that."""
    assert {"PostToolUse", "PostToolUseFailure"}.isdisjoint(BRAIN_HOOKS)


@pytest.mark.outside
@pytest.mark.parametrize(
    "asking", ["ask and wait", "ask twice and wait"], ids=["one dialog held", "two dialogs stacked"]
)
async def test_a_turn_stopped_while_its_dialogs_are_held_refuses_each_with_interrupt_ends_stopped_and_holds_none(
    tmp_path: Path, fake_claude: Path, asking: str, watch: Watch
) -> None:
    recorded: list[Entry] = []
    held: list[Asked] = []
    count = 2 if asking == "ask twice and wait" else 1
    brain = await launched_brain(SYSTEM, launch(tmp_path), watch.after(recorded.append))
    try:
        turn = asyncio.ensure_future(brain.ask(asking, watch.after(held.append)))
        await watch.until(lambda: len(held) == count)
        assert brain.interrupt(brain.answering()) is True
        assert await asyncio.wait_for(turn, 10) == BrainStopped()
        await watch.until(
            lambda: (
                [line for line in typed(tmp_path) if line[0] == "permission"]
                == [["permission", "deny", STOPPED, True]] * count
            )
        )
        assert dialogs(brain) == ()
        assert [await asked.decided() for asked in held] == [DenyAndInterrupt(STOPPED)] * count
        # A yes after the stop answers nothing.
        held[0].settle(Allow())
        assert await held[0].decided() == DenyAndInterrupt(STOPPED)
    finally:
        await brain.stop()
    assert permissions(recorded) == [("p1", "Write", DenyAndInterrupt(STOPPED))] * count


@pytest.mark.outside
async def test_the_turn_typed_after_a_clear_of_what_was_left_running_is_asked_its_permissions(
    tmp_path: Path, fake_claude: Path, watch: Watch
) -> None:
    """The clear's refusal lasts until a prompt starts new work, and the next turn's own prompt is that: its dialog is
    held and put to the user, never refused as the work the clear stopped."""
    held: list[Asked] = []

    def allowed(asked: Asked) -> None:
        held.append(asked)
        asked.settle(Allow())

    brain = await launched_brain(Sleeping(typings_answered(watch, tmp_path)), launch(tmp_path), lambda _entry: None)
    try:
        with pytest.raises(Untaken):
            await brain.ask("garbled", unasked)
        assert await asyncio.wait_for(brain.ask("write", allowed), 10) == BrainAnswered("p2", None)
    finally:
        await brain.stop()
    assert len(held) == 1
    assert ["permission", "allow", "", False] in typed(tmp_path)


@pytest.mark.outside
async def test_a_turn_asked_while_claude_code_still_runs_what_a_stop_did_not_stop_is_never_typed_into_it(
    tmp_path: Path, fake_claude: Path, watch: Watch
) -> None:
    stopping = asyncio.Event()

    async def sleep(seconds: float) -> None:
        await (stopping.wait() if seconds == INTERRUPT_SECONDS else asyncio.sleep(seconds))

    brain = await launched_brain(Sleeping(sleep), launch(tmp_path), lambda _entry: None)
    try:
        asking = asyncio.ensure_future(brain.ask("stuck", unasked))
        await watch.until(lambda: [line[0] for line in typed(tmp_path)] == ["prompt"])
        assert brain.interrupt(brain.answering()) is True
        await watch.until(lambda: [line[0] for line in typed(tmp_path)] == ["prompt", "escape"])
        stopping.set()
        with pytest.raises(StopUnrecorded):
            await asyncio.wait_for(asking, 10)
        stopping.clear()
        # The next turn clears what still runs first, and waits for the clear to take: it never does, so nothing is typed.
        following = asyncio.ensure_future(brain.ask("write", unasked))
        await watch.until(lambda: [line[0] for line in typed(tmp_path)] == ["prompt", "escape", "ctrl_c", "escape"])
        stopping.set()
        with pytest.raises(StopUnrecorded, match="did not stop what hands pressed Escape for"):
            await asyncio.wait_for(following, 10)
    finally:
        await brain.stop()
    assert [line[0] for line in typed(tmp_path)].count("prompt") == 1


@pytest.mark.outside
async def test_a_brain_that_exits_while_a_stop_waits_ends_the_turn_gone_not_unrecorded_after_the_bound(
    tmp_path: Path, fake_claude: Path, watch: Watch
) -> None:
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
        await watch.until(lambda: [line[0] for line in typed(tmp_path)] == ["prompt"])
        assert brain.interrupt(brain.answering()) is True
        # Killed once the stop waits out its bound, its Escape answered: a key the fritter dies before answering is
        # refused, and fails the turn as what broke it.
        await asyncio.wait_for(bounded.wait(), 10)
        os.kill(brain.pid, signal.SIGKILL)
        with pytest.raises(BrainGone):
            await asyncio.wait_for(asking, 10)
    finally:
        await brain.stop()


class Held(SystemClock):
    """The machine's clock, held at the time it was first read until `going`, and running from there after: a bound
    taken at that first read is counted from when what a test waits on had begun, however long that took."""

    def __init__(self, going: Callable[[], bool]) -> None:
        self._going = going
        self._held: float | None = None
        self._went: float | None = None

    @override
    def now(self) -> float:
        now = super().now()
        if self._held is None:
            self._held = now
        if self._went is None:
            if not self._going():
                return self._held
            self._went = now
        return self._held + (now - self._went)


class OnlyTheStartRunsOut(Held):
    """The machine's clock held at its first read, on which no wait the launch or its stop makes on the loop runs out but
    the brain's start's, at once as its launch waits on it: each other ends on what it waits for, however long the
    machine takes. Held, the start's wait is a sleep of its whole bound (`Brain.started`); a pace is a sleep under a
    second, run in real time so a poll goes on polling; every other sleep and every timeout is a bound. A wait told wrong
    hangs where it waits, until the suite's timeout. Waits off the loop (`wait_on`, `sleep_blocking`) and `call_at` keep the
    machine's time, and nothing this test asserts waits on them.

    [LAW:no-ambient-temporal-coupling] exception: no Clock says what a wait is for, so this one tells a wait by its length,
    as the file's other stand-in rigs do; the brain's launch on a fake terminal and the test's VirtualClock retires them
    (promptctl-testing-c3u.fhu)."""

    def __init__(self) -> None:
        super().__init__(lambda: False)

    @override
    def sleep(self, seconds: float) -> asyncio.Future[None]:
        if math.isclose(seconds, process.START_SECONDS):
            return super().sleep(0)
        if seconds < 1.0:
            return super().sleep(seconds)
        # Never out: its wait ends on what it waits for, which cancels this.
        return asyncio.get_running_loop().create_future()

    @override
    def timeout(self, seconds: float | None) -> Timeout:
        return super().timeout(None)


class Sleeping(SystemClock):
    """The machine's clock, but its sleeps pass as `sleep` says: a test holds a bound open until what it waits on is
    done, and lets every other sleep run its real time."""

    def __init__(self, sleep: Callable[[float], Awaitable[None]]) -> None:
        self._sleeping = sleep

    @override
    def sleep(self, seconds: float) -> asyncio.Future[None]:
        return asyncio.ensure_future(self._sleeping(seconds))


def taking(take: Callable[[float], Awaitable[None]]) -> Sleeping:
    """The machine's clock, but the brain's bounds, a typing's take and a stop's end, pass as `take` says: every other
    sleep, a look's or a spacing's, runs its real time."""

    async def sleep(seconds: float) -> None:
        await (take(seconds) if seconds in (TAKE_SECONDS, INTERRUPT_SECONDS) else asyncio.sleep(seconds))

    return Sleeping(sleep)


@pytest.mark.outside
async def test_a_clear_at_the_brains_keyboard_moves_it_and_the_next_start_resumes_the_conversation_it_moved_to(
    tmp_path: Path, fake_claude: Path, fritter: Path, watch: Watch
) -> None:
    recorded: list[Entry] = []
    brain = await launched_brain(SYSTEM, launch(tmp_path), watch.after(recorded.append))
    try:
        assert await brain.ask("one", unasked) == BrainAnswered("p1", None)
        # Typed by whoever is at the brain's keyboard: hands types every turn of its own behind a space.
        assert tmux_at("send-keys", "-t", f"={brain_session(tmp_path / 'brain')}:", "/clear", "Enter").returncode == 0
        await watch.until(lambda: len(events(recorded, "brain.session")) == 2)
        assert await brain.ask("two", unasked) == BrainAnswered("p2", None)
    finally:
        await brain.stop()
    started, cleared = events(recorded, "brain.session")
    assert started.facts == {"left": "b1", "entered": "b1", "source": "startup"}
    entered = cleared.facts["entered"]
    assert (cleared.outcome, cleared.facts) == (
        "ok",
        {"left": "b1", "entered": entered, "source": "clear"},
    )
    assert entered != "b1"
    # The next hands to start the brain resumes the conversation it moved to, and its start says it entered it.
    resumed = conversation(tmp_path / "brain", SessionId("n1"))
    assert resumed == Resumed(SessionId(str(entered)))
    again: list[Entry] = []
    brain = await launched_brain(SYSTEM, replace(launch(tmp_path), conversation=resumed), again.append)
    await brain.stop()
    [restarted] = events(again, "brain.session")
    assert restarted.facts == {"left": entered, "entered": entered, "source": "resume"}


@pytest.mark.outside
@pytest.mark.parametrize("starts_after", ["0", "2"], ids=["at once", "2s late in real time"])
async def test_a_launch_whose_claude_code_posts_no_start_fails_naming_it(
    tmp_path: Path, fake_claude: Path, fritter: Path, monkeypatch: pytest.MonkeyPatch, watch: Watch, starts_after: str
) -> None:
    # A start hands never hears is a brain whose conversation hands does not know it is in. Its Claude Code refuses its
    # start before it turns its input on, so by the time hands waits on the start none will come: the bound runs out
    # then, and every wait before it ends on what it waits for. So the verdict is the same however long the machine takes.
    # The bound is shorter than the 2s case's late start, so that case fails if anything of the launch reads the
    # machine's time: its bound would run out first, naming an earlier wait.
    monkeypatch.setattr("hands.brain.process.START_SECONDS", 1.5)
    monkeypatch.setenv("STARTS_AFTER", starts_after)
    monkeypatch.setenv("FAILING_HOOK", "SessionStart")
    recorded: list[Entry] = []
    refused = f"the brain's Claude Code had posted no start of its session after {process.START_SECONDS:g}s"
    with pytest.raises(Unstartable, match=f"^{re.escape(refused)}"):
        await launched_brain(OnlyTheStartRunsOut(), launch(tmp_path), watch.after(recorded.append))
    [launched] = events(recorded, "brain.launch")
    assert launched.outcome == "failed"
    assert "let_go" in launched.facts
    # Apart from the refusal, what its launch left: nothing its stop could not do, by its own account; no session on the
    # server tmux picks from a terminal's environment; and no Claude Code still running.
    # A stop that did all it does says only how it waited, so any other fact its event carries is a step it left
    # undone, named with its reason.
    [shutdown] = events(recorded, "brain.shutdown")
    assert shutdown.facts.keys() <= {"interrupted", "waited_on", "waited_after_exit"}, shutdown.facts
    session = brain_session(tmp_path / "brain")
    assert session_gone(session), f"{session} was left on the terminal's server"
    await none_running(watch, tmp_path)


@pytest.mark.outside
async def test_a_launch_whose_conversation_cannot_be_held_fails_naming_it(
    tmp_path: Path, fake_claude: Path, fritter: Path, monkeypatch: pytest.MonkeyPatch, errors: list[str], watch: Watch
) -> None:
    # The next start would resume a conversation other than the one the brain came up in.
    def unwritable(config_dir: Path, session: SessionId) -> None:
        raise OSError(30, "Read-only file system", str(process.held(config_dir)))

    monkeypatch.setattr(process, "hold", unwritable)
    recorded: list[Entry] = []
    with pytest.raises(Unstartable, match="the brain's conversation b1 could not be held"):
        await launched_brain(SYSTEM, launch(tmp_path), watch.after(recorded.append))
    [moved] = events(recorded, "brain.session")
    assert moved.outcome == "failed"
    [adrift] = taken(errors)
    assert adrift.startswith("the brain is adrift: the brain's conversation b1 could not be held")
    await none_running(watch, tmp_path)
