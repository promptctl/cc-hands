"""The hooks hands' Claude Code plugin installs, and the one number every permission time comes from.

    <hands python> -m hands.sessions.hookconfig > plugin/hooks/hooks.json     # regenerates the plugin's hook file

It is imported by the shim, so it holds only the standard library and hands' data modules.
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass

from hands.core import loopback

# [LAW:single-enforcer] Claude Code kills a PermissionRequest hook after this many seconds. The hooks below declare
# it, and the shim waits as long. It is hands' own choice, a day, so that no answer by voice is ever hurried: hands puts
# no deadline of its own on a session's request, which waits on the user as its dialog on the screen does. Claude Code
# takes any positive number here, and omitted, its own default; a day is well inside the 2^31 ms a JS timer can hold.
PERMISSION_HOOK_TIMEOUT_SECONDS = 86400

# The brain's own dialog is on a terminal nobody sees, so a request of its own must be answered before Claude Code kills
# its hook, or its turn holds at that dialog for good: a deny sent this long before the kill still reaches Claude Code.
REPLY_MARGIN_SECONDS = 5
BRAIN_REPLY_BY_SECONDS = float(PERMISSION_HOOK_TIMEOUT_SECONDS - REPLY_MARGIN_SECONDS)

# Every other hook posts and returns, so a daemon slower than this is reported as unreachable.
POST_TIMEOUT_SECONDS = 2.0

# [LAW:single-enforcer] how long the daemon holds a Stop's hook for the transcript to say whose Stop it is: past the
# second the reducer waits for that record (UNTOLD), and a tail read after it. Past this the hook is let go, and the
# Stop tells its turn once decided, with nothing holding Claude Code. The shim waits that much longer for a Stop.
STOP_HOLD_SECONDS = 1.5
STOP_POST_TIMEOUT_SECONDS = POST_TIMEOUT_SECONDS + STOP_HOLD_SECONDS

# How long a turn typed into the brain has to be taken: a cold start loads the MCP server before the input is read.
TAKE_SECONDS = 30.0
# [LAW:one-source-of-truth] the brain's own hooks, which hands answers in-process and not through the shim. Its prompt
# hook and its Stop's hold are what order the brain's turns (hands.brain.process.ClaudeTurns): a turn's id is heard
# before its first request leaves only while Claude Code waits on the prompt hook, and words queued behind a turn run
# after its telling only while the Stop is held. Each is bounded as a typed turn's take is, the Stop's hold too
# (hands.brain.process.model), and each hook outlives its bound as the shim's Stop does (STOP_POST_TIMEOUT_SECONDS): hands
# judges a hook late by its own clock, which starts after Claude Code's, so Claude Code's must run longer.
BRAIN_POST_TIMEOUT_SECONDS = TAKE_SECONDS + POST_TIMEOUT_SECONDS

# [LAW:one-source-of-truth] the command every hook runs: hands' console script for the shim, so a hook runs the installed
# hands' own interpreter, found on PATH as `hands` itself is.
SHIM_COMMAND = "hands-shim"
# Where the plugin's hook file lives, relative to the plugin root; Claude Code loads it from there unasked.
HOOKS_FILE = "hooks/hooks.json"
# The plugin as Claude Code names it: its name in its .claude-plugin/plugin.json, at the marketplace's name in
# .claude-plugin/marketplace.json.
PLUGIN_ID = "hands@cc-hands"

# [LAW:one-source-of-truth] where MessageDisplay is posted: Claude Code dispatches it synchronously for every batch of
# lines it displays, so it is an HTTP hook, with no process spawned per batch. Its URL takes no variables, so the port
# is fixed here and the daemon serves it, on loopback alone: over TCP any local user can reach a
# route, so this one takes MessageDisplay and nothing else, and permissions stay on the home's unix socket.
DISPLAY_HOST = loopback.HOST
DISPLAY_PORT = 47615
DISPLAY_PATH = "/hands/display"
DISPLAY_URL = f"http://{DISPLAY_HOST}:{DISPLAY_PORT}{DISPLAY_PATH}"
# How long Claude Code waits on each displayed batch: it waits in the agent's path, so a daemon that is slow, down, or
# hung costs lines of narration and never the agent's speed.
DISPLAY_TIMEOUT_SECONDS = 2

# The hooks whose occurrences hands only passes on (hands.core.occurrences), as the user sets each to be said.
PASSED_ON = ("PermissionDenied", "SubagentStart", "SubagentStop", "TaskCompleted", "ConfigChange", "PreCompact")
SUBSCRIBED = (
    "SessionStart",
    "UserPromptSubmit",
    "Stop",
    "PermissionRequest",
    "PostToolUse",
    "PostToolUseFailure",
    "SessionEnd",
    *PASSED_ON,
)

# [LAW:dataflow-not-control-flow] what each hook declares beyond its command, as a table; the rest take Claude Code's defaults.
_DECLARED_TIMEOUTS: Mapping[str, int] = {"PermissionRequest": PERMISSION_HOOK_TIMEOUT_SECONDS}
# [LAW:dataflow-not-control-flow] how long the shim waits on the daemon for each hook that waits on it.
_WAITS: Mapping[str, float] = {**_DECLARED_TIMEOUTS, "Stop": STOP_POST_TIMEOUT_SECONDS}
# Run in the background, so they never hold the agent up: the tool hooks fire for every call, and are how the daemon
# learns that a tool it was asked about ran after all, its dialog answered at the keyboard; what is only passed on
# waits on nothing hands could say back.
_IN_BACKGROUND = frozenset({"PostToolUse", "PostToolUseFailure", *PASSED_ON})
# Claude Code's own internal agents (prompt suggestions, /btw) fire the subagent hooks under an empty agent type, which
# a matcher that matches no empty string keeps out: they are no subagent the session started.
_MATCHERS: Mapping[str, str] = {"SubagentStart": ".+", "SubagentStop": ".+"}


def post_timeout(event: str) -> float:
    """How long the shim waits on the daemon for this hook: a blocking hook as long as Claude Code lets it."""
    return float(_WAITS.get(event, POST_TIMEOUT_SECONDS))


def plugin_hooks() -> dict[str, object]:
    """The plugin's hooks.json: every subscribed event runs the shim, and MessageDisplay is posted to the daemon."""
    # Exec form (`args` set): Claude Code spawns the shim itself, with no shell between, so the shim is the process Claude
    # Code spawned and its parent is the claude process whose pid it records. Its script directory, not the session's, is
    # first on its path, so a project's own json.py or hands/ cannot stand in for hands' modules.
    command: dict[str, object] = {"type": "command", "command": SHIM_COMMAND, "args": []}
    display = {"type": "http", "url": DISPLAY_URL, "timeout": DISPLAY_TIMEOUT_SECONDS}
    return {
        "hooks": {
            **{event: [{**_matched(event), "hooks": [{**command, **declared(event)}]}] for event in SUBSCRIBED},
            "MessageDisplay": [{"hooks": [display]}],
        }
    }


def _matched(event: str) -> dict[str, object]:
    matcher = _MATCHERS.get(event)
    return {} if matcher is None else {"matcher": matcher}


def rendered() -> str:
    """hooks.json's text, byte for byte as it is checked in."""
    return json.dumps(plugin_hooks(), indent=2) + "\n"


def declared(event: str) -> dict[str, object]:
    """What a hook declares beyond what runs it: how long Claude Code waits on it, and whether it runs in the background."""
    timeout = _DECLARED_TIMEOUTS.get(event)
    return {**({} if timeout is None else {"timeout": timeout}), **({"async": True} if event in _IN_BACKGROUND else {})}


@dataclass(frozen=True)
class Http:
    """A hook Claude Code posts to hands itself, waiting on it `timeout` seconds."""

    timeout: float


@dataclass(frozen=True)
class Relayed:
    """A hook Claude Code runs only as a command ("HTTP hooks are not supported for SessionStart"): curl posts its
    payload to hands, and prints hands' answer as the hook's output, within `timeout` seconds."""

    timeout: float


# [LAW:one-source-of-truth] the brain's hooks, each posted to the listener at its own path. None runs in the background:
# hands answers each, and Claude Code goes on only once it has. Its prompt hook and its Stop's hold order the brain's
# turns (hands.brain.process.ClaudeTurns), and so does its end: Claude Code runs the start of the session a /clear or a
# /resume enters only once the end of the one it left is answered, so the end is heard under the session it ends.
BRAIN_HOOKS: Mapping[str, Http | Relayed] = {
    "SessionStart": Relayed(BRAIN_POST_TIMEOUT_SECONDS),
    "UserPromptSubmit": Http(BRAIN_POST_TIMEOUT_SECONDS),
    "Stop": Http(BRAIN_POST_TIMEOUT_SECONDS),
    "StopFailure": Http(BRAIN_POST_TIMEOUT_SECONDS),
    "PermissionRequest": Http(PERMISSION_HOOK_TIMEOUT_SECONDS),
    # Declined as it comes (hands.brain.process.DECLINED).
    "Elicitation": Http(BRAIN_POST_TIMEOUT_SECONDS),
    "SessionEnd": Http(BRAIN_POST_TIMEOUT_SECONDS),
}


# [LAW:one-source-of-truth] the path of the brain's hook of an event on its hook listener: the route the listener
# answers (hands.brain.hooklistener), which reads the event as HOOK_EVENT, and the path each hook posts to, filled in by
# `hook_url`.
HOOK_EVENT = "event"
HOOK_PATH = f"/{{{HOOK_EVENT}}}"


def hook_url(listener: str, event: str) -> str:
    """Where the brain's hook of `event` posts, on its hook listener at `listener`: the path of its event."""
    return listener + HOOK_PATH.format_map({HOOK_EVENT: event})


def brain_hook(event: str, listener: str) -> dict[str, object]:
    """One of the brain's hooks as its --settings declare it, posted to `listener` at its URL (`hook_url`)."""
    url = hook_url(listener, event)
    match BRAIN_HOOKS[event]:
        case Http(timeout=timeout):
            return {"type": "http", "url": url, "timeout": timeout}
        case Relayed(timeout=timeout):
            return relayed(url, timeout)


def relayed(url: str, timeout: float) -> dict[str, object]:
    """A command hook that posts its payload to `url` and prints the answer as its output, failing loudly, with its reply
    shown, on any answer but a success. Exec form (`args` set), so no shell stands between."""
    return {
        "type": "command",
        "command": "curl",
        "args": [
            "-sS",
            "--fail-with-body",
            "--max-time",
            f"{timeout:g}",
            "-H",
            "Content-Type: application/json",
            "--data-binary",
            "@-",
            url,
        ],
        "timeout": timeout,
    }


def main() -> None:
    print(rendered(), end="")


if __name__ == "__main__":
    main()
