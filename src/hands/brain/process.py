"""The brain's process: one long-lived, slim Claude Code on its own login, behind hands' proxy, reaching hands over MCP.

It is Claude Code as anyone runs it: interactive, on a terminal hands holds, under fritter, and asked nothing a person
at its keyboard could not ask. A turn is typed into its input and sent with Return, and Escape stops a prompt that is no
turn's, or a turn hands' own work broke. Nothing else is typed into it: its input is the user's, and what hands asks in
the background is a /btw forked from its newest main turn through the proxy (`hands.brain.asides`). What it says is read from the wire, not from its screen [the design's rule: primary facts
from the wire, derivative ones from the harness], and the harness is heard only through the hooks it posts to a
listener of hands' own: that a typed turn was taken, and that it ended, or that the API failed it.

Its login, settings, and skills live in a directory hands owns, set up once by `hands login`, which runs Claude Code's
own first run there, as any Claude Code is set up, on any login Claude Code takes, and it runs in that directory's empty cwd, never in a project. What it may use, what it may do without asking,
and which MCP servers it has are that directory's to say, as they are for any Claude Code: its settings.json and its
.claude.json. hands adds only its own server, its hooks, and the skills it ships for the brain's own jobs, and keeps out
what the login brings from the account.
"""

import asyncio
import contextlib
import enum
import glob
import hashlib
import json
import os
import re
import select
import shlex
import shutil
import signal
import sys
import tempfile
from collections.abc import Awaitable, Callable, Coroutine, Generator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import Literal, Protocol

from loguru import logger

from hands.brain import configdir, pane, pinned
from hands.brain.configdir import Unstartable
from hands.brain.hooklistener import Listen, Posting
from hands.brain.mcp import SERVER_NAME
from hands.brain.pinned import ENV as PINNED
from hands.brain.session import BrainSession
from hands.clock import Clock, wait_all, wait_first
from hands.core import loopback
from hands.core.effects import (
    Allow,
    AllowWith,
    Approve,
    Deny,
    Heard,
    HookReply,
    SessionGone,
    Story,
    Submitted,
    Summarise,
    Text,
    ToldByRecord,
    ToldByStop,
    TurnEnding,
    Withdraw,
)
from hands.core.events import Ended, Ending, Event, Joined, Prompted, StartSource, Stopped, UnknownSource
from hands.core.reducer import UNTOLD
from hands.core.runningon import FoundOn, LaunchedOn, NoReport, RunningOn
from hands.core.screen import Box, Untypable, typable
from hands.core.session import (
    DenyAndInterrupt,
    Keystroke,
    Permission,
    PinnedClaude,
    PromptId,
    PromptText,
    RequestId,
    Runnable,
    Session,
    SessionId,
    Submit,
    all_told,
    holds,
    ids,
    pasted,
)
from hands.core.stopfailure import LoginExpired, StopFailed, expired
from hands.core.tmux import Unanswered
from hands.core.trace import Span
from hands.core.wire import ApiRoute, Direct, MainTurn, Observed, Sent, ThroughProxy, tool_names
from hands.sessions.audit import LoginReported, Record
from hands.sessions.child import (
    ERR_CHARS,
    Children,
    ChildrenOn,
    Exited,
    Lost,
    NeverStarted,
    Ran,
    Signalled,
    Unreaped,
    facts,
    said,
    tail,
)
from hands.sessions.files import Unread, replace_whole
from hands.sessions.heartbeat import LOGIN_EXPIRED, Degradation
from hands.sessions.hookconfig import BRAIN_HOOKS, BRAIN_REPLY_BY_SECONDS, TAKE_SECONDS, brain_hook, hook_url
from hands.sessions.hooks import Hook, PermissionHook, hook_output, parse_own_hook
from hands.sessions.panes import socket_directory
from hands.sessions.payload import Payload, Rejected
from hands.sessions.processes import (
    Pid,
    Process,
    Processes,
    TableRefused,
    Unseen,
    children,
    parse_pid,
    seen_again,
    table_of,
)
from hands.sessions.pseudoterminal import COLS, ROWS, STOP_SECONDS, ClaudeCode, Pseudoterminals, PseudoterminalsOn
from hands.sessions.reader import READ_SECONDS, Reader
from hands.sessions.registry import Sessions, StopHeld, unread, untyped
from hands.sessions.startsession import as_from_a_terminal
from hands.sessions.tail import Tails
from hands.sessions.terminals import Unconfirmed, Untyped

# [LAW:effects-at-boundaries] exception: the brain runs tmux on its own pane past Terminals, a minimum kept knowingly;
# promptctl-testing-c3u.fhu hands it Terminals and deletes this import.
from hands.sessions.tmux import (
    OPEN_SECONDS,
    PRINTED,
    Printed,
    TmuxExit,
    TmuxUnstarted,
    holds_no_session,
    printed,
    ran_at,
    styled,
)

# [LAW:effects-at-boundaries] exception: the brain types into its own Claude Code past Fritters, with a chord of its own
# to send; promptctl-testing-c3u.fhu hands it Fritters and deletes this import.
from hands.sessions.typing import Typist
from hands.sessions.untap import BASE_URL, tap, untapped
from hands.sessions.wide import Begun, Fact, annotate, begun, continuing, ended, fail, here, unit, within
from hands.sessions.wrapper import EVERY_RUN, Unpackaged, packaged
from hands.tasks import cancel_and_wait
from hands.voice.backends import Account
from hands.voice.offeredmodels import OfferedModel

# What --bare would have switched off, switched off one by one so the OAuth login stays on (hands-wire-6ic.8wu).
# LSP needs no switch: it comes only from plugins, the brain's own setup installs none, and hands' own declares none.
SLIM = {
    "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1",
    "CLAUDE_CODE_DISABLE_CLAUDE_MDS": "1",
    "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
    "CLAUDE_CODE_ENABLE_PROMPT_SUGGESTION": "false",
    # A scheduled prompt opens a turn of its own the same way when it fires (hands-brain-d8g.9d6 review).
    "CLAUDE_CODE_DISABLE_CRON": "1",
    # The account's claude.ai connectors are the user's, never the brain's: loaded, they joined every request after the
    # first (turn 2 grew from 8.7 KB to 112 KB; hands-wire-6ic.eph). The skills and plugins the account syncs
    # are turned off in the brain's settings.json, the only place Claude Code reads that switch from.
    "ENABLE_CLAUDEAI_MCP_SERVERS": "false",
}

# The tool Claude Code offers in place of the MCP tools it defers.
TOOL_SEARCH = "ToolSearch"

# The brain's --settings env, which outranks the brain's settings.json env and hands' environment, as a process environment
# does not (hands-brain-8gb).
BRAIN_ENV = {
    # Tool search defers MCP tools behind ToolSearch, so hands' tools would reach the model only after a round trip of
    # their own on a spoken turn.
    "ENABLE_TOOL_SEARCH": "false",
    # An interactive Claude Code watches a --plugin-dir folder, writing type files into it for the plugin's hooks module and
    # reloading what changes; hands' plugin changes only with hands, which starts the brain again.
    "CLAUDE_CODE_PLUGIN_DIR_WATCH": "0",
    # [LAW:one-source-of-truth] what decides where a side question's marker goes and its ttl, as hands forks by it.
    **PINNED,
}

# The skills hands gives the brain, and the report it has the brain make of its model, as a plugin of its own: shipped with
# the code that runs the jobs they are for, beside the skills of the brain's own setup and never in it.
PLUGIN = Path(__file__).parent / "plugin"
# Each named as the brain calls it, plugin:skill, so it may use them without asking, as it may hands' tools.
PLUGIN_SKILLS = tuple(
    f"Skill({json.loads((PLUGIN / '.claude-plugin' / 'plugin.json').read_text())['name']}:{skill.parent.name})"
    for skill in sorted((PLUGIN / "skills").glob("*/SKILL.md"))
)

# What Claude Code prefers to its own login: credentials, and the switches that send it to a provider other than
# Anthropic's API. The brain's login is its config directory's, whichever Claude Code takes, a key in its
# settings.json among them; inherited from hands' environment, any of these would put the brain on another account or
# provider without a word, so none is passed on.
FOREIGN_LOGINS = (
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "CLAUDE_CODE_OAUTH_TOKEN",
    *(
        f"CLAUDE_CODE_USE_{provider}"
        for provider in ("BEDROCK", "VERTEX", "FOUNDRY", "ANTHROPIC_AWS", "ANTHROPIC_GOOGLE_CLOUD", "MANTLE", "GATEWAY")
    ),
)

# The event the plugin's report is posted as, as its session starts (plugin/hooks/report.js): to the listener at its path,
# as each of the brain's hooks posts to the path of its own.
SESSION_START = "session.start"

# The variable Claude Code reads what started it from.
ENTRYPOINT = "CLAUDE_CODE_ENTRYPOINT"

# A dialog nobody can see would hold its turn open forever with no hook to say so. A permission its setup asks
# about is held at its hook while the user is asked by voice, in a turn of theirs; anything else is answered no there,
# and the brain hears why.
NOBODY = "Nobody can be asked: no turn of the user's is in flight to ask in, so what this Claude Code's settings would ask about is refused."
UNREAD = "hands could not read this permission request, so it is refused."
BROKEN = "hands failed while it settled this permission request, so it is refused."
UNVOICED = "Nobody sees this dialog: ask the user in your reply instead, and they will answer in their next turn."
UNANSWERED = "No answer came from the user in the day its hook is held, so it did not run. Tell them aloud that it did not run and what that leaves undone."
BARGED_IN = "The user spoke over this turn before they could be asked, so it did not run."
STOPPED = "hands stopped this turn, so it did not run."
LET_GO = "Claude Code went on past this dialog before anyone answered it, so it is refused."
DECLINED: Mapping[str, object] = {"hookSpecificOutput": {"hookEventName": "Elicitation", "action": "decline"}}

# A paste of four lines or more, as a UserPromptSubmit hook's `prompt` holds it: what was pasted, with a line end added
# where it had none, inside a tag pair.
PASTE = re.compile(r'\n\n<pasted_content id="(\w+)">\n(.*)</pasted_content id="\1">\n', re.DOTALL)

# `claude auth status` answers in about a second; one that has not answered in this long is not going to.
AUTH_STATUS_SECONDS = 20.0
# How long fritter has to start the brain and open its socket, and the brain to turn its input on.
START_SECONDS = 10.0
# How far apart two Ctrl-Cs are pressed into the brain: Claude Code exits on a second within 800ms of one that found its
# input empty.
EXIT_SECONDS = 1.0
# How long Claude Code has to set its session idle once hands pressed Escape: it does in milliseconds, and the rest is
# room for a loaded machine.
ESCAPE_SECONDS = 4.0
# How long Claude Code has to interrupt a turn hands pressed Escape for: its idle, then a status read to hear it, then the
# model's wait past an idle for the record of how the turn ended (UNTOLD). [LAW:one-source-of-truth] the model's two
# bounds are the model's, so a change to either moves this one.
INTERRUPT_SECONDS = ESCAPE_SECONDS + READ_SECONDS + UNTOLD / 1000


@dataclass(frozen=True)
class Bound:
    """[LAW:one-source-of-truth] The launch's one bound: when its start began, and how long it has to come up."""

    began: float
    seconds: float

    @property
    def by(self) -> float:
        return self.began + self.seconds


# The chord that sends the brain's prompt. Return is the yes of every dialog; Ctrl-Q, bound to the prompt's submit in the
# brain's own keybindings, resolves to that submit or to nothing in every context, so no turn hands types can answer a
# dialog (docs/claude-code-screen.md, "Submitting the prompt with a chord no dialog binds").
SUBMIT: Literal["ctrl_q"] = "ctrl_q"
# Claude Code's own name for each chord the brain can be sent by: the type of SUBMIT admits only the ones named here, so a
# chord added to it with no name is an error at the edit, never a keybindings.json that binds nothing.
CLAUDE_CODE_NAME: Mapping[Literal["ctrl_q"], str] = {"ctrl_q": "ctrl+q"}
# The brain's whole keybindings.json: SUBMIT, in Claude Code's own name for it, bound to the prompt's submit, and Return
# unbound there, without which the prompt never registers the chord's submit at all.
KEYBINDINGS: Mapping[str, object] = {
    "bindings": [{"context": "Chat", "bindings": {CLAUDE_CODE_NAME[SUBMIT]: "chat:submit", "enter": None}}]
}
# The keys that delete one row of the brain's input from its end: to the row's end, to its start, and the newline before it.
_EMPTY_ROW: tuple[Keystroke, ...] = ("ctrl_e", "ctrl_u", "ctrl_k", "ctrl_h")

# How far apart the two captures of the brain's input box are that show it settled: Claude Code writes a frame at most every
# 16 ms, so two captures this far apart that agree caught no frame half-drawn (docs/claude-code-screen.md, "The rule").
SETTLE_SECONDS = 0.02
# How long hands waits before it looks at the brain's screen again when it showed no prompt to type at. Only how often it
# looks: what it types is safe whatever the screen showed.
LOOK_SECONDS = 0.05


def kept(prompt: str) -> str:
    """A prompt as Claude Code keeps what was typed: out of a paste's tags, and without the whitespace Claude Code trims
    from what it takes: trailing from every prompt, leading too from one it queued (the brain's transcript 15192e41, 2026-10-19 05:29:11)."""
    paste = PASTE.fullmatch(prompt)
    return (prompt if paste is None else paste[2]).strip()


@dataclass(frozen=True)
class Station:
    """What every slim Claude Code of hands' own runs on."""

    config_dir: Path
    cwd: Path
    model: OfferedModel
    # [LAW:types-are-the-program] what starts on a station, the brain, reaches the API through hands' proxy; a login and
    # its status, started on none, reach it Direct.
    through: ThroughProxy
    # hands' own environment, which each is started in less what environment() keeps out; kept out of the repr, as it
    # holds keys, and out of the station's identity, which it is not part of.
    inherited: Mapping[str, str] = field(repr=False, compare=False)


@dataclass(frozen=True)
class Launch:
    """Everything the brain is started with."""

    station: Station
    # The account its config directory is logged in as, read as the run started.
    account: Account
    instruction: str
    mcp_config: str
    conversation: "Conversation"
    # What the start's preflight read it is run with: its pinned claude, and the mode its settings name.
    brain: Runnable

    @property
    def session(self) -> SessionId:
        return self.conversation.session


@dataclass(frozen=True)
class Fresh:
    """A conversation begun new, under a session chosen by hands; `untranscribed` is the one held before it, when there
    was one, which Claude Code has no transcript of: it never had a turn (Claude Code writes none until one), or its
    transcript was cleaned away."""

    # [LAW:one-source-of-truth] chosen by hands, so the brain's requests are known as its own from the first one on the
    # wire, and its hooks from the first one posted.
    session: SessionId
    untranscribed: SessionId | None


@dataclass(frozen=True)
class Resumed:
    """The conversation the brain held when hands last ran, taken up again under its own session: a restart, an upgrade,
    or a change of model goes on from what was said, compacted as Claude Code compacts any conversation."""

    session: SessionId


Conversation = Fresh | Resumed


def held(config_dir: Path) -> Path:
    """The session of the brain's conversation, written by hands alone at each start of a session the brain makes on `config_dir`: its launch's, a /clear's, a /resume's."""
    return config_dir / "conversation"


def conversation(config_dir: Path, new: SessionId) -> Conversation:
    """The conversation a brain on `config_dir` starts in: the one held, while Claude Code still has its transcript, or
    else one begun under `new`."""
    session = _holding(config_dir)
    if session is None:
        return Fresh(new, None)
    # [LAW:one-source-of-truth] Claude Code's own transcript says whether there is a conversation to resume: named by
    # its session, under any project directory, as Claude Code finds the session it resumes.
    if glob.glob(glob.escape(str(config_dir / "projects")) + f"/*/{glob.escape(session)}.jsonl"):
        return Resumed(session)
    return Fresh(new, session)


def hold(config_dir: Path, session: SessionId) -> None:
    """Remember `session` as the brain's conversation, replacing whatever was held whole."""
    replace_whole(held(config_dir), f"{session}\n", 0o644)


def let_go(config_dir: Path) -> SessionId | None:
    """Forget the brain's conversation, so the next brain on `config_dir` begins a new one: the session that was held,
    when one was."""
    session = _holding(config_dir)
    held(config_dir).unlink(missing_ok=True)
    return session


def _holding(config_dir: Path) -> SessionId | None:
    try:
        return SessionId(held(config_dir).read_text().strip())
    except FileNotFoundError:
        return None


def slim(claude: Path, model: str, conversation: Conversation) -> list[str]:
    """A slim Claude Code's command line: `claude`, the brain's pinned release, interactive, reading no settings but its config directory's."""
    return [
        str(claude),
        "--model",
        model,
        *_conversing(conversation),
        # The config directory's settings.json is the only settings file read: none from the working directory.
        "--setting-sources",
        "user",
    ]


def _conversing(conversation: Conversation) -> tuple[str, str]:
    match conversation:
        case Fresh(session=session):
            return ("--session-id", session)
        case Resumed(session=session):
            # Claude Code keeps the session it resumes unless told to fork it (--fork-session).
            return ("--resume", session)


def command(launch: Launch, hooks: str) -> list[str]:
    """The brain's command line: a slim Claude Code on its own setup, plus hands' server, instruction, skills, and hooks posted to the listener at `hooks`."""
    mode = launch.brain.mode
    return [
        *slim(launch.brain.claude.path, launch.station.model, launch.conversation),
        # The instruction as this hands writes it on every request, a resumed conversation's too: Claude Code otherwise
        # sends the system prompt its conversation first had until it is compacted, even for a resume launched with a new
        # --append-system-prompt. Rendered fresh, it is byte-identical request to request.
        "--system-prompt-snapshot",
        "off",
        # Beside the MCP servers its own setup names, never in place of them.
        "--mcp-config",
        launch.mcp_config,
        # After Claude Code's own system prompt, never in place of it: the API checks that it opens as Claude Code's does.
        "--append-system-prompt",
        launch.instruction,
        # hands' tools are how the brain reaches the sessions at all, and its skills how it does its jobs there; a deny rule
        # in its own setup still outranks this.
        "--allowedTools",
        f"mcp__{SERVER_NAME}",
        *PLUGIN_SKILLS,
        "--plugin-dir",
        str(PLUGIN),
        "--settings",
        json.dumps(
            {
                # [LAW:single-enforcer] each hook declared as hookconfig declares the brain's: a held permission's lives as long
                # as a working session's, a day, and is denied only as that day ends, since its dialog is one nobody sees; a
                # prompt's and a Stop's as long as the order of the brain's turns rests on them (`ClaudeTurns`).
                "hooks": {event: [{"hooks": [brain_hook(event, hooks)]}] for event in BRAIN_HOOKS},
                # [LAW:one-source-of-truth] where the plugin posts its report, said beside where each hook posts.
                "env": {**BRAIN_ENV, "HANDS_SESSION_START": hook_url(hooks, SESSION_START)},
                # The mode the brain's own settings name, said here too, so it is the same mode: Claude Code offers to make auto
                # mode the default to a session whose mode its user settings alone name, once it is idle, and the first turn
                # typed into the offer answers Yes (promptctl-brain-lq3.mcw).
                **({"permissions": {"defaultMode": mode}} if mode is not None else {}),
            }
        ),
    ]


def environment(config_dir: Path, route: ApiRoute, inherited: Mapping[str, str]) -> dict[str, str]:
    """A slim Claude Code's environment: hands' own, less anything that would stand in for the login in `config_dir`,
    reaching the API by `route`, as Claude Code reaches Anthropic's own API: never at a base URL, which Claude Code takes
    for a gateway's."""
    # [LAW:one-source-of-truth] the brain is the same brain wherever hands was started: a daemon started inside a tapped
    # session, or inside any Claude Code's, hands the brain nothing of that session (`as_from_a_terminal`).
    world = as_from_a_terminal(inherited)
    kept = {name: value for name, value in world.items() if name not in FOREIGN_LOGINS and name != BASE_URL}
    return {**kept, **_routed(route, world), **SLIM, **EVERY_RUN, "CLAUDE_CONFIG_DIR": str(config_dir)}


def _routed(route: ApiRoute, world: Mapping[str, str]) -> dict[str, str]:
    """What `route` puts over `world` to reach the API by: hands' proxy as every proxy, in the tap's mark, so what the
    brain runs, a shell command or a claude of its own, is given `world`'s values back (`untapped`); or, directly,
    nothing, so the client reaches the API as any Claude Code started in `world` does."""
    match route:
        case ThroughProxy(url=url, trust=trust):
            # hands' own servers, its MCP server and its hooks' listener, are on loopback, reached directly.
            return tap(world, url, str(trust), loopback.HOST)
        case Direct():
            return {}


def entrypoint(account: Account) -> dict[str, str]:
    """What the brain on `account` is told started it, which its requests are billed under: on a Console key, the Agent SDK's
    CLI (promptctl-brain-ny8p.e8i); on any other login nothing, so Claude Code names itself, as it does in a terminal."""
    return {ENTRYPOINT: "sdk-cli"} if account.method == AUTH_METHODS["console"] else {}


def workdir(config_dir: Path) -> Path:
    """The empty directory a slim Claude Code on the login in `config_dir` runs in, made if it is not there: never a project."""
    made = configdir.cwd(config_dir)
    made.mkdir(parents=True, exist_ok=True)
    return made


def brain_session(config_dir: Path) -> str:
    """The tmux session the brain on `config_dir` runs in: one per brain, so a second hands on its own config directory
    never touches the first one's, and `tmux attach -t hands-brain` reaches it by prefix."""
    return f"hands-brain-{hashlib.sha256(str(config_dir.resolve()).encode()).hexdigest()[:8]}"


@dataclass(frozen=True)
class FritterEnded:
    """fritter ended without writing how its Claude Code ended: it could not be run, failed, or was itself ended before
    its Claude Code was. `ending` is fritter's own, as its pane's process saw it."""

    ending: Exited | Signalled


# [LAW:types-are-the-program] How what the brain's pane ran ended: its Claude Code, as fritter wrote it (fritter's
# `--ended`), or fritter itself, where it wrote nothing of its Claude Code.
type RanEnding = Exited | Signalled | FritterEnded


@dataclass(frozen=True)
class StoppedByHands:
    """hands ended the brain's tmux session and the brain ended with it: hands told its pane's process so before it ended
    the session, and the hangup then reached that process while fritter ran. `ending` is how what it ran ended then."""

    ending: RanEnding


@dataclass(frozen=True)
class KilledByHands:
    """hands killed the brain's pane, which had not ended STOP_SECONDS after hands ended its session."""


@dataclass(frozen=True)
class Unkilled:
    """A brain's pane that had not ended STOP_SECONDS after its session was, and that hands could not kill: why. hands
    lets go of it, and its exit is this, unless its own end came first."""

    reason: str


@dataclass(frozen=True)
class HungUp:
    """The brain's pane was closed under it: a hangup reached its process while fritter ran, hands having told it of no
    end, as tmux sends one when the pane's session, window or the pane itself is ended. `ending` is how what it ran
    ended then."""

    ending: RanEnding


@dataclass(frozen=True)
class NoStatus:
    """The brain's pane's process ended without writing how fritter ended: it was killed."""


@dataclass(frozen=True)
class NeverRan:
    """The brain's pane's process never ran: it ended before it took the workspace's claim (pane.claim), as one does that
    fails as it starts, or that finds hands ended the brain first."""


# The files of the brain's workspace that tell how it ended: its pane's status, and fritter's word of its Claude Code.
type _Told = Literal["status", "ended"]


@dataclass(frozen=True)
class Unreadable:
    """A file of the brain's workspace that tells how it ended, its pane's `status` or fritter's `ended`, as hands could
    not read it: what was `written` in it, or why it could not be read. Either is hands' own bug, as each is written
    whole by hands' own code."""

    file: _Told
    written: str | Unread


# [LAW:types-are-the-program] How the brain ended, as hands, its pane's process and fritter saw it: how what the pane
# ran ended, of itself or after the hangup that ended it; the cause hands saw where no status was written; or that hands
# let go of its pane unended.
type BrainEnding = (
    Exited
    | Signalled
    | FritterEnded
    | StoppedByHands
    | KilledByHands
    | Unkilled
    | HungUp
    | NoStatus
    | NeverRan
    | Unreadable
)


def brain_ending(written: str | Unread | None, ended: str | Unread | None, ran: bool, killed: bool) -> BrainEnding:
    """[LAW:parse-dont-validate] How the brain ended, read once: from what its pane's process `written` as fritter ended,
    and what fritter wrote it `ended` with, each None where nothing was written; whether that process `ran`, having taken
    the workspace's claim; and whether hands `killed` its pane."""
    match written:
        case None if killed:
            return KilledByHands()
        case None:
            return NoStatus() if ran else NeverRan()
        case Unread():
            return Unreadable(pane.STATUS, written)
        case str():
            pass
    if (status := pane.Status.parsed(written)) is None:
        return Unreadable(pane.STATUS, written)
    match _ran(status.ended, written, ended):
        case Unreadable() as unreadable:
            return unreadable
        case ending:
            pass
    match status.by:
        case None:
            # It ended of itself, whatever hands had told the pane since.
            return ending
        case "stopped":
            return StoppedByHands(ending)
        case "hungup":
            return HungUp(ending)


def _ran(fritters: pane.Ended, written: str, ended: str | Unread | None) -> RanEnding | Unreadable:
    """How what the pane ran ended: as fritter wrote its Claude Code `ended`, or, where it wrote nothing, as fritter's own
    ending, which the pane's process `written` in its status, says it ended."""
    match ended:
        case None:
            own = _exit_of(fritters)
            return Unreadable(pane.STATUS, written) if own is None else FritterEnded(own)
        case Unread():
            return Unreadable(pane.ENDED, ended)
        case str():
            pass
    claudes = pane.Ended.parsed(ended)
    its = None if claudes is None else _exit_of(claudes)
    return Unreadable(pane.ENDED, ended) if its is None else its


def _exit_of(ended: pane.Ended) -> Exited | Signalled | None:
    """How a process ended, as hands says it: None for a signal the platform has none of."""
    match ended.how:
        case "exited":
            return Exited(ended.number)
        case "signalled":
            try:
                return Signalled(signal.Signals(ended.number))
            except ValueError:
                return None


@dataclass(frozen=True)
class Wrote:
    """A process of the pane's as it wrote its pid down (hands.brain.pane): the pid, and when it wrote it, in wall-clock
    seconds.
    The process under that pid is it only while `seen_again` finds it running against that time."""

    pid: Pid
    written_at: float


def _written(path: Path) -> str | Unread | None:
    """What a file of the brain's workspace holds, None where it is not there, or why it could not be read."""
    try:
        # Read as bytes are, so a byte hands' own code never writes is shown where the file is said, not raised.
        return path.read_text(errors="backslashreplace")
    except FileNotFoundError:
        return None
    except OSError as error:
        return Unread(str(error))


def _wrote(path: Path) -> Wrote | None:
    """The process whose pid the pane's process wrote into `path`, whole; None until it has. Raises Unstartable for a
    file that holds no pid, naming it."""
    try:
        with path.open() as file:
            # [LAW:one-source-of-truth] when, off the file the pid is read from, so the two are one write's.
            written_at = os.fstat(file.fileno()).st_mtime
            written = file.read()
    except FileNotFoundError:
        return None
    # [LAW:parse-dont-validate] a pid of 0 or below names a group, or every process, never fritter.
    try:
        return Wrote(parse_pid(int(written)), written_at)
    except (ValueError, Rejected) as error:
        raise Unstartable(f"{path} holds no pid: {written!r}") from error


class InTmux:
    """The brain's fritter in its tmux session (`in_tmux`): the pane's process, fritter's one supervisor, which hands
    watches to its exit; and the lifeline on a terminal of hands' own, which ends the session at hands' end.

    [LAW:single-enforcer] the brain's end is its pane's process's exit, which the kernel says to hands however it comes,
    from the moment tmux made it: that process writes fritter's status as fritter ends, and its exit closes the session's
    window, so neither a window a person opens beside it nor a client attached, detached or switched elsewhere keeps the
    brain, or ends it. A window a person opened beside it keeps the session past the brain's end, until hands' stop ends
    it. hands attaches no client: what a `switch-client` moves is never hands'."""

    def __init__(
        self,
        children: Children,
        processes: Processes,
        made: Printed,
        answered_at: float,
        exited: asyncio.Future[None],
        lifeline: ClaudeCode,
        tmux: str,
        socket: Path,
        session: str,
        workspace: Path,
    ) -> None:
        self._children = children
        self._processes = processes
        self._made = made
        # When tmux printed the pane, in wall-clock seconds: the process under its pid is the pane's only while
        # `seen_again` finds it running against that time.
        self._answered_at = answered_at
        self._exited = exited
        self._lifeline = lifeline
        self._tmux = tmux
        self._socket = socket
        self._session = session
        self._workspace = workspace
        # The one stop, which every `stop` awaits.
        self._stopping: asyncio.Future[None] | None = None
        # Whether hands took the workspace's claim, so the pane's process never ran fritter: kept as the stop takes it.
        self._claimed = False
        # Read once it is written: the pane's process writes fritter's pid once.
        self._fritter: Wrote | None = None
        # Whether hands killed the brain's pane, which then writes nothing of how fritter ended.
        self._killed = False
        # Why hands let go of the pane unended, once it has (`_waited_out`).
        self._let_go: asyncio.Future[Unkilled] = asyncio.get_running_loop().create_future()
        # [LAW:nothing-unseen] what hands met of its hold on the brain's session, beside how the brain ended (`held`).
        self._held: dict[str, Fact] = {}
        self.exit: asyncio.Future[BrainEnding] = asyncio.ensure_future(self._ended())
        lifeline.exit.add_done_callback(lambda ended: self._lifeline_ended(said(ended.result())))

    @property
    def pane_pid(self) -> Pid:
        """The pid of the process the brain's pane runs, which runs fritter, as tmux printed it."""
        return self._made.pane_pid

    @property
    def fritter(self) -> Wrote | None:
        """The brain's fritter, once the pane's process has started it and written its pid."""
        if self._fritter is None:
            self._fritter = _wrote(self._workspace / pane.FRITTER)
        return self._fritter

    async def screen(self) -> str:
        """What the brain's pane shows now, its attributes kept as SGR (`styled`), read from the brain's tmux server;
        BrainGone when tmux cannot show it."""
        # The brain's own pane, by the id tmux made it with: a window a person opens beside it, or a split of its own, is
        # the session's current pane and never the brain's.
        match await styled(self._children, Path(self._tmux), self._socket, self._made.pane_id):
            case Unanswered(reason=reason):
                raise BrainGone(f"the brain's screen cannot be read: {reason}")
            case str() as shown:
                return shown

    @property
    def err(self) -> str | Unread | None:
        """The end of what the brain's launch wrote to its stderr: the pane's word where fritter could not be started, or
        a failure of its own, and fritter's failures; None while the pane's process has made none, as one whose Python
        never ran pane.py has not; or why it could not be read. None of it is a screen, since its Claude Code draws on the
        pty fritter gives it."""
        try:
            with (self._workspace / pane.ERR).open("rb") as err:
                # Only the end is read: a brain that ran for days may have written much more than is said of it.
                _ = err.seek(max(0, err.seek(0, os.SEEK_END) - ERR_CHARS * 4))
                return tail(err.read().decode(errors="replace"))
        except FileNotFoundError:
            return None
        except OSError as error:
            # [LAW:no-silent-failure] what reads it goes on to end the brain's turns: a stderr unread is said, not raised.
            return Unread(str(error))

    @property
    def held(self) -> Mapping[str, Fact]:
        """What hands met of its hold on the brain's session beside how the brain ended: its lifeline lost under it
        (`lifeline_lost`), the session its stop did not end (`session_unended`), and the lifeline its stop did not
        (`lifeline_unstopped`)."""
        return dict(self._held)

    async def _ended(self) -> BrainEnding:
        """[LAW:parse-dont-validate] How the brain ended, read once its pane's process has exited: as that process and
        fritter wrote it, and as hands sent it an end; or why hands let go of it unended."""
        await asyncio.wait((self._exited, self._let_go), return_when=asyncio.FIRST_COMPLETED)
        if not self._exited.done():
            # Let go of: watched no more.
            _ = self._exited.cancel()
            return self._let_go.result()
        # The pane's process moves the status into place whole, and fritter its Claude Code's ending before it exits, so
        # each there is whole, and the ending is there before the status is. It ran once it took the claim hands did not.
        ran = (self._workspace / pane.CLAIMED).is_dir() and not self._claimed
        return brain_ending(
            _written(self._workspace / pane.STATUS), _written(self._workspace / pane.ENDED), ran, self._killed
        )

    def _lifeline_ended(self, lost: str) -> None:
        if not self.exit.done():
            self._held["lifeline_lost"] = lost
            # [LAW:no-silent-failure] said as it is lost, too, as the brain's run says it only at the brain's end: the
            # brain runs on, and hands' stop still ends it, but a crash of hands' would not.
            logger.error(
                f"the lifeline of the brain's session {lost}: hands' end, a crash among them, no longer ends the brain"
            )

    async def stop(self) -> None:
        """End the session, which hangs up fritter, and wait for the pane's process to exit: its group is killed once it
        has not within STOP_SECONDS. How it ended is its `exit`'s, and what the stop met beside is its `held`'s.

        [LAW:no-ambient-temporal-coupling] one stop, in a task of its own: every stop awaits it, and a caller's cancel
        ends only that caller's wait, so its steps run whole, in order, and once. The lifeline is stopped last, so a
        crash of hands' at any step before still ends the session."""
        if self._stopping is None:
            self._stopping = asyncio.ensure_future(self._stop())
        await asyncio.shield(self._stopping)

    async def _stop(self) -> None:
        # [LAW:no-ambient-temporal-coupling] kept before anything is awaited: a pane that exits while tmux ends its
        # session is read as one whose claim hands took, which never ran fritter.
        self._claimed = _stopping(self._workspace)
        if (unended := await _end_session(self._children, self._tmux, self._socket, self._session)) is not None:
            self._held["session_unended"] = unended
        await self._waited_out()
        match await self._lifeline.stop():
            case Unreaped() | Lost() as lost:
                self._held["lifeline_unstopped"] = said(lost)
            case _:
                pass

    async def _waited_out(self) -> None:
        """Returns once the pane's process has exited, its group killed once it has not within STOP_SECONDS, or once
        hands has let go of it."""
        try:
            async with self._children.clock.timeout(STOP_SECONDS):
                await asyncio.shield(self.exit)
                return
        except TimeoutError:
            pass
        pid = self._made.pane_pid
        # Past the grace: the pane's process and fritter, its group, are killed, by a pid asked again first.
        match seen_again(self._processes, pid, self._answered_at):
            case "taken":
                # A later process's: the pane's process has exited, and its watch says so as the loop reads it.
                pass
            case Unseen(reason=reason):
                self._let_go.set_result(
                    Unkilled(f"whether its pid ({pid}) is still its own could not be read: {reason}")
                )
            case "running" | "gone":
                # A pane gone may have left its group behind, whose pid no later process takes while it is there.
                try:
                    # [LAW:no-ambient-temporal-coupling] set with nothing awaited since the kill, so the ending read next
                    # is of a pane killed; one that exited as its grace ran out is read as it ended.
                    self._killed = self._processes.signal_group(pid, signal.SIGKILL)
                except OSError as refused:
                    # [LAW:no-silent-failure] said by the brain's ending, and so by whoever stops it, never raised over
                    # what its stop may be cleaning up after.
                    self._let_go.set_result(Unkilled(f"its group ({pid}) could not be killed: {refused}"))
        await asyncio.shield(self.exit)


def _stopping(workspace: Path) -> bool:
    """Tell the brain's pane's process that hands stops it, then take the workspace's claim, so a pane tmux makes after
    never starts fritter: whether hands took the claim, which no pane then takes. Each is tried whatever the other did."""
    try:
        # [LAW:no-ambient-temporal-coupling] told before the session is ended: the pane's process reads it as the hangup
        # comes, so the hangup that follows is hands'.
        (workspace / pane.STOPPING).touch()
    except OSError as error:
        # [LAW:no-silent-failure] the brain is stopped all the same, and what its ending cannot say is said here.
        logger.error(
            f"could not tell the brain's pane that hands stops it, so its ending cannot say the stop was hands': {error}"
        )
    try:
        return pane.claim(workspace)
    except OSError as error:
        logger.error(
            f"could not take the brain's workspace's claim, so a pane tmux makes after its session is ended may start fritter: {error}"
        )
        return False


async def _end_session(children: Children, tmux: str, socket: Path, session: str) -> str | None:
    """End the brain's session: None once tmux holds none so named, or why it may still."""
    match await ran_at(children, Path(tmux), socket, _ending(session)):
        case TmuxUnstarted(reason=reason) | Unanswered(reason=reason):
            return reason
        case TmuxExit(code=code, err=err) if code != 0 and not holds_no_session(err):
            return err.decode(errors="replace").strip()
        case TmuxExit():
            return None


async def _unmade(children: Children, tmux: str, socket: Path, session: str, workspace: Path) -> None:
    """End the session tmux was asked to make, before it said what it made: whatever it made never starts fritter."""
    _ = _stopping(workspace)
    if (unended := await _end_session(children, tmux, socket, session)) is not None:
        # [LAW:no-silent-failure] the start fails all the same, and what it may have left is said here.
        logger.warning(f"the brain's tmux server did not end its session: {unended}")


def _ending(session: str) -> tuple[str, ...]:
    """[LAW:one-source-of-truth] the tmux command that ends the brain's session by its name: a session an earlier hands
    left, the session at hands' stop, and at hands' end, from the lifeline."""
    return ("kill-session", "-t", f"={session}")


# The pane's process, run by hands' own Python, isolated.
PANE_PROCESS = Path(pane.__file__)
# What the lifeline runs, written into the brain's workspace (`in_tmux`).
LIFELINE = "lifeline.sh"
# What the lifeline writes into the brain's workspace once its trap is set, which the start waits for (`_armed`).
ARMED = "armed"
# What the lifeline of the brain's last session wrote to its stderr, kept in the brain's home, where the next start
# reads it of a session that lifeline left.
LIFELINE_ERR = "lifeline.err"


def _lifeline_left(written: str | Unread | None) -> str:
    """What the lifeline of a session it left running wrote to its stderr, said."""
    match written:
        case None:
            return "its lifeline left no stderr"
        case Unread(reason=reason):
            return f"its lifeline's stderr could not be read: {reason}"
        case "":
            return "its lifeline wrote nothing to its stderr"
        case str():
            return f"its lifeline's stderr: {tail(written)}"


def _written_to(path: Path) -> asyncio.Future[None]:
    """Done once anything is written to `path`, a file that is there: the kernel's word of it, a kqueue's, read on the
    loop as the kqueue turns readable, so no thread waits on it. Raises OSError for a file that cannot be watched."""
    loop = asyncio.get_running_loop()
    written: asyncio.Future[None] = loop.create_future()
    opened = os.open(path, os.O_RDONLY)
    watch = select.kqueue()
    try:
        _ = watch.control(
            [
                select.kevent(
                    opened,
                    select.KQ_FILTER_VNODE,
                    select.KQ_EV_ADD | select.KQ_EV_CLEAR,
                    select.KQ_NOTE_WRITE | select.KQ_NOTE_EXTEND,
                )
            ],
            0,
        )
    except BaseException:
        watch.close()
        os.close(opened)
        raise

    def heard() -> None:
        _ = watch.control(None, 1, 0)
        if os.fstat(opened).st_size and not written.done():
            written.set_result(None)

    def unwatched(_written: asyncio.Future[None]) -> None:
        _ = loop.remove_reader(watch.fileno())
        watch.close()
        os.close(opened)

    loop.add_reader(watch.fileno(), heard)
    written.add_done_callback(unwatched)
    # Asked once the watch is armed: what was written before it was is in the file already.
    if os.fstat(opened).st_size:
        written.set_result(None)
    return written


async def _armed(clock: Clock, armed: Path, written: asyncio.Future[None], lifeline: ClaudeCode) -> None:
    """Returns once the lifeline has written its word into `armed`, its trap set, as `written` wakes the start to read;
    Unstartable where it ended first, or wrote none within an open's time."""
    await wait_first(clock, (written, lifeline.exit), OPEN_SECONDS)
    # [LAW:one-source-of-truth] the file says it, whether or not its watch has been read yet: a lifeline that wrote its
    # word and ended after is armed, and its end is the running brain's to say.
    if (await asyncio.to_thread(armed.stat)).st_size:
        return
    if lifeline.exit.done():
        raise Unstartable(
            f"the lifeline of the brain's session {said(lifeline.exit.result())} before it said its trap was set"
        )
    raise Unstartable(f"the lifeline of the brain's session had not said its trap was set after {OPEN_SECONDS:g}s")


def _watched(processes: Processes, made: Printed, answered_at: float) -> asyncio.Future[None]:
    """The watch on the exit of the brain's pane's process, armed from tmux's answer: done at once for a pane that has
    ended already, its pid gone or taken by a later process. Unstartable where it cannot be watched, or told from a
    later process."""
    try:
        # [LAW:no-ambient-temporal-coupling] watched from tmux's answer, its first word of the pane: whenever the pane's
        # process ends from here, before it has done anything or once fritter has ended, hands hears it.
        exited = processes.exited(made.pane_pid)
    except OSError as error:
        raise Unstartable(f"hands could not watch the brain's pane's process: {error}") from error
    # Asked once the watch is armed: a process under the pid that started after tmux answered took it from a pane that
    # has ended, and the watch is on that later process.
    match seen_again(processes, made.pane_pid, answered_at):
        case "running" | "gone":
            return exited
        case "taken":
            _ = exited.cancel()
            ended: asyncio.Future[None] = asyncio.get_running_loop().create_future()
            ended.set_result(None)
            return ended
        case Unseen(reason=reason):
            _ = exited.cancel()
            raise Unstartable(
                f"whether the brain's pane's process ({made.pane_pid}) is the one tmux made could not be read: {reason}"
            )


def write_command(workspace: Path, command: pane.PaneCommand) -> None:
    """`command` written into `workspace` for the brain's pane to run, whole, and readable by hands alone, never on a
    command line, which anyone on the machine can read with ps: its environment holds the brain's credentials. Raises
    Unstartable for one that holds a NUL, which no program can be handed."""
    # [LAW:parse-dont-validate] refused where hands holds it, rather than by the pane's spawn, which hands hears only as
    # the pane's traceback. A variable is named, never its value.
    if any("\0" in word for word in command.argv):
        raise Unstartable("fritter's command holds a NUL, which no program can be handed")
    if held := [name for name, value in command.environment.items() if "\0" in name + value]:
        raise Unstartable(f"the brain's environment holds a NUL in {held!r}, which no program can be handed")
    replace_whole(workspace / pane.COMMAND, command.text(), 0o600)


async def in_tmux(
    children: Children,
    pseudoterminals: Pseudoterminals,
    processes: Processes,
    station: Station,
    account: Account,
    argv: Sequence[str],
    workspace: Path,
) -> InTmux:
    """Run a slim Claude Code's command on `account` in the brain's tmux session on the user's default tmux server, the one
    `tmux attach` reaches, so a person can watch it and type into it. A start that fails, or is cancelled, leaves
    nothing of it running: what tmux has not yet made, and makes after, never starts fritter.

    `workspace` is a private directory, new to each start, for what the pane's process and hands share (pane.py)."""
    inherited = untapped(station.inherited)
    tmux = shutil.which("tmux", path=inherited.get("PATH"))
    if tmux is None:
        raise Unstartable("no tmux is on the PATH to run the brain in")
    # [LAW:effects-at-boundaries] exception: tmux names its socket directory by the real uid, which Processes, whose user is
    # the effective one, does not say; promptctl-testing-c3u.fhu part 4 runs the brain on the server tmux picks, and names
    # no socket.
    socket = socket_directory(inherited, os.getuid()) / "default"
    socket.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    session = brain_session(station.config_dir)
    lifeline_err = station.config_dir / LIFELINE_ERR
    # Two brains on one config directory would share one conversation: one an earlier hands left is ended first. That
    # hands' lifeline ended its session at its end, so one left is the lifeline's failure, said with what it wrote.
    match await ran_at(children, Path(tmux), socket, _ending(session)):
        case TmuxExit(code=0):
            logger.error(
                f"ended tmux session {session}, a brain an earlier hands left running: {_lifeline_left(_written(lifeline_err))}"
            )
        case TmuxUnstarted(reason=reason):
            raise Unstartable(f"the brain's tmux server could not be asked: {reason}")
        case Unanswered() as unanswered:
            raise Unstartable(f"the brain's tmux server did not answer: {unanswered.reason}")
        case TmuxExit(err=err) if not holds_no_session(err):
            raise Unstartable(
                f"the brain's tmux server did not end a session left by an earlier hands: {err.decode(errors='replace').strip()}"
            )
        case TmuxExit():
            pass
    # A pane is otherwise given the tmux server's own environment, which would carry what environment() keeps out; and
    # set as it is, by Python, whatever a name holds, which a shell would refuse as no identifier.
    env = {
        name: value
        for name, value in {
            **environment(station.config_dir, station.through, station.inherited),
            **entrypoint(account),
        }.items()
        if name not in pane.TMUX_GIVEN
    }
    write_command(workspace, pane.PaneCommand(list(argv), env))
    armed = workspace / ARMED
    armed.touch(mode=0o600)
    # [LAW:single-enforcer] hands' end, a crash among them, ends the session: the end of the terminal this holds as its
    # controlling process ends its read, the claim (pane.claim, as sh makes it) taken first so a session tmux makes after
    # never starts fritter. No signal ends it: hands' own stop of it leaves the session hands' to end, and a stray hangup
    # leaves it be. What it writes to its stderr is kept for the next start, which reads it of a session it left.
    _ = (workspace / LIFELINE).write_text(
        "trap '' HUP\n"
        f"exec 2>{shlex.quote(str(lifeline_err))}\n"
        f"echo armed >>{shlex.quote(str(armed))}\n"
        "read _\n"
        f"mkdir {shlex.quote(str(workspace / pane.CLAIMED))} 2>/dev/null\n"
        f"{shlex.join([tmux, '-S', str(socket), *_ending(session)])} </dev/null >/dev/null\n"
    )
    # [LAW:no-silent-failure] a start that fails, or is cancelled at any of its waits, ends whatever it has made.
    async with contextlib.AsyncExitStack() as made:
        # Watched before the lifeline starts, so its word is never missed.
        word = _written_to(armed)
        _ = made.callback(word.cancel)
        match await pseudoterminals.start(["/bin/sh", str(workspace / LIFELINE)], station.cwd, inherited):
            case NeverStarted(error=error):
                raise Unstartable(f"the lifeline of the brain's session could not be started: {error}")
            case lifeline:
                _ = made.push_async_callback(lifeline.stop)
        # [LAW:no-ambient-temporal-coupling] the session is made once the lifeline has said its trap is set: a hangup of
        # hands' end that came before would end the lifeline unsaid, and leave the session it never ends.
        await _armed(children.clock, armed, word, lifeline)
        # Until tmux has said which pane it made, whatever it makes is ended with the session, and never starts fritter.
        _ = made.push_async_callback(_unmade, children, tmux, socket, session, workspace)
        # In hands' own environment, never the brain's: a server this starts gives the user's own windows its
        # environment. Within an open's time, as it may start the user's server, which loads their configuration first.
        match await ran_at(
            children,
            Path(tmux),
            socket,
            (
                "new-session",
                "-d",
                "-P",
                "-F",
                PRINTED,
                "-s",
                session,
                "-x",
                str(COLS),
                "-y",
                str(ROWS),
                "-c",
                str(station.cwd),
                sys.executable,
                "-I",
                str(PANE_PROCESS),
                str(workspace),
                ";",
                # Named plainly: tmux finds no session by =name in the command list that makes it.
                # Said here, whatever the user's own tmux.conf says, as the brain's life rests on each: kept with no client
                # attached, which is how it runs; and its window closed with fritter.
                "set-option",
                "-t",
                session,
                "destroy-unattached",
                "off",
                ";",
                "set-option",
                "-w",
                "-t",
                f"{session}:",
                "remain-on-exit",
                "off",
                ";",
                # Read, not said, as it is the server's, for all of the user's sessions: a server that exits once no client is
                # attached ends the brain, which runs with none.
                "show-options",
                "-sv",
                "exit-unattached",
            ),
            OPEN_SECONDS,
            environment=inherited,
        ):
            case TmuxExit(code=0, out=out):
                answered = out
            case TmuxExit(err=err):
                raise Unstartable(f"tmux did not make the brain's session: {err.decode(errors='replace').strip()}")
            case TmuxUnstarted(reason=reason):
                raise Unstartable(f"the brain's tmux server could not be asked: {reason}")
            case Unanswered(reason=reason):
                raise Unstartable(f"the brain's tmux server did not answer: {reason}")
        # The pane tmux made, then whether its server exits once no client is attached to it.
        first, _, unattached = answered.partition(b"\n")
        if (made_pane := printed(first)) is None or unattached not in (b"on\n", b"off\n"):
            raise Unstartable(
                f"tmux made the brain's session with an answer hands cannot read: {tail(answered.decode(errors='backslashreplace'))!r}"
            )
        answered_at = children.clock.wall().timestamp()
        running = InTmux(
            children,
            processes,
            made_pane,
            answered_at,
            _watched(processes, made_pane, answered_at),
            lifeline,
            tmux,
            socket,
            session,
            workspace,
        )
        # [LAW:single-enforcer] handed over once: from here the running brain's stop ends all the start made.
        _ = made.pop_all()
    if unattached == b"on\n":
        await running.stop()
        raise Unstartable(
            "the user's tmux server exits once no client is attached to it (exit-unattached on), and the brain runs with none attached"
        )
    return running


class BrainGone(Exception):
    """The brain ended while a turn waited on it, or before one was asked."""


class StopUnrecorded(Exception):
    """The brain's Claude Code did not stop the turn hands pressed Escape for, as the model reads it: the stop is no stop."""


class Seen(enum.Enum):
    """[LAW:types-are-the-program] What one look at the brain's screen found of a prompt that takes keys, as `typable`
    reads it, in the words an Untaken says it in: never the screen, so no error can quote one."""

    WORDS = "its prompt holding words"
    EMPTY = "its prompt empty"
    # Two captures SETTLE_SECONDS apart showed input boxes that differ.
    CHANGING = "its prompt being drawn"


# [LAW:types-are-the-program] What one look at the brain's screen found: a prompt that takes keys, as it was, or why the
# prompt takes none.
type Found = Seen | Untypable


class Untaken(Exception):
    """The brain was not typed a turn within its take, or was typed one and never took it: it is on a screen that is not
    its input. `found` is what the take's last look found: never the screen, so no error can quote one."""

    def __init__(self, said: str, found: Found | BrainGone | None) -> None:
        super().__init__(said)
        self.found = found


class TypedNothing(Untaken):
    """[LAW:types-are-the-program] The brain was typed no turn within its take of `take` seconds: no look found its prompt
    empty before it ran out, and one that found it so as it ran out types nothing. `found` is what the last look to
    finish found, None where none had; a look that could not read the screen raised BrainGone, the take's end."""

    def __init__(self, take: float, found: Found | None) -> None:
        looked = (
            "no look at its screen had finished"
            if found is None
            else f"the last look at its screen found {_finding(found)}"
        )
        # Only where Claude Code's first screens are among what draws no prompt input.
        hint = (
            "; if it is on one of Claude Code's first screens, `hands login` answers them"
            if found == "no_input"
            else ""
        )
        super().__init__(f"the brain was typed no turn in {take:g}s: {looked}{hint}", found)


class NotTaken(Untaken):
    """[LAW:types-are-the-program] The brain was typed a turn and did not take it within its take of `take` seconds.
    `found` is what a look then found, or the BrainGone that stopped it reading the screen. [LAW:no-silent-failure] it
    claims no cause it cannot tell apart: words at the prompt are a chord that sent nothing (as an edit to the brain's
    keybindings.json leaves it) or words Claude Code has yet to read; an empty prompt, a dialog that dropped the paste or
    a turn Claude Code took whose hook has yet to come."""

    def __init__(self, take: float, found: Found | BrainGone) -> None:
        super().__init__(
            f"the brain did not take the turn typed into it in {take:g}s; a look then found {_finding(found)}", found
        )


def _finding(found: Found | BrainGone) -> str:
    """[LAW:one-source-of-truth] What a look found, as an Untaken says it."""
    match found:
        case BrainGone():
            return f"nothing, as {found}"
        case Seen():
            return found.value
        case "no_input":
            return "no prompt input"
        case "bash_mode":
            return "its prompt in bash mode"
        case "keys_held":
            return "its prompt with the keys held below it"


def _seen(box: Box | Untypable) -> Found:
    """[LAW:one-source-of-truth] What `typable`'s reading of one capture is, as a look says it."""
    match box:
        case Box(drafted=drafted):
            return Seen.WORDS if drafted else Seen.EMPTY
        case _:
            return box


def _seen_fact(seen: Found | BrainGone | None) -> str:
    """[LAW:one-source-of-truth] What a take's last look found, as the `untaken` fact its turn's event carries."""
    match seen:
        case Seen():
            return seen.name.lower()
        case str():
            return seen
        case BrainGone():
            return "unread"
        case None:
            return "unlooked"


class NotLoggedIn(Exception):
    """The brain's config directory holds no login to Anthropic's own API, the one host whose requests hands' proxy
    hears, so every turn would fail or go unheard."""


class LoginFailed(Exception):
    """Claude Code's own login did not finish; whatever login the brain held before, it still holds."""


@dataclass(frozen=True)
class Login:
    """What `hands login` left the brain holding: its account, and why it took Claude Code's first run, if it did."""

    account: Account
    first_run: str | None


# The logins `claude auth login` makes, each named by its own flag: a Claude plan, or an Anthropic Console key.
type Method = Literal["claudeai", "console"]

# [LAW:one-source-of-truth] the authMethod `claude auth status` says of each login once it is made.
AUTH_METHODS: dict[Method, str] = {"claudeai": "claude.ai", "console": "api_key"}


def login(
    children: Children,
    config_dir: Path,
    pin: pinned.Pin,
    machine: configdir.Machine,
    route: ApiRoute,
    inherited: Mapping[str, str],
    method: Method,
) -> Login:
    """Log `config_dir` in with Claude Code's own login, at this terminal, in the directory the brain runs in; the
    account it holds after.

    A config directory whose first screens are unanswered gets Claude Code's first run, its screens, its login among
    them, answered once here: `claude auth login` alone leaves them for the brain's first start, where nobody is at its
    keyboard. Its claude is `pin`'s, as the start's. `method` is the login asked for: `claude auth login` makes it, and on the first run's login screen, which
    offers every login, it is the one to pick. Raises LoginFailed when the brain holds another after."""
    before = configdir.read(config_dir, pin, machine)
    # [LAW:single-enforcer] what any run of hands' own Claude Code is refused on, the start's included, checked before
    # this one, which would sync what the brain's settings do not keep out. Its first screens are this run's to answer.
    match configdir.runnable(before):
        case Runnable(claude=PinnedClaude(path=claude)):
            pass
        case refused:
            raise Unstartable("; ".join(refused))
    first_run = "; ".join(configdir.unanswered(before)) or None
    # [LAW:one-source-of-truth] the brain's own claude, environment, and settings sources, so the login lands in its config
    # directory, which the daemon reads, no credential of this shell's stands in for the one being made, and the first
    # run's screens are answered under the settings the brain starts with.
    argv, ran = (
        (["auth", "login", f"--{method}"], "`claude auth login` for the brain")
        if first_run is None
        else (["--setting-sources", "user"], "the brain's first run of Claude Code")
    )
    # [LAW:single-enforcer] exception: run in hands' own process group, the terminal's foreground job, so it reads the
    # keyboard the person logging in types at; a session of its own, as SpawnedChildren starts each child in, has no terminal.
    import subprocess

    signed = subprocess.run([claude, *argv], cwd=workdir(config_dir), env=environment(config_dir, route, inherited))
    if signed.returncode != 0:
        raise LoginFailed(f"{ran} exited {signed.returncode}")
    # A first run quit before its last screen exits 0 as one that answered them all.
    if screens := configdir.first_screens(configdir.read(config_dir, pin, machine)):
        raise Unstartable("; ".join(screens))
    held = logged_in(children, claude, config_dir, route, inherited)
    # [LAW:no-silent-failure] a first run's screen, or a login its settings.json sets ahead of the one made, can leave the
    # brain on another login than the one asked for.
    if held.method != AUTH_METHODS[method]:
        raise LoginFailed(f"the brain holds {held}, not the {AUTH_METHODS[method]} login asked for")
    return Login(held, first_run)


def starting_settings(config_dir: Path) -> bool:
    """Writes the settings.json a brain home starts with when it has none; whether it wrote one. One that is there is
    left as it is: the brain's settings are its directory's to say."""
    # [LAW:one-source-of-truth] the syncs configdir.runnable refuses on unless kept out, and the mode the README says the
    # brain runs in.
    starting = {**dict.fromkeys(configdir.KEPT_OUT, False), "permissions": {"defaultMode": "default"}}
    config_dir.mkdir(parents=True, exist_ok=True)
    try:
        with (config_dir / configdir.SETTINGS).open("x") as made:
            json.dump(starting, made, indent=2)
    except FileExistsError:
        return False
    return True


def logged_in(
    children: Children, claude: Path, config_dir: Path, route: ApiRoute, inherited: Mapping[str, str]
) -> Account:
    """The account `config_dir` is logged in as, asked of `claude`, its pinned Claude Code; raises NotLoggedIn, naming the
    command that makes a login, when it has none, or one on a provider other than Anthropic's API, and Unstartable when
    Claude Code could not be asked.

    Asked as hands starts and by `hands check`, before any brain runs to say it; never by a weigh of an edit, which starts
    no Claude Code (hands.daemon.preflight). A login lost since the start is the brain's own API answers' to say
    (promptctl-phone-app-9d9y.h4s)."""
    asked = children.run_blocking(
        str(claude), "auth", "status", env=environment(config_dir, route, inherited), limit=AUTH_STATUS_SECONDS
    )
    match asked:
        case Ran(ending=Exited(), out=out):
            return _account(config_dir, asked, out.data)
        case Ran() | NeverStarted() | Unreaped() | Lost():
            # No answer says nothing of the login: it is the brain's Claude Code that could not be asked, not a login to make.
            raise Unstartable(f"`{claude} auth status` {said(asked)}")


def _account(config_dir: Path, asked: Ran, out: bytes) -> Account:
    """The account `claude auth status` printed `out` for, as `logged_in` says it."""
    try:
        status = Payload.parse(out)
        if not status.flag("loggedIn"):
            raise NotLoggedIn("the brain has no login: `hands login` gives it one")
        # [LAW:no-silent-failure] hands' proxy hears what the brain says at the API's host alone: a brain on another
        # provider would be tunnelled past it, unheard. hands' environment never chooses one (FOREIGN_LOGINS).
        if (provider := status.text("apiProvider")) != "firstParty":
            raise NotLoggedIn(
                f"the brain reaches Claude through {provider}, not the Anthropic API hands' proxy forwards to: {config_dir / 'settings.json'} or the machine's managed settings choose {provider}"
            )
        return Account(status.text("authMethod"), status.optional_text("email") or status.optional_text("apiKeySource"))
    except Rejected as error:
        raise NotLoggedIn(
            f"`claude auth status` for the brain {said(asked)}, answering {out[:200]!r}, not its status: {error}"
        ) from None


@dataclass(frozen=True)
class BrainAnswered:
    """The end of a brain turn by itself: the model told the turn of Claude Code's that answered what it typed, under the
    prompt id of the Stop that ended it, or with what the API failed it with. Its words are on the wire."""

    # The prompt id the turn was told under: its Stop's, which its last transcript records carry too.
    prompt: str | None
    # What its StopFailure said failed it, read once as it ended (`ClaudeTurns.end`): an expired login, or the failure as
    # Claude Code said it.
    error: StopFailed | LoginExpired | None


@dataclass(frozen=True)
class BrainStopped:
    """The end of a brain turn by the Escape hands pressed when it was asked to stop it (`Brain.interrupt`): once the
    model tells the turn of Claude Code's it stopped, or at once when none of it ran. The ids it went by are on its
    event."""


# How a turn of the brain's ended.
BrainEnded = BrainAnswered | BrainStopped


# Compared by identity: each is its own request, however alike two calls are.
@dataclass(frozen=True, eq=False)
class Asked:
    """A permission the brain's own setup asks about, as the brain's model holds it at its hook while the user is asked:
    settled once, by what they answer, by its hook's day running out, or by the turn's end, whichever comes first.

    [LAW:one-source-of-truth] a view of the model's held request, not a second record of it: open while the model holds
    it, settled through the model, and decided as its hook is answered, so the stage, the event and Claude Code read
    one fact."""

    permission: Permission
    request: RequestId
    replying: "asyncio.Future[HookReply]"
    sessions: Sessions
    session: SessionId

    @property
    def open(self) -> bool:
        return holds(self.sessions.live_session(self.session), self.request)

    def settle(self, decision: Allow | Deny) -> None:
        # The first to settle it answers its hook; any later one is NotWaiting, and changes nothing.
        self.sessions.answer(self.request, decision)

    async def decided(self) -> Allow | Deny | DenyAndInterrupt:
        """What its hook was sent, once it was."""
        match refused(await asyncio.shield(self.replying)):
            case Allow() | Deny() | DenyAndInterrupt() as decision:
                return decision
            case other:
                # [LAW:no-silent-failure] the model answers a permission only with these: anything else is a bug.
                raise ValueError(f"permission request {self.request} was answered {other}, which answers no permission")


def _unanswered(event: str) -> Mapping[str, object]:
    """What a hook the brain posted is answered when hands broke handling it: a dialog refused, any other hook let go."""
    match event:
        case "PermissionRequest":
            return hook_output(Deny(BROKEN))
        case "Elicitation":
            return DECLINED
        case _:
            return {}


def refused(reply: HookReply) -> Allow | AllowWith | Approve | Deny | DenyAndInterrupt:
    """What a brain dialog's hook is sent for the model's reply. The model lets a brain dialog go only when Claude Code
    went on past it unanswered (at its prompt, a prompt typed, the session's end): never once its tool ran, since the
    brain posts no PostToolUse or PostToolUseFailure (BRAIN_HOOKS). Left to Claude Code's own dialog, nobody would see it on the
    brain's screen and its turn would wait on it, so it is refused instead."""
    match reply:
        case Withdraw():
            return Deny(LET_GO)
        case Allow() | AllowWith() | Approve() | Deny() | DenyAndInterrupt():
            return reply


@dataclass
class _Turn:
    """A turn asked of the brain: what it typed, whether Claude Code took it, and the facts its event carries. Which of
    Claude Code's turns answers it, and when that one is over, is the model's to say (`Brain._told`)."""

    answered: asyncio.Future[BrainEnded]
    taken: asyncio.Future[None]  # resolved when Claude Code took what the turn typed
    # Resolved once the turn's typing is over, however it went: then it is taken, or never will be.
    tried: asyncio.Future[None]
    # Told of each permission the turn holds at its hook, to put it to the user.
    asks: Callable[[Asked], None]
    # The turn's own unit of work, begun as it was asked: each dialog it holds is a part of it.
    began: Begun
    # How long the turn has to be taken, read once as it is asked: its typing and its stop wait the same time.
    take: float
    # What the turn types into the brain's input.
    typed: PromptText
    # The tools the turn's latest request offered the model: what the brain's own setup gave it, beside hands' tools.
    offered: tuple[str, ...] = ()
    # The prompt id Claude Code took what was typed under, as its UserPromptSubmit names it: a turn's own, the running
    # turn's, or, while the last one's Stop hooks still ran, the last one's.
    taken_under: PromptId | None = None
    # Whether that id was of a turn Claude Code already had, so it queued what was typed behind or into that turn.
    queued: bool = False
    # The turn of Claude Code's that runs what it typed, as `ClaudeTurns` holds it: the one its words opened, or were
    # filed into, or, once its telling found them still waiting, the turn they run as behind it. None until taken.
    running: "ClaudeTurn | None" = None
    # The id the model told the turn that answers it under, stopped or not: its answer, or what it got as far as.
    told: PromptId | None = None
    # Whether hands pressed the Escape that stops it: then it ends BrainStopped once Claude Code holds nothing of it
    # (`Brain._escape`, once `_clear` returns), and its telling, if the model told it, has been heard.
    stopped: bool = False
    # Whether the turn's words have gone to the brain: only then can a prompt Claude Code takes be them, and words it
    # takes the same before then are another turn's, typed earlier.
    pasted: bool = False
    # What broke in the brain's own work for the turn: it ends with this once Claude Code's turn is stopped.
    broken: BaseException | None = None
    # Why the order of the brain's turns was lost while this one was in flight, if it was (`Brain._lost`).
    order_lost: str | None = None

    def typed_as(self, words: str) -> bool:
        """[LAW:single-enforcer] whether `words`, a prompt Claude Code took or holds, are what the turn typed, as Claude
        Code keeps a prompt (`kept`)."""
        return kept(words) == kept(self.typed)


class Unran(Exception):
    """Words typed for a turn, waiting to run as the turn behind another, whose turn ended before Claude Code ran them."""


class WorkCancelled(Exception):
    """Work of the brain's own that was cancelled, which nothing in the brain does: the turn it was kept for ends with
    it."""


class OrderLost(Exception):
    """Claude Code went on before hands heard which of its turns it ran: a prompt hook answered past its declared
    timeout, or a Stop let go before it was decided. Which turn ran what is not guessed: every turn open then fails."""


class Adrift(Exception):
    """hands no longer knows which conversation the brain's Claude Code is in, or cannot hold it for the next start."""


class SessionLeft(Exception):
    """The brain's Claude Code left the conversation its turns ran in, by a /clear or a /resume at its keyboard: nothing
    of them runs on there."""


# [LAW:one-type-per-behavior] what opened a turn of Claude Code's that hands did not type, as a table: each row a kind and
# the prompt it is known by. A turn of another kind, a scheduled prompt's say, is one more row, and nothing that matches
# a turn to its end reads the kind.
OPENERS: list[tuple[str, re.Pattern[str]]] = [
    # A background task's result: the notification alone, or inside the system reminder Claude Code wraps it in.
    ("notified", re.compile(r"\s*(<system-reminder>\s*)?<task-notification>")),
]
# A turn hands typed, and one of no kind in OPENERS.
TYPED, OTHER = "typed", "other"


def opener(words: str) -> str:
    """The kind of turn a prompt hands did not type opens."""
    return next((kind for kind, prompt in OPENERS if prompt.match(words)), OTHER)


# Compared by identity: each is its own turn of Claude Code's, however alike two are.
@dataclass(eq=False)
class ClaudeTurn:
    """A turn of Claude Code's in the brain, heard opening and not yet told: [LAW:one-source-of-truth] what the brain
    and its stage both read for which of Claude Code's turns runs and when it ends (`ClaudeTurns`)."""

    # The ids it goes by: its prompt hook's; none, for words queued behind a turn, until its telling names it.
    ids: frozenset[PromptId]
    # What opened it: TYPED, or a kind of OPENERS, or OTHER.
    opener: str
    # Resolved by its telling, or failed when the brain exits or the order of its turns is lost.
    ended: "asyncio.Future[BrainAnswered]"
    # Whether a turn hands typed is answered by it: its words opened it, or were filed into it, or wait to run as it.
    awaited: bool = False
    # How its telling was found to be its: by an id they share, or as the turn behind the one told before it.
    matched: Literal["id", "behind"] | None = None


class ClaudeTurns:
    """[LAW:no-ambient-temporal-coupling] the one owner of which of Claude Code's turns runs in the brain and which
    telling ends each, moved only by what the brain's model hands over, in its order (`Brain._took`, `Brain._told`).

    Every turn but one opens under a prompt hook, which holds Claude Code until hands has heard it, so a turn is known by
    its id before its first request leaves. The one no hook opens is words left waiting at a telling, which Claude Code
    runs once that telling's Stop is let go: it is known as the turn behind, named by the first telling no turn held
    goes by. Both rest on the brain's hooks being waited on (hookconfig's brain table); when one is not, every turn
    open is `failed` (`Brain._lost`), and none is guessed."""

    def __init__(self, ended: Callable[[ClaudeTurn, TurnEnding | None], None]) -> None:
        # Told of each turn as it ends, in the step it ends, with how its telling heard its end, or None where no telling
        # ended it: what rides it ends with it (`Brain._settle`).
        self._on_end = ended
        self._open: list[ClaudeTurn] = []
        # The turn Claude Code runs now: the last one opened, while it is open, or the turn behind once the one ahead ends.
        self._current: ClaudeTurn | None = None
        # The ids of every turn ended: a telling that goes by one is told again of a turn over (another Stop hook blocked
        # its Stop, or its order was lost while Claude Code still ran it), and ends no turn open.
        self._ended: set[PromptId] = set()
        # Whether which turn Claude Code runs is unknown, since its order was lost (`lost`): known again at the next prompt
        # hook, and until then no turn behind is taken for the one running.
        self._unknown = False

    @property
    def current(self) -> ClaudeTurn | None:
        return self._current

    @property
    def open(self) -> tuple[ClaudeTurn, ...]:
        return tuple(self._open)

    @property
    def opened_itself(self) -> tuple[ClaudeTurn, ...]:
        """The open turns Claude Code opened itself, of a kind OPENERS knows: spoken to their end, never stopped for a
        turn typed. A turn of words it took as none hands typed is no turn's, and is stopped before the next (`_taking`)."""
        kinds = {kind for kind, _ in OPENERS}
        return tuple(running for running in self._open if running.opener in kinds)

    def opened(self, prompt: PromptId, kind: str, awaited: bool) -> ClaudeTurn:
        """A turn its prompt hook opened under `prompt`: Claude Code runs it now, as it runs one prompt at a time."""
        self._unknown = False
        return self._run(ClaudeTurn(frozenset({prompt}), kind, asyncio.get_running_loop().create_future(), awaited))

    def behind(self, kind: str, awaited: bool) -> ClaudeTurn:
        """The turn words left waiting run as, next, which its Stop holds back until now: one turn, however many words
        wait, so words that join one already waiting run in it, and it is awaited once any of them is hands'."""
        running = next((running for running in self._open if not running.ids), None)
        if running is None:
            running = ClaudeTurn(frozenset(), kind, asyncio.get_running_loop().create_future(), awaited)
            self._open.append(running)
            # [LAW:no-ambient-temporal-coupling] it runs once the turn ahead of it ends (`_end`), never while that one
            # still sends its requests; nor while which turn runs is unknown.
            if self._current is None and not self._unknown:
                self._current = running
            return running
        running.awaited = running.awaited or awaited
        return running

    def filed(self, prompt: PromptId) -> ClaudeTurn | None:
        """The open turn words filed under `prompt` were filed into."""
        return next((running for running in self._open if prompt in running.ids), None)

    def summarised_by(self, told: Summarise) -> ClaudeTurn | None:
        """The open turn `told` is of, not yet ended (`end`): the one it shares an id with, or else the turn behind no
        telling has named yet, which this one names; None for a telling of no turn heard opening, or of one already over."""
        if not self._ended.isdisjoint(told.ids):
            return None
        running = next((running for running in self._open if not running.ids.isdisjoint(told.ids)), None)
        if running is not None:
            running.matched = "id"
        else:
            # A telling that goes by no id is of no turn: it names none, the turn behind included.
            running = next((running for running in self._open if not running.ids), None) if told.ids else None
            if running is None:
                return None
            running.ids, running.matched = told.ids, "behind"
        return running

    def end(self, running: ClaudeTurn, told: Summarise) -> None:
        """Ends `running` as `told` tells it."""
        self._end(running)
        match told.ending:
            case ToldByStop(failure=StopFailed() as failure):
                error = expired(failure)
            case ToldByStop() | ToldByRecord():
                error = None
        running.ended.set_result(BrainAnswered(told.turn, error))
        self._on_end(running, told.ending)

    def lost(self, error: BaseException) -> tuple[ClaudeTurn, ...]:
        """Ends every open turn with `error`, as `failed`, where Claude Code may still run one of them: which it runs is
        unknown until its next prompt hook."""
        self._unknown = True
        return self.failed(error)

    def failed(self, error: BaseException) -> tuple[ClaudeTurn, ...]:
        """Ends every open turn with `error`: what of them Claude Code still runs is no turn's from here on."""
        failed = self.open
        for running in failed:
            self.fail(running, error)
        return failed

    def fail(self, running: ClaudeTurn, error: BaseException) -> None:
        """Ends `running` with `error`, as no telling of it will: words Ctrl-C cleared before they ran as the turn behind."""
        self._end(running)
        running.ended.set_exception(error)
        # Said by whoever waits on it, or by the brain itself: not again by asyncio.
        running.ended.exception()
        self._on_end(running, None)

    def _run(self, running: ClaudeTurn) -> ClaudeTurn:
        self._open.append(running)
        self._current = running
        return running

    def _end(self, running: ClaudeTurn) -> None:
        self._open.remove(running)
        self._ended |= running.ids
        if self._current is running:
            # The turn behind runs next, if words wait to run as it.
            self._current = None if self._unknown else next((behind for behind in self._open if not behind.ids), None)


def reported(was: LoginExpired | None, running: ClaudeTurn, ending: TurnEnding | None) -> LoginExpired | None:
    """What the brain's turns say of its login once `running` has ended as `ending` heard it, given what they said
    before: an expired login where Claude Code ended it saying so, and nothing where its Stop ended it otherwise. A turn
    no telling ended, or one only the transcript's record told (an interrupt, whoever pressed the key), shows nothing of
    the login, so what was said before stands."""
    match (running.ended.exception() or running.ended.result(), ending):
        case (BrainAnswered(error=LoginExpired() as login), _):
            return login
        case (_, ToldByStop()):
            return None
        case _:
            return was


def model(clock: Clock, record: Record, told: Callable[[Story], None], took: Callable[[Submitted], None]) -> Sessions:
    """The brain's Claude Code session, as the one model of a Claude Code turn reads every working session, in a registry
    of its own: where each prompt's words went handed to `took`, and each turn it tells to `told`, in the order the model
    decided them.

    [LAW:one-type-per-behavior] the registry working sessions live in, another of it: its effects are the same, and of
    them only the summaries are the brain's to hear. It works in an empty directory, so no repository is read; and what
    its turns say is the brain's stage's to say, from the wire, never what the model makes of its session.
    """
    # [LAW:one-source-of-truth] the brain's Stop held as long as its hook declares it is waited on (hookconfig).
    # It types into no session and reads no pane: the brain types into its own Claude Code through its BrainTypist.
    return Sessions(
        clock,
        record,
        typist=untyped,
        keyboards=unread,
        story_sink=told,
        heard_sink=_ignored,
        submitted_sink=took,
        stop_hold=TAKE_SECONDS,
    )


def _ignored(_heard: Heard) -> None:
    """What the brain's session would have said of its progress: the stage says the brain's turn from the wire instead."""


class BrainTerminal(Protocol):
    """The terminal the brain's Claude Code runs in, as the brain reads and ends it: `InTmux`, or a test's."""

    @property
    def exit(self) -> "asyncio.Future[BrainEnding]":
        """How its process ended, once it has; or why hands let go of it unended."""
        ...

    @property
    def pane_pid(self) -> int:
        """The pid of the process its pane runs, which runs its fritter."""
        ...

    async def screen(self) -> str:
        """What it shows now, its attributes kept as SGR: read to act on, never to be said."""
        ...

    @property
    def err(self) -> str | Unread | None:
        """What its fritter has written to its stderr, which holds nothing of its screen; None while none is made; or why
        it could not be read."""
        ...

    @property
    def held(self) -> Mapping[str, Fact]:
        """What hands met of its hold on the terminal beside how it ended, as the facts of the brain's events."""
        ...

    async def stop(self) -> None:
        """Ends it, and returns once its exit is in, as its `exit` says: its process's end, or that hands let go of it
        unended."""
        ...


class BrainTypist(Protocol):
    """What types into the brain's Claude Code: fritter's `Typist`, or a test's."""

    @property
    def pid(self) -> int:
        """The Claude Code it types into."""
        ...

    def type(self, text: PromptText, submit: Submit) -> None: ...

    def press(self, key: Keystroke) -> None: ...


class Brain:
    """A running brain: a turn is asked with `ask`, which returns once the brain has said the turn is over."""

    def __init__(
        self,
        claude: BrainTerminal,
        fritter: int,
        session: BrainSession,
        typist: BrainTypist,
        taken: contextlib.AsyncExitStack,
        config_dir: Path,
        cwd: Path,
        record: Record,
        launched: Span,
        clock: Clock,
        reading: Callable[[Reader], Awaitable[None]],
    ) -> None:
        self._claude = claude
        self._fritter = fritter
        self._config_dir = config_dir
        self._session = session
        # [LAW:no-ambient-temporal-coupling] the launch's own start, once applied. The launch is up only once it is (`start`).
        self._launch_started: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        # [LAW:no-silent-failure] failed once hands no longer knows which conversation the brain is in, or cannot hold it
        # for the next start: the brain is answering nobody, and its run ends, saying why (`exited`).
        self._adrift: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        # What the plugin reported of the model and the context used as Claude Code started its session, or that what came
        # does not parse (`reported`).
        self._reported: asyncio.Future[RunningOn | NoReport] = asyncio.get_running_loop().create_future()
        self._typist = typist
        # The Claude Code fritter wrapped, and where it works: what its own hooks do not say of it.
        self._pid = typist.pid
        self._cwd = cwd
        # [LAW:single-enforcer] what the brain's start took for it beside its terminal: its listener, the posting it
        # answers hooks with, and its sockets, let go of by the brain alone, as it stops, after its own steps (`_shut_down`).
        self._taken = taken
        self._record = record
        # What the brain does that no turn asked for is a part of its launch, in the launch's trace.
        self._launched = launched
        # [LAW:no-ambient-temporal-coupling] the brain's one clock, handed to it: every bound it keeps and every wait it
        # makes is read off it and waited on it.
        self._clock = clock
        # [LAW:one-source-of-truth] Claude Code's turns in the brain, as the one model of a turn reads them: which runs,
        # which waits in its queue, and which is over.
        self._sessions = model(clock, record, self._told, self._took)
        # [LAW:single-enforcer] the brain's status and transcript, read as every working session's are, on the same period.
        self._reader = Reader(self._sessions, Tails(self._sessions), self._apply)
        # [LAW:single-enforcer] the input is the user's, and only two things are ever typed into it: a turn, and the
        # keys that stop one. A turn keeps it until its hook says Claude Code took the turn, and a stop's keys go in alone.
        self._input = asyncio.Lock()
        # [LAW:no-ambient-temporal-coupling] the turn in flight is the brain's own state, not its asker's: it is over
        # when the model tells the turn that answers it, whether or not anyone still waits on it, and the next is typed only then.
        self._turn: _Turn | None = None
        # [LAW:one-source-of-truth] which of Claude Code's turns runs, and which telling ends each.
        self._claude_turns = ClaudeTurns(self._settle)
        # [LAW:one-source-of-truth] what the brain's turns last said of its login: an expired login, from the latest turn
        # Claude Code ended saying so, until a later one it ended says otherwise (`reported`).
        self._login: LoginExpired | None = None
        # [LAW:no-ambient-temporal-coupling] set, and replaced, each time what the model applied has been heard (`_heard`):
        # what a clear waits on to see Claude Code hold nothing of what it stopped, re-read from the model each time it moves.
        self._moved = asyncio.Event()
        # The brain's own work (`_keep`), each task until it ends: none is ended but by itself (`drained`).
        self._own_work: set[asyncio.Task[None]] = set()
        # [LAW:no-ambient-temporal-coupling] the brain's one shutdown, begun by the first stop and awaited by every one: no
        # turn is asked of a brain once it is begun.
        self._shutdown: asyncio.Task[None] | None = None
        # When the last stop pressed Ctrl-C, on the brain's clock.
        self._cleared = float("-inf")
        # [LAW:no-ambient-temporal-coupling] the turn last pasted and not taken, until the next prompt Claude Code takes:
        # it reads its input in order, so only that one can be its words, taken late.
        self._untaken: _Turn | None = None
        with continuing(launched):
            # Claude Code's status and transcript, read for as long as `reading` reads them (`read_every`).
            self._reading = asyncio.ensure_future(reading(self._reader))
            self._exit = asyncio.ensure_future(self._run_out(begun(self._clock)))

    @property
    def pid(self) -> int:
        """The brain's fritter."""
        return self._fritter

    @property
    def pane_pid(self) -> int:
        """The pane's process, which runs fritter and outlives it to write fritter's status into the brain's socket dir."""
        return self._claude.pane_pid

    async def ask(self, text: str, asks: Callable[[Asked], None]) -> BrainEnded:
        """One turn of the brain's, from its typing to its end; `asks` is told of each permission the turn holds for the user."""
        # [LAW:no-ambient-temporal-coupling] one turn in flight at a time: the next is asked once the one before is answered,
        # and refused, before and after any wait, once the brain has ended or is being stopped.
        while True:
            # An end already heard is the reason, whether or not a stop came after it.
            if self._exit.done():
                raise BrainGone(f"{brain_ended(self._exit.result())} before it was asked")
            if self._shutdown is not None:
                raise BrainGone("the brain was being stopped when it was asked")
            if self._turn is None:
                break
            await asyncio.wait({self._turn.answered})
        loop = asyncio.get_running_loop()
        # Behind a space, as every prompt hands types: a leading / or ! is then the character it is.
        turn = self._turn = _Turn(
            loop.create_future(),
            loop.create_future(),
            loop.create_future(),
            asks,
            begun(self._clock),
            TAKE_SECONDS,
            Text(pasted(text)).typed,
        )
        # An asker that stops waiting leaves the turn to be typed and to run to its end, which is still the brain's to hear.
        self._keep(self._send(turn), turn)
        return await asyncio.shield(turn.answered)

    def current(self) -> ClaudeTurn | None:
        """The turn of Claude Code's the brain runs now, which its requests on the wire are of: None while it runs none
        it was heard opening."""
        return self._claude_turns.current

    def answering(self) -> ClaudeTurn | None:
        """[LAW:one-source-of-truth] the turn of Claude Code's that answers the turn in flight: None until it is taken,
        and moved, as `_told` moves it, to the turn behind once its words are found still waiting."""
        return None if self._turn is None else self._turn.running

    def interrupt(self, running: ClaudeTurn | None) -> bool:
        """Stops `running`, the turn of Claude Code's whose work was shown, as Escape at the brain's keyboard stops it, and
        says whether there was one to stop: the turn in flight, where `running` answers it, or none Claude Code has yet;
        else one Claude Code opened itself, which no turn in flight waits on, while it is open.

        [LAW:single-enforcer] the one way a turn is stopped, a broken one's included: `_stopping`, with the input held, so
        its keys go in alone, and what breaks it is `_broke`'s. The turn ends BrainStopped, unless it ended by itself first.
        """
        turn = self._turn
        if turn is not None and not turn.answered.done() and turn.running is running:
            self._keep(self._stop(turn), turn)
            return True
        if running is not None and running in self._claude_turns.opened_itself:
            self._keep(self._halt(running), None)
            return True
        return False

    async def _late(self, running: ClaudeTurn, prompt: PromptId) -> None:
        """Stops `running`, which the words of an untaken turn run in, taken late under `prompt`, with the input held:
        unless a turn in flight was taken since, which Claude Code, reading its input in order, filed into it. Then the
        asker's words run there too, and the turn runs on to answer them: a stop would end a turn they asked."""
        # [LAW:nothing-unseen] a stop hands decides itself is one event, from the wait for the input on: the words, the
        # turn they ran in, whether it was stopped, and what ended the stop short.
        with unit("brain.late", self._record, begun(self._clock)):
            async with self._input:
                turn = self._turn
                asked = turn is not None and not turn.answered.done() and turn.taken.done()
                stopped = running in self._claude_turns.open and not asked
                annotate(prompt=prompt, opener=running.opener, stopped=stopped)
                if stopped and (short := await self._clearing()) is not None:
                    fail(short)

    async def _halt(self, running: ClaudeTurn) -> None:
        """Stops a turn Claude Code opened itself, with the input held: over once its telling ends it (`_clear`). The input
        is held until the turn in flight is taken, so a turn typed behind `running` is stopped with it, as a turn is
        stopped (`_escape`): its words ran in `running`, or waited behind it, and the Escape stops them either way."""
        # [LAW:nothing-unseen] one event, from the wait for the input on: the turn halted, whether a turn in flight was
        # stopped with it, and what ended the stop short.
        with unit("brain.halt", self._record, begun(self._clock)):
            async with self._input:
                turn = self._turn
                with_turn = turn is not None and not turn.answered.done() and turn.taken.done()
                annotate(
                    prompts=tuple(sorted(running.ids)),
                    opener=running.opener,
                    open=running in self._claude_turns.open,
                    with_turn=with_turn,
                )
                if running not in self._claude_turns.open:
                    return
                if (
                    short := await (self._stopping(turn) if turn is not None and with_turn else self._clearing())
                ) is not None:
                    fail(short)

    async def _clearing(self) -> str | None:
        """Clears Claude Code for no turn in flight, and says what cut the clear short, for its stop's event: an end of the
        brain, or a stop Claude Code did not carry out. Anything else is raised on, for `_broke` to say.

        [LAW:one-source-of-truth] the turn of Claude Code's it stopped is ended by what the model reads of it, never here:
        one Claude Code did not stop runs on to its telling, and one the brain's end cut short failed as it exited
        (`_run_out`)."""
        try:
            await self._clear(None)
        except (BrainGone, StopUnrecorded) as error:
            return str(error)
        return None

    async def _stopping(self, turn: _Turn) -> str | None:
        """Stops the taken `turn`, with the input held: it ends BrainStopped once Claude Code holds nothing of it. Says
        what cut the stop short, as `_clearing` does, where the turn ended with it."""
        # Whatever way Claude Code's turn ends from here, it was stopped: an Escape went for it.
        turn.stopped = True
        try:
            await self._clear(turn)
        except (BrainGone, StopUnrecorded) as error:
            self._over(turn, error)
            return str(error)
        except Exception as error:
            # [LAW:single-enforcer] whatever else broke the clear ends the turn it stopped here, on every stop's path (`_stop`,
            # `_halt`), as its turn was stopped; and is raised on, for `_broke` to say.
            self._over(turn, error)
            raise
        except asyncio.CancelledError:
            # [LAW:no-silent-failure] a stop cut short by a cancel ends its turn too, whichever work it was kept as, so no
            # asker is left waiting: never with the CancelledError, which its asker did not ask for (`_kept`).
            self._over(turn, WorkCancelled("the brain's stop of its turn was cancelled"))
            raise
        # Over now Claude Code holds nothing of it: the turn the Escape stopped told, and the words it put back in the
        # input from Claude Code's queue, which Ctrl-C cleared, taken out of it.
        self._over(turn, BrainStopped())
        return None

    def _keep(self, work: Coroutine[None, None, None], turn: _Turn | None) -> None:
        """Runs on in a task of the brain's own, whoever asked for it, for `turn`, the turn in flight it was begun in."""
        # Named for what it is, which a cancel of it says (`_kept`).
        task = asyncio.create_task(work, name=work.__qualname__)
        self._own_work.add(task)
        task.add_done_callback(lambda done: self._kept(done, turn))

    def _kept(self, task: "asyncio.Task[None]", turn: _Turn | None) -> None:
        self._own_work.discard(task)
        if task.cancelled():
            # [LAW:no-silent-failure] nothing in the brain cancels its own work, only the end of the loop it runs on: the
            # turn it was kept for ends with it, so no asker is left waiting, and says so on its event; never a
            # CancelledError raised into an asker that did not cancel, nor a stop pressed again.
            if turn is not None:
                self._over(turn, WorkCancelled(f"the brain's own work was cancelled: {task.get_name()}"))
        elif (error := task.exception()) is not None:
            self._broke(turn, error)

    async def drained(self) -> int:
        """Returns once no work of the brain's own runs and the model performs nothing that would keep more (`_took`), and
        says how many tasks it waited on. A turn's end is no sign of that: a stop ends the turns it clears before its
        Ctrl-C goes. What the work raised is `_broke`'s to say.

        [LAW:no-ambient-temporal-coupling] the one point where the brain's own work is over. A clear ends within
        INTERRUPT_SECONDS and a take within its take, but a send ends only with its turn: what bounds a drain with a turn in
        flight is an interrupt of it, as the stop's."""
        waited = 0
        while True:
            # [LAW:dataflow-not-control-flow] the model first, every pass: what it performs may keep work (`_took`).
            await self._sessions.drained(self._session.id())
            if not (own := set(self._own_work)):
                return waited
            # `asyncio.wait`: what each ended with is `_kept`'s to hear, never raised into whoever waits.
            await asyncio.wait(own)
            waited += len(own)

    def _broke(self, turn: _Turn | None, error: BaseException) -> None:
        """[LAW:single-enforcer] what the brain's own work raised that nothing in it expected: said once, with where it
        came from, and the end of the turn it was done for, stopped as an Escape stops it, so no dialog of it is left open
        to drop the next turn's paste, its asker is answered, and the turns behind it are typed. A turn already over is ended
        already: what Claude Code still runs of it is no turn's (`_owner`), and is cleared before the next is typed
        (`_taking`), so its break ends nothing the turn in flight runs."""
        logger.opt(exception=error).error(f"the brain's own work failed: {error!r}")
        if turn is not None and turn is self._turn:
            # [LAW:single-enforcer] the turn's dialogs are refused, and it ends, in the step this is learned, whether or not
            # its stop's keys go in: the model keeps whichever ending came first.
            self._sessions.hear(Ending(self._session.id(), DenyAndInterrupt(BROKEN)))
            if turn.broken is None:
                turn.broken = error
                self._keep(self._stop(turn), turn)

    async def _send(self, turn: _Turn) -> None:
        # [LAW:nothing-unseen] the turn is one event of the brain's own, from its typing to its end, however long its asker
        # still waits on it: a turn left to run on is still heard to its end.
        with unit("brain.turn", self._record, turn.began):
            try:
                # [LAW:no-ambient-temporal-coupling] the input is the turn's from its first key until Claude Code says it
                # took the turn. Claude Code reads keys that reach it together as one paste, and a Return inside a paste
                # sends nothing: what was typed 10ms behind a turn joined the turn's prompt, or was left in the input with
                # it.
                try:
                    async with self._input:
                        await self._taking(turn)
                finally:
                    turn.tried.set_result(None)
            except (BrainGone, Untaken, StopUnrecorded) as error:
                self._over(turn, error)
            await asyncio.wait({turn.answered})
            running = turn.running
            # [LAW:nothing-unseen] which of Claude Code's turns answered it, and how its telling was found to be that one's.
            annotate(
                taken=turn.taken_under,
                queued=turn.queued,
                offered=turn.offered,
                told=turn.told,
                order_lost=turn.order_lost,
                ids=None if running is None else tuple(sorted(running.ids)),
                matched=None if running is None else running.matched,
            )
            match turn.answered.exception() or turn.answered.result():
                case BrainAnswered(error=None):
                    pass
                case BrainAnswered(error=error):
                    fail(f"the brain's turn ended in error: {error}")
                case BrainStopped():
                    annotate(stopped=True)
                case Untaken(found=found) as untaken:
                    # [LAW:nothing-unseen] what the take's last look found, and whether the turn was pasted.
                    annotate(untaken=_seen_fact(found), pasted=turn.pasted)
                    fail(f"the brain failed the turn: {untaken}")
                case failed:
                    fail(f"the brain failed the turn: {failed}")

    async def _taking(self, turn: _Turn) -> None:
        """Types `turn`, with the input held, behind nothing, once the brain's screen shows its prompt within a pause of
        `turn.take`, and waits out another for it to be taken, or to end: Untaken if either runs out, its words deleted by the next turn's look. [LAW:single-enforcer] what Claude Code runs that the model has not told, or holds in its
        queue to run, is no turn's in flight, for an ask that already failed or one nobody made: it is stopped before the
        turn is typed, so the turn is Claude Code's next and runs alone."""
        # [LAW:no-ambient-temporal-coupling] typed at once, never held behind a turn Claude Code opened itself: Claude Code
        # queues the words behind it, and runs them in it or as the turn behind it (`_took`, `_told`), so the turn's take
        # is bounded from now. Only what is no turn's, and none of Claude Code's own, is stopped.
        if not self._claude_turns.opened_itself and not self._all_told():
            await self._clear(turn)
        # Every dialog held now is nobody's, as the turn is not yet taken (`_owner`), so it is refused.
        held = self._modelled()
        for dialog in () if held is None else held.dialogs:
            self._sessions.answer(dialog.request, Deny(NOBODY))
        # [LAW:one-source-of-truth] whether a dialog is up is the brain's screen's to say, and the brain keeps no record
        # of its own: the turn is pasted once the screen shows the prompt taking keys, so a dialog does not drop it.
        # [LAW:single-enforcer] nothing typed answers a dialog, whatever the screen showed and however late Claude Code
        # reads it: a dialog drops the paste or holds it unsent, and SUBMIT resolves to the prompt's submit or to nothing.
        # [LAW:no-ambient-temporal-coupling] one take, from the first look at the screen until Claude Code says it took the
        # turn or ended it.
        sleeping = asyncio.ensure_future(self._clock.sleep(turn.take))
        began, looks, pause, emptied = self._clock.now(), 0, 0.0, 0
        # [LAW:dataflow-not-control-flow] what the last look to finish found, the take's own value: a look the take cut
        # off found nothing.
        last: Found | None = None
        try:
            # [LAW:single-enforcer] words in the input, whatever left them there (a turn not taken, a person at the pane, an
            # earlier run), are deleted before the paste, so none joins the turn. The look only reads; what is typed, the
            # input's holder types here, whole, so no key of a look the pause cut off reaches the brain after the take.
            # [LAW:no-ambient-temporal-coupling] the last look before the paste comes after every held dialog is refused:
            # a dialog Claude Code held back for the draft, drawn once it empties, is waited on as any is.
            try:
                while True:
                    looks += 1
                    looking = asyncio.ensure_future(self._look(pause))
                    try:
                        await asyncio.wait({looking, sleeping}, return_when=asyncio.FIRST_COMPLETED)
                    finally:
                        await cancel_and_wait(looking)
                    # A look that finished counts, even as the take runs out; one that could not read the screen raises.
                    found = None if looking.cancelled() else looking.result()
                    if found is not None:
                        last = _seen(found) if isinstance(found, Box) else found
                    # A take that ran out as the prompt showed types nothing: the turn would be Claude Code's with nobody waiting.
                    if sleeping.done():
                        # [LAW:no-silent-failure] what the last look found is the reason, as `typable` read it, never the screen.
                        raise TypedNothing(turn.take, last)
                    match found:
                        case Box(drafted=False):
                            break
                        case Box() as box:
                            # [LAW:nothing-unseen] on the turn's own event: how many rows of words the input held over
                            # the take's passes, which the turn would have joined. The words themselves are the screen's,
                            # which hands cannot tell the meaning of, so they go nowhere.
                            emptied += box.input
                            annotate(emptied=emptied)
                            await self._emptied(box)
                            pause = 0.0
                        case _:
                            pause = LOOK_SECONDS
            finally:
                # [LAW:nothing-unseen] how long the turn waited for the prompt, and how many looks that took, found or not:
                # a turn typed at once reads 1.
                annotate(at_prompt_after=round(self._clock.now() - began, 3), looks=looks)
            # Written whole, never cut off by the take: a write cancelled here would still reach the brain from its
            # thread, as a turn nobody waits on.
            turn.pasted = True
            await self._type(lambda typist: typist.type(turn.typed, SUBMIT))
            await asyncio.wait({turn.taken, turn.answered, sleeping}, return_when=asyncio.FIRST_COMPLETED)
            # [LAW:no-silent-failure] a pause that failed is its error, never the time running out.
            if sleeping.done():
                sleeping.result()
            if not (turn.taken.done() or turn.answered.done()):
                # The screen is read before the take is judged again: Claude Code may take the turn as it is read.
                seen = await self._looked()
                if not (turn.taken.done() or turn.answered.done()):
                    # [LAW:no-silent-failure] what a look then finds is the reason, read with the input still held.
                    raise NotTaken(turn.take, seen)
        finally:
            await cancel_and_wait(sleeping)
            # [LAW:no-silent-failure] a pause that failed, however the take ended, says so, and is not taken for the time
            # running out.
            if not sleeping.cancelled():
                sleeping.result()

    async def _emptied(self, box: Box) -> None:
        """Deletes the words of the input `box` shows, a row a pass, wherever the cursor stands: Ctrl-E and Ctrl-U empty
        the cursor's row, Ctrl-K takes the line break after it and Ctrl-H the one before, joining a neighbouring row
        into it. They are the text input's own editing keys, which stop no turn and arm no exit
        (docs/claude-code-behavior.md). Whether they emptied it is the next look's to say."""

        def empty(typist: BrainTypist) -> None:
            for key in _EMPTY_ROW * box.input:
                typist.press(key)

        # Written whole, in one call, as the paste is.
        await self._type(empty)

    async def _look(self, pause: float) -> Box | Found:
        """One look at the brain's screen, `pause` after the last: the input box its prompt shows, once two captures
        SETTLE_SECONDS apart agree on one (`typable`), the second taken only once the first shows one; or what it found
        instead. The sleeps set only how often hands looks; no outcome turns on them."""
        if pause:
            await self._clock.sleep(pause)
        if not isinstance(first := typable(await self._claude.screen()), Box):
            return first
        await self._clock.sleep(SETTLE_SECONDS)
        # [LAW:one-source-of-truth] the second capture's own reading where its prompt takes no keys: a dialog drawn since.
        if not isinstance(second := typable(await self._claude.screen()), Box):
            return second
        return first if second == first else Seen.CHANGING

    async def _looked(self) -> Found | BrainGone:
        """What a look at the brain's screen finds now, for an Untaken's reason: a screen that cannot be read says so
        there, and never stands in for the turn not taken."""
        try:
            return _seen(typable(await self._claude.screen()))
        except BrainGone as error:
            return error

    async def _clear(self, turn: _Turn | None) -> None:
        """Stops whatever Claude Code runs and empties its input, with the input held, for `turn`, and returns once the
        model holds nothing of what it stopped. Escape posts no hook for the turn it stops: the model hears it over from
        the transcript and Claude Code's status.

        [LAW:single-enforcer] "a stop has taken" is decided here, for every stop: a turn's (`_escape`) and what is left
        untold before a turn is typed (`_taking`). It raises StopUnrecorded when Claude Code still holds what it stopped
        after INTERRUPT_SECONDS, and BrainGone when the brain exits first."""
        held = self._modelled()
        # [LAW:nothing-unseen] each clear is one event: whether it was for a turn, and how long Claude Code took to stop
        # what it ran.
        with unit("brain.clear", self._record, begun(self._clock)):
            annotate(for_turn=turn is not None)
            # [LAW:no-ambient-temporal-coupling] what runs is ended in the model in the step its Escape goes: every dialog
            # it holds is refused, and each asked until a prompt starts new work, with a refusal that ends the turn whether
            # it reaches Claude Code before the Escape or after it.
            self._sessions.hear(Ending(self._session.id(), DenyAndInterrupt(STOPPED)))
            await self._type(lambda typist: typist.press("escape"))
            escaped = self._clock.now()
            if turn is not None and (turn is not self._turn or not turn.stopped):
                logger.warning(
                    f"the brain stopped what Claude Code ran that was no turn's: {None if held is None else held.turn}"
                )
            # Escape puts a prompt stopped before any reply back in the input, and with it what was typed queued behind the
            # prompt (its cancel pops the queue into the input), which the next turn typed would join; Ctrl-C clears it.
            # On an input left empty it arms Claude Code's exit instead, which a second Ctrl-C within 800ms takes, whatever
            # was typed between; so no two are pressed that close, counted from when each went and with room for Claude
            # Code to read the first late. The spacing is waited out while Claude Code acts on the Escape.
            spacing = max(self._cleared + EXIT_SECONDS - self._clock.now(), 0.0)
            await self._clock.sleep(spacing)
            annotate(spaced=round(spacing, 3))
            # Taken once Claude Code holds nothing of what it ran: every turn it ran told, and nothing of it waiting in its
            # queue. The Escape alone stops it, in up to half a second on CI (promptctl-testing-px1f.6i5).
            # [LAW:no-silent-failure] still held past INTERRUPT_SECONDS, it was not stopped, and says what the model holds.
            waiting = asyncio.ensure_future(self._told_out())
            try:
                await wait_first(self._clock, (waiting, self._exit), INTERRUPT_SECONDS)
            finally:
                await cancel_and_wait(waiting)
            unstopped: StopUnrecorded | None = None
            if waiting.cancelled():
                if self._exit.done():
                    raise BrainGone(f"{brain_ended(self._exit.result())} while hands stopped what it ran")
                unstopped = StopUnrecorded(
                    f"the brain's Claude Code did not stop what hands pressed Escape for in {INTERRUPT_SECONDS:g}s: the model holds {self._modelled()}"
                )
            else:
                waiting.result()
                # Read once any spacing has passed: where `spaced` was the longer wait, Claude Code stopped sooner than this.
                annotate(stopped_in=round(self._clock.now() - escaped, 3))
                # [LAW:single-enforcer] Claude Code holds nothing now, so a turn of `ClaudeTurns` still open is one no
                # telling will end: words the Escape put back in the input, which the Ctrl-C clears, before they ran. Each
                # ends here, in the step the model reads it so, before any turn Claude Code opens later can be among them.
                self._claude_turns.failed(
                    Unran("Claude Code was stopped before they ran, and the Ctrl-C after it clears them from its input")
                )
            # [LAW:dataflow-not-control-flow] every stop's Ctrl-C goes, whether Claude Code stopped or not.
            # [LAW:no-ambient-temporal-coupling] it goes once Claude Code has acted on the Escape, as the model reads it now,
            # with nothing waited on between, or once the stop's time has passed, too long after the ESC for any reader
            # still reading to take the two together: a Ctrl-C a busy Claude Code reads in one chunk with the ESC is
            # Alt+Ctrl-C, and neither key does anything.
            try:
                await self._type(lambda typist: typist.press("ctrl_c"))
            finally:
                # However the write ends, the key may have gone: a write cut off here still runs to its end in its
                # thread, so the next stop spaces its Ctrl-C from this one.
                self._cleared = self._clock.now()
            if unstopped is None:
                # The Escape put whatever Claude Code queued back in the input and the Ctrl-C cleared it: untaken words
                # are in neither now, so none can come late.
                self._untaken = None
            if unstopped is not None:
                raise unstopped

    async def _told_out(self) -> None:
        """Returns once Claude Code holds nothing of what it ran, as the model reads it.

        [LAW:one-source-of-truth] each read comes straight after the registry is drained, so every telling the model
        decided has reached `_told` first: a stopped turn ends with the id it was told under. The move waited on is the
        one current before the drain, so one heard during the drain or the read wakes the wait at once, and no hook's
        `_heard` waits on a clear."""
        while True:
            moved = self._moved
            await self._sessions.drained(self._session.id())
            if self._all_told():
                return
            await moved.wait()

    async def _stop(self, turn: _Turn) -> None:
        try:
            await self._escape(turn)
        except Exception as error:
            # A stop that breaks is never pressed again: its keys may have gone, and a second Ctrl-C within Claude Code's
            # exit window ends it. The turn ends with what broke it, and `_broke` says it.
            if turn.broken is None:
                turn.broken = error
            raise
        finally:
            # A broken turn ends with what broke it however its stop went, even unstopped: nothing else is left to end it.
            # What it holds the model refused as it learned the turn broke (`_broke`), so no dialog of it is left open
            # to drop the next turn's paste.
            if turn.broken is not None and not turn.answered.done():
                self._over(turn, turn.broken)

    async def _escape(self, turn: _Turn) -> None:
        # [LAW:no-ambient-temporal-coupling] Escape goes once Claude Code has taken the turn, never before: until then
        # nothing of the turn's runs for it to stop.
        await asyncio.wait({turn.taken, turn.tried}, return_when=asyncio.FIRST_COMPLETED)
        if self._turn is not turn:
            return
        if not turn.taken.done():
            logger.warning("the brain was not stopped: its turn was not taken")
            return
        # Held until the stop has taken, so nothing is typed into a Claude Code still running what was stopped.
        async with self._input:
            if self._turn is turn:
                await self._stopping(turn)

    def hear(self, observed: Observed) -> None:
        """The brain's own requests, as Kept passes them on off the wire: the tools its turn offered the model, and whether they reached hands'."""
        match observed:
            case Sent(kind=MainTurn(), body=body):
                tools = tool_names(body)
                # Of the turn in flight only when it rides the turn of Claude Code's the request is of.
                if (
                    self._turn is not None
                    and self._turn.running is not None
                    and self._turn.running is self._claude_turns.current
                ):
                    self._turn.offered = tools
                # [LAW:no-silent-failure] a brain without hands' tools answers every question about the sessions from nothing,
                # and one with them only behind ToolSearch asks the model for them before it can answer.
                if not any(name.startswith(f"mcp__{SERVER_NAME}__") for name in tools):
                    logger.error(
                        f"the brain's turn went to the model without hands' tools and with {TOOL_SEARCH}: tool search is on"
                        f" though hands' --settings turn it off ({tools})"
                        if TOOL_SEARCH in tools
                        else f"the brain's turn went to the model without hands' tools: it did not connect to hands' MCP server ({tools})"
                    )
            case _:
                pass

    async def started(self, bound: Bound) -> None:
        """Returns once the launch's own start is applied, the conversation it launched in held. Raises Unstartable,
        saying which, when the brain is adrift or its Claude Code ends first, or no start comes within `bound`, the
        launch's. [LAW:no-silent-failure] hands' own reading of the brain failing is no reason the conversation cannot come
        up, as a launch it failed would let the conversation go: it is said as the brain is waited on (`exited`), and by a
        launch that fails for its own reason."""
        # [LAW:no-ambient-temporal-coupling] the first of them ends the wait, so a start is up the moment it is applied and
        # a launch that cannot come up fails the moment hands knows it.
        await wait_first(self._clock, (self._launch_started, self._adrift, self._exit), bound.by - self._clock.now())
        # Before the start: a start applied in a conversation that could not be held is adrift all the same (`_entered`).
        if self._adrift.done():
            raise Unstartable(str(self._adrift.exception()))
        if self._launch_started.done():
            return
        unread = (
            ""
            if (failed := self._read_failure()) is None
            else f"hands' reading of the brain had failed ({type(failed).__name__}: {failed}), and "
        )
        raise _unstarted(
            self._clock,
            bound,
            self._exit,
            self._claude.err,
            f"{unread}the brain's Claude Code had posted no start of its session",
        ) from failed

    def _read_failure(self) -> BaseException | None:
        """What stopped hands reading the brain, if it has stopped: the one reading of it, for `exited` and `started`."""
        reading = self._reading
        return reading.exception() if reading.done() and not reading.cancelled() else None

    async def reported(self, bound: Bound) -> RunningOn | NoReport:
        """The plugin's report of the model and the context its session has used, once the start is applied: Claude Code
        raises its session.start only once its SessionStart hook is answered (docs/claude-code-behavior.md). Or why there is
        none hands could read within `bound`, the launch's. Raises Unstartable where the brain is adrift or its Claude
        Code ended first, as `started` does: a brain gone or answering nobody is no brain up."""
        await wait_first(self._clock, (self._reported, self._adrift, self._exit), bound.by - self._clock.now())
        if self._adrift.done():
            raise Unstartable(str(self._adrift.exception()))
        if self._reported.done():
            return self._reported.result()
        if self._exit.done():
            raise _unstarted(
                self._clock, bound, self._exit, self._claude.err, f"hands' plugin had posted no {SESSION_START}"
            )
        # [LAW:no-silent-failure] hands says the context used is not known, never a figure nobody reported.
        logger.error(
            f"the brain's Claude Code reported no model or context used by its launch's deadline: hands' plugin posted no {SESSION_START}"
        )
        return "late"

    async def exited(self) -> BrainEnding:
        """Waits for the brain to end, and returns how it did; the line that says it ended is written once, however many
        wait. Raises what stopped the model reading the brain's turns, if that came first: no turn's end would be heard;
        or that the brain is adrift (`_adrift`)."""
        await asyncio.wait(
            {asyncio.shield(self._exit), self._reading, asyncio.shield(self._adrift)},
            return_when=asyncio.FIRST_COMPLETED,
        )
        if self._adrift.done():
            self._adrift.result()
        # The exit read first: a reading's failure is fetched only to be raised, never to be dropped.
        if not self._exit.done() and (failed := self._read_failure()) is not None:
            raise failed
        return await asyncio.shield(self._exit)

    async def stop(self) -> None:
        """Ends the brain and lets go of what it held, however its end went: its own work first, while its terminal still
        takes keys, then the terminal. What stopped the model reading its turns is `exited`'s to raise, to whoever waits on
        the brain, not the stop's.

        [LAW:no-ambient-temporal-coupling] one shutdown, in a task of the brain's own: every stop awaits it, and a caller's
        cancel ends only that caller's wait, so its steps run whole, and in order, however the stop is left."""
        if self._shutdown is None:
            self._shutdown = asyncio.ensure_future(self._shut_down())
        await asyncio.shield(self._shutdown)

    async def _shut_down(self) -> None:
        """No key of the brain's own is refused for hands having ended its terminal: what runs is stopped and drained
        while the brain runs, and the terminal is ended with the input held, so work kept meanwhile is typed only once the
        exit has ended every turn (`_run_out`), and finds none to stop."""
        # [LAW:nothing-unseen] the shutdown is one event: whether it stopped a turn, and how much of the brain's own work it
        # waited on, while the brain ran and after its exit; and, failed, what failed it, for whoever no longer waits.
        with continuing(self._launched), unit("brain.shutdown", self._record, begun(self._clock)):
            # Each let go however the steps went: last held, first let go.
            async with contextlib.AsyncExitStack() as held:
                held.push_async_callback(self._taken.aclose)
                held.push_async_callback(cancel_and_wait, self._reading)
                try:
                    # [LAW:single-enforcer] the turn in flight is stopped the one way a turn is, and nothing if none is; a
                    # turn Claude Code opened itself, which no turn waits on, ends with the terminal.
                    annotate(interrupted=self.interrupt(self.answering()))
                    annotate(waited_on=await self.drained())
                finally:
                    # [LAW:no-silent-failure] the terminal is ended however the wait for its work went, a loop's end
                    # cancelling it among them: its pane would otherwise run on in a session nothing else ends.
                    async with self._input:
                        await self._claude.stop()
                        annotate(**self._claude.held)
                        await asyncio.shield(self._exit)
                annotate(waited_after_exit=await self.drained())

    async def _type(self, typing: Callable[[BrainTypist], None]) -> None:
        # [LAW:no-silent-failure] a key the terminal refuses raises Untyped, or Unconfirmed where it never answers, which no turn's end catches: `_broke` says it.
        await asyncio.to_thread(typing, self._typist)

    async def _run_out(self, up: Begun) -> BrainEnding:
        # [LAW:nothing-unseen] the brain's run, from fritter starting its Claude Code to its process's end, is one event as it ends:
        # how it ended, and the end of what its launch wrote to its stderr; or that hands stopped waiting for its end.
        with unit("brain.run", self._record, up):
            how = await asyncio.shield(self._claude.exit)
            annotate(pid=self.pid, **_ending_facts(how), **_err_facts(self._claude.err), **self._claude.held)
            if isinstance(how, Unreadable):
                # [LAW:no-silent-failure] hands' own bug: the run fails saying so, and every turn is still ended.
                fail(brain_ended(how))
            # Nothing is left to interrupt, and every dialog it held is answered all the same.
            self._sessions.hear(Ending(self._session.id(), DenyAndInterrupt(brain_ended(how))))
            # [LAW:no-silent-failure] a turn that can never end is said to have failed, not left waiting.
            gone = f"{brain_ended(how)} before it answered"
            self._claude_turns.failed(BrainGone(gone))
            if self._turn is not None:
                self._over(self._turn, BrainGone(gone))
        return how

    async def posted(self, event: str, body: bytes) -> Mapping[str, object]:
        """A hook the brain posted, to the path of its event, as it was posted, and the body its post is answered with:
        each handled as it arrives, in a handler of its own, as a working session's is (serve_hooks), so none waits
        behind another. What it does is a part of the brain's launch, where no turn it is found a part of says else."""
        with continuing(self._launched):
            try:
                return await self._posted(event, body)
            except Exception as error:
                # [LAW:single-enforcer] whatever breaks, the hook is answered, as one nobody answered: what breaks here is
                # no turn's. A dialog left unanswered is left to Claude Code's own, on a screen nobody sees.
                self._broke(None, error)
                return _unanswered(event)

    async def _posted(self, event: str, body: bytes) -> Mapping[str, object]:
        if event == SESSION_START:
            self._report(body)
            return {}
        if event == "Elicitation":
            # A dialog is kept shut, whatever it says.
            self._refused(body)
            return DECLINED
        try:
            hook = parse_own_hook(
                body,
                pid=self._pid,
                cwd=self._cwd,
                at=self._sessions.now(),
                heard=self._sessions.stamp(),
                request=RequestId(self._clock.uuid()),
            )
        except Rejected as error:
            return self._unread(event, error)
        match hook:
            case PermissionHook():
                return hook_output(await self._permit(hook))
            case Hook():
                # Answered once it is applied, whatever it says, as a working session's hook is (serve_hooks): Claude Code
                # goes on only once the model has it, so nothing it writes after is read before it.
                arrived = self._clock.now()
                try:
                    try:
                        held = await self._reader.hooked(hook)
                    finally:
                        # [LAW:no-ambient-temporal-coupling] in the step the model applied it, with nothing awaited
                        # between; and applied whatever the model did with it, since Claude Code moved all the same.
                        self._moved_by(hook)
                    await self._heard()
                except Exception as error:
                    # [LAW:no-silent-failure] a hook the model may not have heard, as one that did not parse (`_unread`):
                    # which turn a telling ends is no longer known, and is not guessed. A start opens no turn: the brain
                    # is adrift only where it did not enter the session it names.
                    why = f"the brain's {event} hook could not be heard: {error!r}"
                    self._unheard(event, why)
                    match hook.happened:
                        case Joined(membership=membership) if self._session.id() == membership.id:
                            # The brain entered the session the start names all the same (`_moved_by`).
                            logger.opt(exception=error).error(why)
                        case Joined():
                            self._adrift_by(why)
                        case _:
                            self._lost(why, error)
                    return {}
                self._ordered(hook, held, self._clock.now() - arrived)
                return {}

    def _moved_by(self, hook: Hook) -> None:
        """What a start or an end moves of the brain: the end of its session by a /clear or a /resume is the leaving, so
        every turn of Claude Code's open there fails; a start is the entering, of a session new or held before, or of the
        one held, as a compaction starts it again. Any other end is the brain's Claude Code ending, whose turns fail as
        it exits (`_run_out`)."""
        match hook.happened:
            case Ended(session=session, reason="clear" | "resume" as reason):
                self._claude_turns.failed(
                    SessionLeft(f"the brain's Claude Code ended its session {session} ({reason})")
                )
            case Joined(membership=membership, source=source):
                self._entered(membership.id, source)
            case _:
                pass

    def _entered(self, session: SessionId, source: StartSource | UnknownSource) -> None:
        """The brain's start step: Claude Code is in `session` now, and the next hands to start the brain resumes it. A
        conversation that cannot be held leaves the brain adrift: the brain is in it all the same, since Claude Code moved
        it there, but the next start would resume the one held before."""
        # [LAW:nothing-unseen] each start is one event: the session left, the one entered, and whether it was held.
        with unit("brain.session", self._record, begun(self._clock)):
            left = self._session.enter(session)
            annotate(left=left, entered=session, source=source)
            try:
                hold(self._config_dir, session)
            except OSError as error:
                why = f"the brain's conversation {session} could not be held, so the next start of hands would resume the one held before it: {error}"
                fail(why)
                self._adrift_by(why)
        if not self._launch_started.done():
            self._launch_started.set_result(None)

    def _report(self, body: bytes) -> None:
        """The plugin's report, the first kept as the start's: Claude Code raises its session.start again only within the
        process, as it respawns the plugin's worker."""
        if self._reported.done():
            return
        try:
            self._reported.set_result(parse_running_on(body))
        except Rejected as error:
            logger.error(f"the brain's report of its model and context used does not parse: {error}")
            self._reported.set_result("unparsed")

    def _adrift_by(self, why: str) -> None:
        if not self._adrift.done():
            logger.error(f"the brain is adrift: {why}")
            self._adrift.set_exception(Adrift(why))

    def _ordered(self, hook: Hook, held: StopHeld | None, took: float) -> None:
        """[LAW:no-silent-failure] whether Claude Code waited on the hook as the order of the brain's turns needs
        (`ClaudeTurns`): a prompt's and an end's answered within its declared timeout, a Stop's decided within its hold."""
        match hook.happened:
            case Stopped(prompt=prompt) if held == "let go":
                self._lost(f"the Stop of {prompt} was let go before it was decided")
            case Prompted(prompt=prompt) | Stopped(prompt=prompt) if took > TAKE_SECONDS:
                self._lost(
                    f"the {hook.name} hook of {prompt} was answered in {took:.1f}s, past the {TAKE_SECONDS:g}s hands has to answer it in"
                )
            case Ended(session=session, reason="clear" | "resume") if took > TAKE_SECONDS:
                # Claude Code may have entered the next session before the model heard this one end.
                self._lost(
                    f"the end of session {session} was answered in {took:.1f}s, past the {TAKE_SECONDS:g}s hands has to answer it in"
                )
            case _:
                pass

    def _lost(self, why: str, cause: BaseException | None = None) -> None:
        """The order of the brain's turns lost, by `cause` where hands' own work failed: every turn of Claude Code's open
        fails, and the turn in flight with them when one of them answers it. What Claude Code still runs of them is no
        turn's, cleared before the next is typed (`_taking`)."""
        logger.opt(exception=cause).error(f"the brain lost the order of its turns: {why}")
        turn = self._turn
        if turn is not None and not turn.answered.done():
            turn.order_lost = why
        # The turn in flight fails with the turn of Claude Code's it rides, as each does (`_ride`).
        self._claude_turns.lost(OrderLost(why))

    def _unread(self, event: str, error: Rejected) -> Mapping[str, object]:
        match event:
            case "PermissionRequest":
                # [LAW:nothing-unseen] one event, though hands could not read which turn's it is.
                with unit("brain.permission", self._record, begun(self._clock)):
                    fail(f"hands could not read the permission request: {error}")
                return hook_output(Deny(UNREAD))
            case "SessionStart":
                # [LAW:no-silent-failure] which conversation Claude Code is in now is no longer known, and is not guessed.
                self._unheard(event, f"the brain's {event} hook does not parse: {error}")
                self._adrift_by(
                    f"the brain's SessionStart hook does not parse, so which conversation it is in is not known: {error}"
                )
                return {}
            case _:
                # [LAW:no-silent-failure] every other hook the brain posts opens, ends or leaves a turn (BRAIN_HOOKS): one
                # the model never heard leaves which turn a telling ends unknown (`ClaudeTurns`), and it is not guessed.
                self._unheard(event, f"the brain's {event} hook does not parse: {error}")
                self._lost(f"the brain's {event} hook does not parse: {error}")
                return {}

    def _unheard(self, event: str, why: str) -> None:
        # [LAW:nothing-unseen] one event, naming the hook, though hands could not hear whose it is.
        with unit("brain.unread", self._record, begun(self._clock)):
            annotate(hook=event)
            fail(why)

    async def _permit(self, hook: PermissionHook) -> Allow | AllowWith | Approve | Deny | DenyAndInterrupt:
        """Answers a permission request: held in the model as it arrives, and put to the user while a turn of theirs is
        in flight to ask in.

        [LAW:single-enforcer] it holds the request from its hold to its hook's answer: whatever breaks from the hold on is
        settled through the model before the reply is waited on, so the wait cannot hang on hands' own failure.
        [LAW:nothing-unseen] each is one event, written once its hook's reply is known: a part of the turn it was held
        for, or of the brain's launch where no turn of the user's was in flight to ask in."""
        began = begun(self._clock)
        turn: _Turn | None = None
        raised: BaseException | None = None
        try:
            replying = self._reader.asked(hook)
        except Exception as error:
            # The model never held it, so it is answered here, beside the model: the one answer that is.
            raised = error
            self._broke(None, error)
            reply: Allow | AllowWith | Approve | Deny | DenyAndInterrupt = Deny(BROKEN)
        else:
            # [LAW:no-ambient-temporal-coupling] its hook's day runs from its hold, as Claude Code's clock on the hook runs
            # from its post, however long the read below takes.
            by = self._clock.now() + BRAIN_REPLY_BY_SECONDS
            try:
                # [LAW:no-ambient-temporal-coupling] owned by the turn the model says goes by its id once Claude Code is
                # read through now, as a turn's hook is decided (Reader.hooked): a turn dequeued under a new id asks before a
                # period would have read where it opened. A read that breaks is no turn's.
                await self._reader.read()
                turn = self._owner(hook.prompt)
                await self._decide(hook, turn, replying, by)
            except Exception as error:
                raised = error
                # A turn's ends with it, so the model refuses this dialog with the turn's ending; one no turn owns is
                # refused here. NotWaiting once it is.
                self._broke(turn, error)
                self._sessions.answer(hook.asked.request, Deny(BROKEN))
            reply = refused(await asyncio.shield(replying))
        # Timed from its hold, and a part of the turn it was held for, which is known only once Claude Code is read through.
        ended(
            "brain.permission",
            self._record,
            replace(began, span=within(self._clock, self._part_of(turn))),
            raised,
            session=hook.session,
            prompt=hook.prompt,
            tool=hook.tool,
            request=hook.asked.request,
            decision=reply,
        )
        return reply

    async def _decide(
        self, hook: PermissionHook, turn: _Turn | None, replying: "asyncio.Future[HookReply]", by: float
    ) -> None:
        """What hands decides of a held dialog, each settled through the model: put to the user in the turn it is a part
        of, or refused because nobody can be asked, its turn broke, nobody sees a dialog of questions or a plan, or nobody
        answered by `by`, the end of its hook's day on the brain's clock. A dialog the model already refused, of a turn
        hands is ending, is never put to the user."""
        request = hook.asked.request
        match hook.asked.on:
            case Permission() if turn is not None and turn.broken is not None:
                # A turn hands broke is ending, its stop under way, whether or not a prompt cleared the model's ending first.
                self._sessions.answer(request, Deny(BROKEN))
            case Permission() as permission if turn is not None and holds(self._modelled(), request):
                asked = Asked(permission, request, replying, self._sessions, hook.session)
                turn.asks(asked)
                await wait_all(self._clock, {replying}, by - self._clock.now())
                asked.settle(Deny(UNANSWERED))
            case Permission() if turn is not None:
                # Refused as it was held: its turn is ending.
                pass
            case Permission():
                self._sessions.answer(request, Deny(NOBODY))
            case _:
                # A dialog of questions or a plan is never put to the user by voice: the brain's own words ask them.
                self._sessions.answer(request, Deny(UNVOICED))

    def _part_of(self, owner: _Turn | None) -> Span:
        """The span of what a dialog the brain posted is a part of: its `owner`, the turn in flight it was posted for, or
        else the brain's launch, for one a turn before it left behind or one posted between turns."""
        return self._launched if owner is None else owner.began.span

    @contextlib.contextmanager
    def _dialog(self, event: str, prompt: str | None, owner: _Turn | None) -> Generator[None]:
        """A dialog the brain posted, as one unit of work `event`: a part of its `owner`, the turn in flight it was posted
        for, or else of the brain's launch, for one a turn before it left behind or one posted between turns."""
        with continuing(self._part_of(owner)), unit(event, self._record, begun(self._clock)):
            annotate(prompt=prompt)
            yield

    def _owner(self, prompt: str | None) -> _Turn | None:
        """The turn in flight a dialog posted for `prompt` is a part of: the turn taken, while Claude Code's turn in the
        model goes by that id."""
        turn = self._turn
        if turn is None or turn.answered.done() or not turn.taken.done() or prompt is None:
            return None
        # [LAW:single-enforcer] the model's turn, as its telling is: one a turn before it left behind is nobody's to answer.
        held = self._modelled()
        return turn if held is not None and PromptId(prompt) in ids(held.turn) else None

    def _refused(self, body: bytes) -> None:
        """An MCP server's ask for input, answered no in a turn or between turns, where it has no prompt id: one event, so
        the refusal is not only the brain's to tell, a part of the turn it was posted in or else of the brain's launch."""
        try:
            said = Payload.parse(body)
            prompt, server = said.optional_text("prompt_id"), said.optional_text("mcp_server_name")
        except Rejected as error:
            with unit("brain.elicitation", self._record, begun(self._clock)):
                fail(f"hands could not read the Elicitation hook: {error}")
            return
        with self._dialog("brain.elicitation", prompt, self._owner(prompt)):
            annotate(server=server)

    def _apply(self, event: Event) -> "asyncio.Future[None]":
        """What the brain's hooks, status and transcript say, decided now, as Sessions.apply decides it; done once it is
        applied and heard (`_heard`)."""
        return asyncio.ensure_future(self._applied(self._sessions.apply(event)))

    async def _applied(self, applying: "asyncio.Future[None]") -> None:
        await applying
        await self._heard()

    def _took(self, submitted: Submitted) -> None:
        """Where Claude Code filed the words its prompt hook took, heard in the model's order, so every telling decided
        before it is heard first, and none decided after. Words that are no turn's open one of Claude Code's own, of the
        kind they are; words filed under a turn it already had run in it or behind it.

        [LAW:single-enforcer] a turn is taken by the prompt Claude Code took that is what it typed, by the words, whatever
        turn it was filed under."""
        turn = self._turn
        kind = opener(submitted.words)
        ours = (
            turn is not None
            and turn.pasted
            and not turn.answered.done()
            and not turn.taken.done()
            and turn.typed_as(submitted.words)
        )
        # Words of a turn its asker heard was not taken, which Claude Code took late: the turn they run in is stopped
        # (`_late`), whatever it is filed under. Only words read from its input are next in it: a turn Claude Code opens
        # itself, a task's result, posts its hook as it is delivered, whatever waits in the input.
        late = not ours and self._untaken is not None and self._untaken.typed_as(submitted.words)
        if kind == OTHER:
            self._untaken = None
        if not submitted.queued:
            running = self._claude_turns.opened(submitted.prompt, TYPED if ours else kind, ours)
        elif ours:
            # Filed under a turn Claude Code still runs, or under one told already, whose Stop hooks still ran: then
            # they run as the turn behind it, which no hook opens.
            running = self._claude_turns.filed(submitted.prompt) or self._claude_turns.behind(TYPED, awaited=True)
            running.awaited = True
        elif (running := self._claude_turns.filed(submitted.prompt)) is None:
            # Words of no turn's queued behind one already told, a task's result among them: they run as the turn behind it.
            running = self._claude_turns.behind(kind, awaited=False)
        # Otherwise filed into a turn Claude Code still runs: they run in it, or behind it if its telling finds them waiting.
        if late:
            self._keep(self._late(running, submitted.prompt), None)
        if turn is not None and ours:
            turn.taken_under, turn.queued = submitted.prompt, submitted.queued
            turn.running = running
            turn.taken.set_result(None)

    def _told(self, told: Story) -> None:
        """A turn of Claude Code's the model told: the turn of `ClaudeTurns` it ends, and with it the turn in flight that
        turn answers, unless what that one typed still waits in Claude Code's queue as it is told: then it is answered by
        the turn they run as behind it. A turn stopped is over once Claude Code holds nothing of it (`_escape`)."""
        match told:
            case SessionGone():
                logger.warning(f"the brain's session {told.session} is gone, as the model reads it")
                return
            case Summarise():
                pass
        running = self._claude_turns.summarised_by(told)
        turn = self._turn
        theirs = turn is not None and running is not None and turn.running is running and not turn.answered.done()
        ours = theirs and turn is not None and any(turn.typed_as(words) for words in told.waiting)
        # [LAW:one-source-of-truth] what still waits as a turn is told runs next, as the turn behind it, whoever's it is.
        behind = (
            None
            if not told.waiting
            else self._claude_turns.behind(TYPED if ours else opener(told.waiting[0]), awaited=ours)
        )
        if running is None:
            logger.info(
                f"the brain's Claude Code ended turn {told.turn}, which it was not heard opening, or had told already"
            )
            return
        # The turn in flight ends with `running` (`_settle`), unless its words still wait: then it rides the turn behind.
        if theirs and turn is not None and behind is not None and ours:
            running.awaited = False
            turn.running = behind
        self._claude_turns.end(running, told)

    async def _heard(self) -> None:
        """What the model applied has been heard: every telling it decided has reached `_told`, and a clear waiting on
        Claude Code to hold nothing of what it stopped reads the model again (`_told_out`).

        [LAW:one-source-of-truth] the registry is read once it is drained, so the model and the summaries the brain heard
        are one clock."""
        await self._sessions.drained(self._session.id())
        moved, self._moved = self._moved, asyncio.Event()
        moved.set()

    def _modelled(self) -> Session | None:
        """The brain's session as the model holds it now, or None before its first hook."""
        return self._sessions.live_session(self._session.id())

    def _all_told(self) -> bool:
        """Whether every turn Claude Code ran in the brain is told, and nothing waits in its queue: true before any is
        heard, since nothing runs in a Claude Code nobody typed into."""
        held = self._modelled()
        return held is None or all_told(held)

    def degraded(self) -> tuple[Degradation, ...]:
        """How the brain degrades hands now, as the heartbeat says it: its login, where its turns last said it expired."""
        match self._login:
            case LoginExpired():
                return (LOGIN_EXPIRED,)
            case None:
                return ()

    def _settle(self, running: ClaudeTurn, ending: TurnEnding | None) -> None:
        """[LAW:single-enforcer] the turn in flight that rides `running` ends with it, whatever ended it: its telling, a
        clear, the order lost, the brain's exit. A turn stopped is `_stopping`'s to end. Every turn of Claude Code's ends
        here, one it opened itself included, so here is where what its end says of the login is heard."""
        was, self._login = self._login, reported(self._login, running, ending)
        # [LAW:nothing-unseen] each change of what the brain reports of its login is a line, with the turn that changed it.
        if self._login != was:
            self._record(LoginReported(tuple(sorted(running.ids)), None if self._login is None else str(self._login)))
        turn = self._turn
        if turn is None or turn.running is not running or turn.answered.done():
            return
        if (error := running.ended.exception()) is not None:
            if not turn.stopped:
                self._over(turn, error)
            return
        answered = running.ended.result()
        turn.told = None if answered.prompt is None else PromptId(answered.prompt)
        if not turn.stopped:
            self._over(turn, answered)

    def _over(self, turn: _Turn, outcome: BrainEnded | BaseException) -> None:
        if self._turn is turn:
            self._turn = None
        if turn.answered.done():
            return
        if isinstance(outcome, NotTaken):
            self._untaken = turn
        # A broken turn ends with what broke it, whatever ended it: its Stop, its stop's Escape, or the brain's exit.
        match outcome if turn.broken is None else turn.broken:
            case BrainAnswered() | BrainStopped() as ended:
                turn.answered.set_result(ended)
            case failed:
                turn.answered.set_exception(failed)
                # Said already, by the turn's own event or by `_broke`: not again by asyncio for an asker that stopped waiting.
                turn.answered.exception()


@dataclass(frozen=True)
class BrainUp:
    """A brain up, and what its start found of the model it runs on."""

    brain: Brain
    running_on: FoundOn


# What starts the brain on a launch, in the conversation it is moved through, on the clock and record of the unit that
# starts it: `start`, with the parties it reaches the world through bound by the composition root
# (hands.daemon.cli.brain_start).
type BrainStart = Callable[[Launch, BrainSession, Clock, Record], Awaitable[BrainUp]]


async def start(
    launch: Launch,
    session: BrainSession,
    clock: Clock,
    record: Record,
    *,
    children_on: ChildrenOn,
    pseudoterminals_on: PseudoterminalsOn,
    processes: Processes,
    listen: Listen,
) -> BrainUp:
    """Start the brain under fritter in its tmux session (`in_tmux`), on the login its backend was parsed with. `session`
    is moved by the brain alone, as its Claude Code moves: whatever reads it reads where the brain is.

    [LAW:one-source-of-truth] the brain's one clock and record are `clock` and `record`: every bound it keeps, a typed
    turn's take among them, passes on the one, and its events go to the other, as do those of the parties it makes on
    both. [LAW:effects-at-boundaries] it runs tmux on `children_on`'s children and the lifeline of its session on
    `pseudoterminals_on`'s pseudo-terminals, watches its pane's process through `processes`, and hears its hooks
    through `listen`."""
    children, pseudoterminals = children_on(clock, record), pseudoterminals_on(clock, record)
    station = launch.station
    # [LAW:nothing-unseen] the launch is one event, from the spawn until the brain's own start is applied, or what failed it.
    with unit("brain.launch", record, begun(clock)):
        annotate(
            session=launch.session,
            account=launch.account,
            model=station.model,
            config_dir=station.config_dir,
            cwd=station.cwd,
        )
        annotate(entrypoint=entrypoint(launch.account).get(ENTRYPOINT))
        match launch.conversation:
            case Fresh(untranscribed=untranscribed):
                annotate(conversation="fresh", untranscribed=untranscribed)
            case Resumed():
                annotate(conversation="resumed")
        # [LAW:one-source-of-truth] the fritter built with this hands, never a copy installed apart from it: what hands
        # asks of fritter and what the brain's fritter answers are one build's.
        try:
            fritter = packaged()
        except Unpackaged as error:
            raise Unstartable(str(error)) from error
        annotate(fritter=fritter)
        annotate(claude=launch.brain.claude.path, mode=launch.brain.mode)
        # [LAW:one-source-of-truth] the brain's keybindings are hands' alone, written whole at every start from SUBMIT, the
        # chord hands types: a file that bound it to anything else would leave every turn unsent, or have it say yes.
        # Whole or not at all: Claude Code reloads the file as it changes, and a half-written one binds nothing.
        replace_whole(station.config_dir / "keybindings.json", json.dumps(KEYBINDINGS, indent=2) + "\n", 0o644)
        annotate(keybindings=SUBMIT)
        try:
            # [LAW:no-silent-failure] a start that fails or is cancelled leaves nothing running: each thing it takes is let
            # go of by this one owner, last taken first, wherever the start stopped. The brain is in a session of its own,
            # which nothing but hands' own end would hang up.
            async with contextlib.AsyncExitStack() as held:
                # What the brain takes over beside its terminal once it exists, and until then the start's to let go of.
                taken = contextlib.AsyncExitStack()
                held.push_async_callback(taken.aclose)
                # [LAW:no-ambient-temporal-coupling] the listener is up before the brain is spawned, and the brain exists
                # once fritter has started its Claude Code: a hook posted between waits for the brain, behind no other
                # hook. No turn is typed in that window, so only its start, or an MCP server's Elicitation, can come.
                posting: asyncio.Future[Posting] = asyncio.get_running_loop().create_future()
                listener = await listen(posting)
                taken.push_async_callback(listener.close)
                taken.callback(posting.cancel)
                # A unix socket's path is capped near 104 bytes on macOS, so not under the brain's own directory.
                sockets = Path(tempfile.mkdtemp(prefix="hands-brain-"))
                taken.callback(shutil.rmtree, sockets)
                # [LAW:single-enforcer] every wait for the brain is bounded by `bound`, from the spawn to its own start;
                # the spawn's own tmux commands each by tmux's answer, so the launch is over by whichever ends later.
                bound = Bound(clock.now(), START_SECONDS)
                running = await in_tmux(
                    children,
                    pseudoterminals,
                    processes,
                    station,
                    launch.account,
                    [
                        str(fritter),
                        "--socket-dir",
                        str(sockets),
                        "--ended",
                        str(sockets / pane.ENDED),
                        "--",
                        *command(launch, listener.url),
                    ],
                    sockets,
                )
                held.push_async_callback(_pane_stopped, running)
                annotate(tmux_session=brain_session(station.config_dir))
                typist, wrapper = await _until(clock, running, bound, partial(_typist, running, processes, sockets))
                annotate(pid=wrapper)
                brain = Brain(
                    running,
                    wrapper,
                    session,
                    typist,
                    taken,
                    station.config_dir,
                    station.cwd,
                    record,
                    here(),
                    clock,
                    read_every(READ_SECONDS),
                )
                # The brain exists, and has taken over its pane and all else the start took: it lets go of each as it
                # stops, so no start it posts late moves what is let go of. Until it is up, a start that fails or is
                # cancelled stops it.
                held.pop_all()
                held.push_async_callback(brain.stop)
                posting.set_result(brain.posted)
                # [LAW:no-ambient-temporal-coupling] up once its input is and its own start is applied, the conversation
                # it launched in held, so the next start resumes what this one says. The brain answers every hook from
                # here, in whichever order the two come, since Claude Code may wait on its start before it turns its
                # input on.
                await _until(clock, running, bound, partial(_input_up, typist))
                await brain.started(bound)
                # Where nothing hands could read was reported, the model is only the one the brain was launched on.
                reported = await brain.reported(bound)
                running_on = reported if isinstance(reported, RunningOn) else LaunchedOn(station.model, reported)
                annotate(**_found(running_on))
                # Up: the brain is its caller's to stop.
                held.pop_all()
        except Unstartable:
            # A conversation the brain could not come up in never fails the starts after it: the next starts from scratch, and
            # Claude Code keeps its transcript (it exits "No conversation found" on one it cannot read). A start only
            # cancelled keeps it: a conversation with no transcript yet is started from scratch all the same (`conversation`).
            annotate(let_go=let_go(station.config_dir))
            raise
    return BrainUp(brain, running_on)


def parse_running_on(body: bytes) -> RunningOn:
    """[LAW:parse-dont-validate] the plugin's report as it posts it (plugin/hooks/report.js): the model as /model shows it,
    and the tokens of context the session has used, which Claude Code answers only once a reply has used some. Raises
    Rejected."""
    payload = Payload.parse(body)
    return RunningOn(payload.text("model"), payload.optional_integer("tokens"))


def read_every(seconds: float) -> Callable[[Reader], Awaitable[None]]:
    """The brain's Claude Code read as every working session's is, its status and transcript, once each `seconds`: each
    READ_SECONDS, as `start` reads it."""
    return lambda reader: reader.keep_reading(seconds)


def _found(running_on: FoundOn) -> dict[str, Fact]:
    """What the launch's event says its start found of the model the brain runs on: the model, the context used, and
    whether Claude Code reported them, or why not."""
    match running_on:
        case RunningOn(model=model, context_used=used):
            return {"running_on": model, "context_used": used, "reported": "posted"}
        case LaunchedOn(model=model, no_report=no_report):
            return {"running_on": model, "context_used": None, "reported": no_report}


async def _pane_stopped(running: InTmux) -> None:
    """Stop the brain's pane, the event it is stopped in saying how it ended."""
    await running.stop()
    annotate(**_ending_facts(running.exit.result()), **running.held)


class _NotYet(Exception):
    """What a launch still waits for, said by what it asked."""


async def _until[T](clock: Clock, running: InTmux, bound: Bound, ready: Callable[[], Awaitable[T]]) -> T:
    """What `ready` finds once the brain's launch has it, asked again until `bound` runs out or the brain ends. `ready`
    raises _NotYet, saying what it still waits for, while it has nothing: what the launch fails saying."""
    waiting = "the brain had not started"
    while clock.now() < bound.by and not running.exit.done():
        try:
            return await ready()
        except _NotYet as still:
            waiting = str(still)
        # [LAW:no-ambient-temporal-coupling] asked again in a moment, or at once once the brain has ended.
        await wait_first(clock, (running.exit,), 0.05)
    raise _unstarted(clock, bound, running.exit, running.err, waiting)


def _sockets_under(sockets: Path) -> list[Path]:
    return [path for path in sockets.rglob("*") if path.is_socket()]


async def _typist(running: InTmux, processes: Processes, sockets: Path) -> tuple[Typist, int]:
    """The brain as fritter types into it: the socket fritter opened under `sockets`, and the claude it started, as the
    process table says; and that fritter's pid."""
    found = await asyncio.to_thread(_sockets_under, sockets)
    wrapper = running.fritter
    if not found or wrapper is None:
        raise _NotYet("fritter had not started the brain and opened its socket")
    if (claude := await _brain_of(processes, wrapper)) is None:
        raise _NotYet("fritter had not started the brain")
    return Typist(found[0], claude), wrapper.pid


async def _brain_of(processes: Processes, fritter: Wrote) -> int | None:
    """The claude `fritter` started, as the process table says: None while it has started none, or once it has ended.
    Unstartable where the kernel refused to say, or where it started several (`_child_of`)."""
    match await table_of(processes):
        case TableRefused(reason=reason):
            # [LAW:no-silent-failure] a table the kernel refused is no "not yet": the start fails with it, at once.
            raise Unstartable(f"the brain fritter started could not be found: {reason}")
        case table:
            pass
    # Asked after the table is read: a fritter that still runs was the one the table's children are of.
    match seen_again(processes, fritter.pid, fritter.written_at):
        case "running":
            return _child_of(table, fritter.pid)
        case "gone" | "taken":
            return None
        case Unseen(reason=reason):
            raise Unstartable(f"whether fritter ({fritter.pid}) still runs could not be read: {reason}")


async def _input_up(typist: Typist) -> None:
    """Returns once the brain's input is up.

    [LAW:no-ambient-temporal-coupling] up is the brain's own word, the bracketed paste Claude Code turns on once it reads
    its input, not a guess at how long that takes: a turn typed into a terminal not yet raw has its Return made a newline,
    which Claude Code takes as one more line."""
    try:
        await asyncio.to_thread(typist.pasting)
    except (Untyped, Unconfirmed) as error:
        raise _NotYet(f"the brain had not turned its input on ({error})") from error


def _unstarted(
    clock: Clock, bound: Bound, exit: asyncio.Future[BrainEnding], err: str | Unread | None, waiting: str
) -> Unstartable:
    """[LAW:one-source-of-truth] A launch that did not come up, ended by the brain's end or by its `bound` running out,
    said the same way by every wait of the launch: what it waited for and for how long, how the brain ended if it had,
    and the end of what its launch wrote to its stderr. That is where a session tmux refused, a fritter that could not
    be run, or one that failed on its own, says why."""
    if exit.done():
        why = f"{brain_ended(exit.result())} while {waiting}, {clock.now() - bound.began:.1f}s into its start"
    else:
        why = f"{waiting} after {bound.seconds:g}s"
    match err:
        case Unread(reason=reason):
            return Unstartable(f"{why}; its stderr could not be read: {reason}")
        case None:
            return Unstartable(f"{why}; its pane's process had made no stderr")
        case "":
            return Unstartable(why)
        case str():
            return Unstartable(f"{why}; its stderr: {err}")


def _err_facts(err: str | Unread | None) -> dict[str, Fact]:
    """The facts the brain's run carries of what its launch wrote to its stderr: its end, None where none was made, or
    why it could not be read."""
    return {"err_unread": err.reason} if isinstance(err, Unread) else {"err": err}


def _ending_facts(how: BrainEnding) -> dict[str, Fact]:
    """[LAW:one-source-of-truth] The facts the brain's run carries of how it ended: one `ending` naming the arm, and how
    what its pane ran ended, as `child.facts` writes a child's: its Claude Code's `exit_code` or `signal`, or, where
    fritter wrote none, fritter's own, as `fritter_exit_code` or `fritter_signal`."""
    match how:
        case Exited() | Signalled():
            return facts(how)
        case FritterEnded():
            return {"ending": "fritter_ended", **_ran_facts(how)}
        case StoppedByHands(ending=ending):
            return {"ending": "stopped", **_ran_facts(ending)}
        case KilledByHands():
            return {"ending": "killed"}
        case Unkilled(reason=reason):
            return {"ending": "unkilled", "unkilled": reason}
        case HungUp(ending=ending):
            return {"ending": "hung_up", **_ran_facts(ending)}
        case NoStatus():
            return {"ending": "no_status"}
        case NeverRan():
            return {"ending": "never_ran"}
        case Unreadable(file=file, written=written):
            return {
                "ending": "unreadable",
                **({f"{file}_unread": written.reason} if isinstance(written, Unread) else {file: tail(written)}),
            }


def _ran_facts(ending: RanEnding) -> dict[str, Fact]:
    """How what the brain's pane ran ended, as facts beside the `ending` that names the arm."""
    match ending:
        case Exited() | Signalled():
            return {name: fact for name, fact in facts(ending).items() if name != "ending"}
        case FritterEnded(ending=own):
            return {f"fritter_{name}": fact for name, fact in _ran_facts(own).items()}


def brain_ended(how: BrainEnding) -> str:
    """[LAW:one-source-of-truth] How the brain ended, in the one wording every error that says it uses."""
    match how:
        case Exited() | Signalled() | FritterEnded():
            return _ran_said(how)
        case StoppedByHands(ending=ending):
            return f"the brain was stopped by hands, and {_ran_said(ending)}"
        case KilledByHands():
            return f"the brain was killed by hands, not having ended {STOP_SECONDS:.0f}s after hands ended its session"
        case Unkilled(reason=reason):
            return f"hands let go of the brain's pane, which had not ended {STOP_SECONDS:.0f}s after hands ended its session: {reason}"
        case HungUp(ending=ending):
            return f"the brain's tmux pane was closed under it, and {_ran_said(ending)}"
        case NoStatus():
            return "the brain's pane ended without a status from its process"
        case NeverRan():
            return "the brain's pane never ran"
        case Unreadable(file=file, written=Unread(reason=reason)):
            return f"the brain's {_UNREADABLE[file]} could not be read: {reason}"
        case Unreadable(file=file, written=written):
            return f"the brain's {_UNREADABLE[file]} is one hands cannot read: {tail(str(written))!r}"


# What each file that tells how the brain ended is, as its errors name it.
_UNREADABLE: Mapping[_Told, str] = {
    pane.STATUS: "pane's status",
    pane.ENDED: "fritter's record of how its Claude Code ended",
}


def _ran_said(ending: RanEnding) -> str:
    """How what the brain's pane ran ended, said as the brain's own end, or as fritter's where it wrote none."""
    match ending:
        case Exited() | Signalled():
            return f"the brain {said(ending)}"
        case FritterEnded(ending=own):
            return f"fritter {said(own)} without saying how the brain ended"


def _child_of(table: Mapping[int, Process], pid: int) -> int | None:
    """The one process `pid` started that `table` holds, as fritter starts the claude it wraps, or None while it has
    started none.

    [LAW:no-silent-failure] one that has started several cannot say which is the brain: typed into the wrong one, the
    brain's turns would go nowhere, so it is refused, naming each."""
    match children(pid, table):
        case ():
            return None
        case (only,):
            return only
        case several:
            raise Unstartable(
                f"{pid} started {len(several)} processes, {', '.join(map(str, several))}, where the brain is one"
            )
