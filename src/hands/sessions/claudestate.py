"""What Claude Code's own state records of the first screens it holds a session at, as its .claude.json keeps it, read
from that file alone and never from a screen (docs/claude-code-screen.md, "Workspace trust"). The brain's start reads
it of the brain's config directory (hands.brain.configdir); a start of a working session, or of the smoke test's, reads
it of the state that session runs on.

[LAW:parse-dont-validate] the file is parsed once into a State whose unreadable fields are variants of it, so no field
hides another.
"""

import enum
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from hands.sessions.files import Unread
from hands.sessions.payload import Payload, Rejected

STATE = ".claude.json"


@dataclass(frozen=True)
class Absent:
    """A state file that is not there."""


@dataclass(frozen=True)
class State:
    """What a .claude.json records of Claude Code's first screens: its onboarding finished, the folder a session runs in,
    or one above it, trusted, and the API keys it was asked about, by their last 20 characters."""

    onboarded: bool | Unread
    trusted: bool | Unread
    answered: frozenset[str] | Unread


def state_file(environment: Mapping[str, str], cwd: Path) -> Path | Unread:
    """The .claude.json a Claude Code run with `environment` in `cwd` keeps its state in, as Claude Code finds it
    (`join(CLAUDE_CONFIG_DIR || homedir(), ".claude.json")`): under CLAUDE_CONFIG_DIR, a relative one from `cwd`, else in
    HOME. It is not in the config directory, which without CLAUDE_CONFIG_DIR is HOME's .claude (hands.daemon.readiness).
    An environment that names neither leaves Claude Code to its account's home, which is not hands' to guess: Unread."""
    if not (place := environment.get("CLAUDE_CONFIG_DIR") or environment.get("HOME")):
        return Unread("its environment names neither CLAUDE_CONFIG_DIR nor HOME")
    return cwd / place / STATE


def read(path: Path, folder: Path) -> State | Absent | Unread:
    """The state at `path`, with its trust of `folder`, resolved, as Claude Code records the folders it trusts; never
    raises on what the file holds."""
    try:
        said = Payload.parse(path.read_bytes())
    except FileNotFoundError:
        return Absent()
    except (OSError, Rejected) as error:
        return Unread(str(error))
    return State(_flag(said, "hasCompletedOnboarding"), _trusted(said, folder), _answered(said))


def _flag(said: Payload, key: str) -> bool | Unread:
    try:
        return said.optional_flag(key)
    except Rejected as error:
        return Unread(str(error))


def _trusted(said: Payload, folder: Path) -> bool | Unread:
    """Whether `said` records `folder`, or a folder above it, as trusted, as Claude Code reads it."""
    try:
        projects = Payload.of(said.fields.get("projects", {}), "its projects").fields
        return any(
            Payload.of(projects[place], place).optional_flag("hasTrustDialogAccepted")
            for place in map(str, (folder, *folder.parents))
            if place in projects
        )
    except Rejected as error:
        return Unread(str(error))


def _answered(said: Payload) -> frozenset[str] | Unread:
    try:
        responses = Payload.of(said.fields.get("customApiKeyResponses", {}), "its API key answers")
        return frozenset(
            key
            for key in (*responses.optional_items("approved"), *responses.optional_items("rejected"))
            if isinstance(key, str)
        )
    except Rejected as error:
        return Unread(str(error))


class FirstScreen(enum.Enum):
    """[LAW:types-are-the-program] A first screen of Claude Code's that a state alone says a session has yet to be
    through, in the order Claude Code shows them. The API key question that may come after is told by the key a session
    runs with, which no state holds."""

    ONBOARDING = enum.auto()
    TRUST = enum.auto()


def first_screen(state: State | Absent | Unread) -> FirstScreen | Unread | None:
    """The first of Claude Code's first screens `state` says a Claude Code on it shows before it runs a session: its
    onboarding, where the state records none finished or is not there, then the folder's trust question; None where it
    records both through; Unread where the first that would tell cannot be read."""
    match state:
        case Absent():
            return FirstScreen.ONBOARDING
        case Unread() as unread:
            return unread
        case State(onboarded=onboarded, trusted=trusted):
            pass
    # [LAW:dataflow-not-control-flow] each screen in Claude Code's order, the first not through the one it shows.
    for through, screen in ((onboarded, FirstScreen.ONBOARDING), (trusted, FirstScreen.TRUST)):
        match through:
            case Unread():
                return through
            case False:
                return screen
            case True:
                pass
    return None


def held_at(screen: FirstScreen, folder: Path, state: Path) -> str:
    """[LAW:one-source-of-truth] The first screen a session started in `folder` is held at, as each start that names the
    cause says it, with the `state` that says so."""
    match screen:
        case FirstScreen.ONBOARDING:
            return f"Claude Code is at its onboarding, which {state} does not record as finished"
        case FirstScreen.TRUST:
            return f"Claude Code is asking whether to trust {folder}, which {state} records no trust of, nor of a folder above it"


def unreadable(state: Path, unread: Unread) -> str:
    """[LAW:one-source-of-truth] A state, or a field of it, that could not be read, as everything that reads it says so."""
    return f"{state} unreadable: {unread.reason}"


def untold(reason: str) -> str:
    """[LAW:one-source-of-truth] Why no first screen could be told of a session that has not joined, as each start says it."""
    return f"whether Claude Code is at one of its first screens could not be told: {reason}"
