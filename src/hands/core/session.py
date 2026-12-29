"""A session's membership and lifecycle state, and the registry that holds them."""

import re
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal, NewType, Self, get_args

from hands.core.progress import Doing, Gathering
from hands.core.status import AtPrompt, Busy, Going, Stamp
from hands.core.stopfailure import StopFailed
from hands.core.turn import AgentId, AgentTask

SessionId = NewType("SessionId", str)
RequestId = NewType("RequestId", str)
# Claude Code's prompt_id: every hook of one turn carries the id of the prompt that opened it, and so does every
# transcript record of that turn, which is how a record read from the file is matched to the turn a hook opened.
PromptId = NewType("PromptId", str)
Instant = float  # monotonic seconds

# Prompt text that holds no control characters, so typing it into a session
# cannot press a key the text does not name. Made where the model's words are parsed, which
# refuses what does not fit, and by `pasted`, which renders hands' own text to fit.
# A newline is not a control character here: bracketing carries it into the message, and it
# is the carriage return that would submit a half-written one. A tab is, because nothing
# carries a tab - it is in the Keystroke vocabulary below and is sent by name.
# It does not end with a backslash, which would make the Return that sends it a newline.
PromptText = NewType("PromptText", str)

# Every C0 and C1 control character but newline: each would press a key if it were typed.
KEYSTROKES = re.compile(r"[\x00-\x09\x0b-\x1f\x7f-\x9f]")
# Half of a character that was cut in two, as Claude Code cuts a string mid-emoji: it is no character, and cannot be
# written as bytes for a terminal or a command line.
HALVES = re.compile(r"[\ud800-\udfff]")
# What a terminal is told rather than shown: colour, cursor moves, and the titles and modes set around them.
ESCAPES = re.compile(r"\x1b(\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(\x07|\x1b\\)|[()*+].|[@-Z\\-_0-9=>])")


def pasted(text: str) -> PromptText:
    """Text hands wrote or read, rendered to be typed as the characters it shows: what a terminal is told dropped, line
    ends as newlines, tabs as the spaces they stand for, any other control character and any half of a character
    spelled out, and a closing backslash kept from the Return behind it."""
    # [LAW:parse-dont-validate] the words the model chose are refused when they do not fit, so it can choose again; text
    # that is only being passed on - a turn to summarise, a note - is made to fit, since there is no one to ask.
    shown = ESCAPES.sub("", text).replace("\r\n", "\n").replace("\r", "\n").expandtabs(4)
    keyless = KEYSTROKES.sub(lambda control: f"\\x{ord(control.group()):02x}", shown)
    spelled = HALVES.sub(lambda half: f"\\u{ord(half.group()):04x}", keyless)
    return PromptText(f"{spelled} " if spelled.endswith("\\") else spelled)


# The named chords a session can be sent, as distinct from text. Which bytes each one is
# belongs to whatever does the typing, not here; this is the vocabulary hands speaks.
Keystroke = Literal[
    "escape", "enter", "ctrl_c", "ctrl_e", "ctrl_h", "ctrl_k", "ctrl_u", "ctrl_q", "up", "down", "tab", "shift_tab"
]
# The chords that send a typed prompt, the only ones fritter takes as a text request's `submit`.
Submit = Literal["enter", "ctrl_q"]

# A slash command's name without its slash, such as `compact` or a plugin's `memento:ceiling`: word characters, colons,
# and hyphens, so typing it after a slash cannot type anything but the command. Made only where the model's words are parsed.
CommandName = NewType("CommandName", str)


def identifier(cwd: Path, name: str | None) -> str:
    """A session as it is spoken and addressed: its project, then its name, as one identifier; its project alone before it has a name."""
    return cwd.name if name is None else f"{cwd.name}, {name}"


@dataclass(frozen=True)
class Ordinary:
    """Read-only sources for a session discovered independently of this installation's hooks."""

    status: Path
    events: Path


@dataclass(frozen=True)
class Membership:
    """Which process a session is, and where it works, as its hooks named it at SessionStart or at the first hook of a session that fired none."""

    id: SessionId
    pid: int
    cwd: Path
    transcript: Path
    # Where hands can type into this session: the control socket of the fritter that
    # wrapped it, which published the address to the process in FRITTER_SOCKET.
    #
    # [LAW:types-are-the-program] Absent, and absent in the type, for a session started
    # outside fritter. Such a session can be listed, read and spoken about like any
    # other; it is typed into only through the tmux pane it runs in (`core.reach.writer`),
    # and the type says so rather than leaving a caller to find out by writing to a path
    # that is not there.
    fritter: Path | None = None
    # [LAW:types-are-the-program] Only an ordinary session needs its own sources. The plugin log may start later.
    ordinary: Ordinary | None = None


@dataclass(frozen=True)
class Permission:
    tool: str
    input: Mapping[str, object]


@dataclass(frozen=True)
class Option:
    label: str
    description: str | None


@dataclass(frozen=True)
class AskedQuestion:
    question: str
    # Empty for a question that takes the user's own words rather than a choice.
    options: tuple[Option, ...]
    several: bool  # more than one option may be chosen


@dataclass(frozen=True)
class Question:
    """AskUserQuestion, waiting on the user's answers."""

    asked: tuple[AskedQuestion, ...]
    # The tool input as it was asked, which the answers are written back into.
    input: Mapping[str, object]


@dataclass(frozen=True)
class Plan:
    """ExitPlanMode, waiting on the user to approve the plan or send it back to be planned again."""

    text: str


# The permission modes Claude Code has, named as every hook's permission_mode names them. Shift-tab cycles
# them at the keyboard, and no hook fires when it does: a change is heard at the session's next hook.
PermissionMode = Literal["default", "acceptEdits", "plan", "auto", "dontAsk", "bypassPermissions"]
# [LAW:one-source-of-truth] each mode by the name a hook spells it, read off the type; a settings.json defaultMode
# spells each the same, and takes one more name besides (hands.brain.configdir.SETTINGS_MODES).
PERMISSION_MODES: Mapping[str, PermissionMode] = {mode: mode for mode in sorted(get_args(PermissionMode))}


@dataclass(frozen=True)
class PinnedClaude:
    """A claude whose bytes were verified to be a pinned Claude Code release (hands.brain.pinned.Pin.verified): where it
    is, and the version of that release."""

    path: Path
    version: str


@dataclass(frozen=True)
class Runnable:
    """What a Claude Code of hands' own is run with on a config directory it may run on: its pinned claude, and the
    permission mode its settings name, None where they name none (hands.brain.configdir.runnable parses it)."""

    claude: PinnedClaude
    mode: PermissionMode | None


@dataclass(frozen=True)
class UnknownMode:
    """A permission_mode this version of hands does not know, kept by its name so it is said rather than guessed at."""

    name: str


Mode = PermissionMode | UnknownMode


# Everything a session stops for arrives through the same PermissionRequest hook.
Blocker = Permission | Question | Plan


@dataclass(frozen=True)
class PlanApproved:
    """ExitPlanMode ran, or failed as it ran: either way its plan was approved, at its dialog or by voice, and the dialog
    is gone. What ran no longer carries the plan."""


# A tool call that ran, named as the request to run it was so the two can be matched.
FinishedCall = Permission | Question | PlanApproved


# [LAW:one-way-deps] a hook reply (hands.core.effects), defined here because a session holds it while hands ends its turn.
@dataclass(frozen=True)
class DenyAndInterrupt:
    """The tool does not run, the agent reads the message, and the turn it is in ends: the deny with `interrupt` set.
    Only hands decides it, for a turn it is ending; no person's answer is one."""

    message: str


@dataclass(frozen=True)
class Held:
    """At a dialog whose PermissionRequest hook hands holds open, waiting on a reply by voice for as long as Claude Code
    holds the hook: hands puts no clock of its own on it (hands.sessions.hookconfig)."""

    on: Blocker
    request: RequestId
    # When its hook reached hands: a prompt that reached hands before it says nothing of it, however late that prompt's
    # hook is applied.
    asked: Instant


# [LAW:one-source-of-truth] whether a session runs, waits at a dialog, or sits at its prompt is Claude Code's status, and
# only a status read moves a session between these. Hooks and records say which turn it is and what it did (see Turn),
# never whether it runs; only where Claude Code's busy covers a subagent in the background too do they say which of the
# two it is (`delegating`). hands reads the status after the hooks that followed it, so what a session is said to be
# doing is `hands.core.standing`'s, which lets a dialog hands holds and a turn a prompt opened decide ahead of the status.
# [LAW:types-are-the-program] each variant carries only what is true under it.
@dataclass(frozen=True)
class Unreported:
    """Heard of, with no status read for it yet."""

    # When hands heard the first prompt of its process, from which a status is owed: Claude Code sets one within a moment
    # of a prompt's hook, and none before the session is up, however long that takes (docs/claude-code-behavior.md). None
    # until a prompt is heard; a new process starts with none.
    prompted: Instant | None = None


@dataclass(frozen=True)
class Idle:
    """Claude Code says the session is at its prompt."""

    status: AtPrompt
    stamp: Stamp
    # The turn last heard when the period began. An idle read with another turn heard since begins a new period, though
    # no busy was read between, as for a turn that ran between two reads.
    after: PromptId | None


@dataclass(frozen=True)
class Running:
    """Claude Code says a turn, a `!` command or a background subagent runs, or it waits at a dialog, or it said a status
    hands does not know."""

    status: Going
    stamp: Stamp
    # When Claude Code last set it idle before this run: a record written before then is of a turn over by then. None
    # when it was first read running, as when hands follows it mid-turn: no idle of it was read, and the tail hands on
    # no record from before the turn it is in.
    idled: Stamp | None


SessionState = Unreported | Idle | Running


def status_stamp(state: SessionState) -> Stamp | None:
    """When Claude Code set the status the session is held in; None when no status has been read for it."""
    match state:
        case Idle(stamp=stamp) | Running(stamp=stamp):
            return stamp
        case Unreported():
            return None


def status_owed(state: SessionState, missed: Instant) -> Instant | None:
    """[LAW:one-source-of-truth] since when the session's process owes hands its status, as of a read at `missed` that
    went without it: from its first prompt while none has been read, and not before it; from that read once one has been.
    """
    match state:
        case Unreported(prompted=prompted):
            return prompted
        case Idle() | Running():
            return missed


# [LAW:types-are-the-program] the turn as hooks and records tell it, one phase at a time, each carrying the ids the turn
# goes by: its prompt's, or the one Claude went on answering under, and every other id it was read going on under (a
# flush's is taken seconds before Claude answers under it and the turn is moved to it, and a message queued in between
# carries it. A Stop ends only a turn it names, so one applied late never ends the turn after it.
@dataclass(frozen=True)
class Opened:
    """A turn a prompt or its record opened, and no end of it heard."""

    turn: PromptId
    others: frozenset[PromptId] = frozenset()
    # The words of each prompt filed under the turn by its hook that no queue record has taken out of Claude Code's
    # queue yet, oldest first: the user's, delivered into the turn or run after it, or a notification's, filed as it is
    # delivered. [LAW:one-source-of-truth] by their text, which the hook and the queue records both carry.
    waiting: tuple[str, ...] = ()
    # Whether Claude Code set the session idle after the turn opened and going again with no end of it heard, as send now
    # does for a few ms: whether this turn goes on or one after it runs, only what ends it says, so a record under another
    # id joins it as no flush (see _turned's Taken).
    resumed: bool = False
    # [LAW:types-are-the-program] progress lives only on a turn that runs: whatever a turn gathered and did not tell
    # is let go of with it as it ends, since its result is told instead.
    gathering: Gathering | None = None
    # The call the turn made last, for anyone asking what the session is doing; None before it has made one.
    latest: Doing | None = None
    # The process that opened it. An idle turn waiting for Stop can outlive that process.
    generation: int = 0


@dataclass(frozen=True)
class Untold:
    """A turn Claude Code said is over and hands has not told yet. Claude Code sets idle before the transcript says how
    the turn ended (an interrupt's record is written 37 ms after), so the turn is told once that record or its
    Stop is read, or a turn after it opens, or with what was read once the transcript has been read through `by`."""

    turn: PromptId
    others: frozenset[PromptId]
    # On Claude Code's clock, from the idle it set: [LAW:no-ambient-temporal-coupling] how late hands reads the transcript
    # moves when the telling goes out, never what it holds.
    by: Stamp
    # As on Opened.
    waiting: tuple[str, ...] = ()
    generation: int = 0


@dataclass(frozen=True)
class Told:
    """The last turn is told: None until one is. At the prompt, a Stop of this turn ends it again only when the turn went
    on after another Stop hook blocked its Stop (see _turned)."""

    turn: PromptId | None = None
    others: frozenset[PromptId] = frozenset()
    # As on Opened, past the turn's end: what Claude Code runs after it, each as a turn no hook opens, oldest first.
    waiting: tuple[str, ...] = ()
    generation: int = 0


Turn = Opened | Untold | Told


def ids(turn: Turn) -> frozenset[PromptId]:
    """Every id the turn goes by: none for the Told a session starts in, before any turn is."""
    return turn.others if turn.turn is None else turn.others | {turn.turn}


@dataclass(frozen=True)
class Unnamed:
    """A Stop under an id no record hands has read names yet. Claude Code writes a turn's records before it fires the
    turn's Stop, and they reach the transcript within ~40 ms of it, so the transcript says whose it
    is: the turn a record carried onto its id, or opened under it. Held until one is read, or until the transcript is
    read through a while past `fired` without one (see UNTOLD)."""

    prompt: PromptId
    closing: str | None
    again: bool
    # What failed the turn, for the StopFailure Claude Code fires in place of a Stop when the API failed it.
    failure: StopFailed | None
    # When its hook was heard, on Claude Code's clock.
    fired: Stamp
    # The hook Claude Code waits on meanwhile, let go once the Stop is decided; None once it stopped waiting.
    hook: RequestId | None


@dataclass(frozen=True)
class Behind:
    """A Stop whose turn is told, with words waiting behind that turn, which Claude Code runs as a turn of their own once
    the Stop's hook returns: held until the transcript is read through `fired`, so whether they still wait is read with
    the queue records Claude Code wrote before the Stop."""

    prompt: PromptId
    fired: Stamp
    hook: RequestId | None


HeldStop = Unnamed | Behind


@dataclass(frozen=True)
class Session:
    membership: Membership
    state: SessionState
    # [LAW:one-source-of-truth] the permission_mode of the last hook that carried one. None until one does:
    # SessionStart, idle_prompt, and SessionEnd carry none.
    mode: Mode | None
    turn: Turn = Told()
    # Every dialog Claude Code has stacked, in the order it asked: the first is the one on its screen. Concurrency-safe
    # tool calls ask at once, each with a PermissionRequest of its own, and each dialog drawn while one is up is queued
    # beneath it, so a session can hold several.
    dialogs: tuple[Held, ...] = ()
    # [LAW:single-enforcer] hands is ending what the session runs, until a prompt starts new work: every dialog asked
    # meanwhile is refused this as it arrives, and none is held.
    ending: DenyAndInterrupt | None = None
    # Every id the turns before this one went by, each told as the turn after it replaced it: a late Stop naming one ends
    # nothing, in whatever phase the turn now is. [LAW:types-are-the-program] kept here, and not on the turn, so every
    # phase answers "was this turn told" the same way, across a restart too.
    earlier: frozenset[PromptId] = frozenset()
    # [LAW:no-ambient-temporal-coupling] Stops heard before the records that say what they decide, in the order heard.
    stops: tuple[HeldStop, ...] = ()
    # What each subagent did that nobody has been told of yet. Kept here, and not on the turn: a subagent run in the
    # background works on after the turn that started it ends, and its progress is news whatever phase its parent is in.
    subagents: Mapping[AgentTask, Gathering] = field(default_factory=dict[AgentTask, Gathering])
    # Every subagent it started in the background that has not reported back: from the result of the call that launched
    # it until the notification of its end, completed or stopped.
    background: frozenset[AgentId] = frozenset()
    # Scoped to this registry and session id. A resumed process is a new target for authorized keyboard operations.
    generation: int = 0


def delegating(session: Session) -> bool:
    """Whether the session is at its prompt, where a typed prompt runs at once, with only subagents it started in the
    background working.

    Claude Code says busy from a background subagent's launch until the turn reporting it back ends, so it is the turn
    that says none runs: none is open. [LAW:one-source-of-truth] read off the status, the turn and the subagents out,
    never held beside them. Busy with no turn open and no subagent out is a turn whose Stop fired before Claude Code wrote
    its idle, which is still running."""
    match session:
        case Session(state=Running(status=Busy()), turn=Untold() | Told(), background=background):
            return bool(background)
        case _:
            return False


def followed(session: Session, prompt: PromptId) -> bool:
    """Whether hands followed the turn the id names: the session's turn, or a turn before it, went by it."""
    return prompt in ids(session.turn) or prompt in session.earlier


def holds(session: Session | None, request: RequestId) -> bool:
    """Whether one of the session's dialogs still waits on an answer to `request`: none does of a session not heard."""
    return session is not None and any(held.request == request for held in session.dialogs)


def all_told(session: Session) -> bool:
    """Whether every turn Claude Code ran is told and nothing waits in its queue to run after them: a prompt typed now
    is a turn of its own, behind nothing. [LAW:one-source-of-truth] read off the turn, never held beside it."""
    match session.turn:
        case Told(waiting=()):
            return True
        case Opened() | Untold() | Told():
            return False


@dataclass(frozen=True)
class Gone:
    """A session that ended. [LAW:types-are-the-program] it has no status, turn, or dialog: its last turn was told and its
    held hook let go as it ended, and it starts again as a new Session."""

    membership: Membership
    generation: int = 0


# Every session the registry has heard of, live or ended.
Known = Session | Gone


@dataclass(frozen=True)
class Resolution:
    """A spoken phrase the model turned into something exact, such as a file name."""

    heard: str
    meant: str


@dataclass(frozen=True)
class Staged:
    """A draft waiting for the user's word: the text to send and how it was resolved."""

    text: PromptText
    resolutions: tuple[Resolution, ...]


@dataclass(frozen=True, eq=False)
class DraftName:
    """The destination as named at dictation. Edits retain it, a fresh dictation gets its own even for the same project."""

    label: str
    aliases: frozenset[str]


@dataclass(frozen=True)
class PendingDraft:
    """One reviewable version, addressed to the run and name the listener heard."""

    words: Staged
    generation: int
    name: DraftName

    def belongs_to(self, session: Known | None) -> bool:
        return isinstance(session, Session) and session.generation == self.generation


@dataclass(frozen=True)
class Registry:
    sessions: Mapping[SessionId, Known]
    # [LAW:types-are-the-program] a session with no entry has nothing staged; there is no empty draft.
    drafts: Mapping[SessionId, PendingDraft]

    def put(self, session: Known) -> Self:
        return replace(self, sessions={**self.sessions, session.membership.id: session})

    def stage(self, session: SessionId, draft: PendingDraft) -> Self:
        return replace(self, drafts={**self.drafts, session: draft})

    def unstage(self, session: SessionId) -> Self:
        return replace(self, drafts={id: draft for id, draft in self.drafts.items() if id != session})

    def live(self) -> list[Session]:
        return [session for session in self.sessions.values() if isinstance(session, Session)]
