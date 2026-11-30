"""A hook's POST body, parsed once into a core event, and the reply a blocking hook prints."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import get_args, overload

from loguru import logger

from hands.core.effects import Allow, AllowWith, Approve, Deny, DenyAndInterrupt, HookReply, ModeAfterPlan, Withdraw
from hands.core.events import (
    Displayed,
    Ended,
    EndReason,
    Hooked,
    Joined,
    Located,
    Occurred,
    PermissionRequested,
    Prompted,
    StartSource,
    Stopped,
    ToolFinished,
    UnknownSource,
)
from hands.core.occurrences import (
    AutoDenied,
    Compacting,
    CompactTrigger,
    ConfigChanged,
    ConfigSource,
    SubagentStarted,
    SubagentStopped,
    TaskCompleted,
    Unrecognised,
)
from hands.core.session import (
    PERMISSION_MODES,
    AskedQuestion,
    Blocker,
    FinishedCall,
    Instant,
    Membership,
    Mode,
    Option,
    Permission,
    Plan,
    PlanApproved,
    PromptId,
    Question,
    RequestId,
    SessionId,
    UnknownMode,
)
from hands.core.status import Stamp
from hands.core.stopfailure import StopFailed
from hands.sessions.home import Home
from hands.sessions.membership import read_membership, recorded_membership
from hands.sessions.payload import Payload, Rejected


@dataclass(frozen=True)
class Hook:
    """What one hook says, applied in this order, and which hook said it: its name as Claude Code gives it, and its session."""

    name: str
    session: SessionId
    # The session as its file names it, written by this hook's shim just before it posted: a session running since
    # before the plugin never fired its start hook, and joins on whatever hook it fires first, and one the registry
    # holds takes the transcript Claude Code moved. None for a start, which joins by itself; for an end, whose file the
    # shim has removed; and for a hook whose session has no file, which ended or whose process has moved on to another
    # session.
    joining: Located | None
    happened: Joined | Ended | Hooked


@dataclass(frozen=True)
class PermissionHook:
    """A PermissionRequest hook: a dialog Claude Code put up, which its hook holds open until it is answered. A type of its
    own, so it reaches the model only as it is held (Reader.asked), never as an event applied (Reader.hooked)."""

    name: str
    session: SessionId
    joining: Located | None
    # The prompt id the hook carried: which turn the dialog is a part of. None only when it carried none.
    prompt: str | None
    tool: str
    asked: PermissionRequested


def parse_hook(raw: bytes, *, home: Home, at: Instant, heard: Stamp, request: RequestId) -> Hook | PermissionHook:
    """Raises Rejected, naming the problem, for anything that is not a hook hands handles."""
    # [LAW:parse-dont-validate] past this function nothing looks at hook JSON again.
    payload = Payload.parse(raw)
    session = payload.session_id()
    # The shim writes the membership file before it posts, so a start reads it.
    return _parsed(
        payload,
        session,
        lambda: read_membership(home, session),
        lambda: _located(recorded_membership(home, session)),
        at,
        heard,
        request,
    )


def parse_own_hook(
    raw: bytes, *, pid: int, cwd: Path, at: Instant, heard: Stamp, request: RequestId
) -> Hook | PermissionHook:
    """A hook of a Claude Code hands started itself, the brain, whose process and directory hands knows: no shim wrote a
    file for it, so it joins, and is found where it works now, by the transcript the hook names. Raises Rejected as
    parse_hook does."""
    payload = Payload.parse(raw)
    session = payload.session_id()

    def membership() -> Membership:
        return Membership(session, pid, cwd, Path(payload.text("transcript_path")))

    return _parsed(payload, session, membership, lambda: Located(membership()), at, heard, request)


def _parsed(
    payload: Payload,
    session: SessionId,
    membership: Callable[[], Membership],
    joining: Callable[[], Located | None],
    at: Instant,
    heard: Stamp,
    request: RequestId,
) -> Hook | PermissionHook:
    """[LAW:parse-dont-validate] the one parser of a hook's JSON, whoever posted it: `membership` is the session a start
    joins as, and `joining` where any other hook finds it, as its poster knows them."""
    name = payload.text("hook_event_name")
    match name:
        case "SessionStart":
            return Hook(name, session, None, Joined(membership(), _start_source(payload.text("source"))))
        case "SessionEnd":
            return Hook(name, session, None, Ended(session, _end_reason(payload.text("reason"))))
        case _:
            return _hook(payload, name, session, joining(), _happened(payload, session, at, heard, request))


def _located(recorded: Membership | None) -> Located | None:
    return None if recorded is None else Located(recorded)


def _hook(
    payload: Payload, name: str, session: SessionId, joining: Located | None, happened: Hooked | PermissionRequested
) -> Hook | PermissionHook:
    match happened:
        case PermissionRequested() as asked:
            return PermissionHook(
                name, session, joining, payload.optional_text("prompt_id"), payload.text("tool_name"), asked
            )
        case _:
            return Hook(name, session, joining, happened)


def parse_display(raw: bytes, *, at: Instant) -> Displayed:
    """A MessageDisplay hook's POST body: the lines of Claude's text it displayed, in the turn its prompt_id names.

    Raises Rejected for anything else, so the one route that takes this hook takes nothing more. It joins no session:
    a session hands has not heard of is joined by its next shim hook, and text it displayed before then is behind.
    """
    # [LAW:parse-dont-validate] past this function nothing looks at hook JSON again.
    payload = Payload.parse(raw)
    match payload.text("hook_event_name"):
        case "MessageDisplay":
            return Displayed(payload.session_id(), (_prompt(payload),), payload.text("delta"), at)
        case other:
            raise Rejected(f"hook event {other!r} is not taken here: only MessageDisplay is posted to this route")


def _happened(
    payload: Payload, session: SessionId, at: Instant, heard: Stamp, request: RequestId
) -> Hooked | PermissionRequested:
    """What a hook of a running session says happened in it."""
    match payload.text("hook_event_name"):
        case "UserPromptSubmit":
            return Prompted(session, at, _mode(payload), _prompt(payload), payload.text("prompt"))
        case "Stop":
            return Stopped(
                session,
                narration(payload, "last_assistant_message"),
                _mode(payload),
                _prompt(payload),
                payload.flag("stop_hook_active"),
                heard,
                request,
            )
        case "StopFailure":
            # Fired in place of Stop when the API failed the turn: the turn its prompt_id names is over as at a Stop, never
            # one another Stop hook blocked, and what failed it stands in for a closing reply.
            failure = StopFailed(
                narration(payload, "error") or None, narration(payload, "last_assistant_message") or None
            )
            return Stopped(session, None, _mode(payload), _prompt(payload), False, heard, request, failure)
        case "PermissionRequest":
            return PermissionRequested(session, at, request, called(payload), _mode(payload))
        case "PostToolUse" | "PostToolUseFailure":
            return ToolFinished(session, at, _ran(payload), _mode(payload))
        # What a hook hands only passes on says happened, in the fields its reference names (code.claude.com/docs/en/hooks).
        case "PermissionDenied":
            return Occurred(
                session, AutoDenied(payload.text("tool_name"), payload.text("reason"), payload.mapping("tool_input"))
            )
        case "SubagentStart":
            return Occurred(session, SubagentStarted(payload.text("agent_type")))
        case "SubagentStop":
            return Occurred(
                session,
                SubagentStopped(payload.text("agent_type"), payload.optional_text("last_assistant_message") or None),
            )
        case "TaskCompleted":
            completed = TaskCompleted(
                payload.text("task_subject"),
                payload.optional_text("task_description") or None,
                payload.optional_text("teammate_name") or None,
            )
            return Occurred(session, completed)
        case "ConfigChange":
            return Occurred(
                session,
                ConfigChanged(
                    _config_source(payload.text("source")), _path(payload.optional_text("file_path") or None)
                ),
            )
        case "PreCompact":
            return Occurred(
                session,
                Compacting(_trigger(payload.text("trigger")), payload.optional_text("custom_instructions") or None),
            )
        case other:
            raise Rejected(
                f"hook event {other!r} is not one hands handles; a session that loaded hands' hooks before hands stopped hooking it takes the current ones with /reload-plugins"
            )


# A value hands does not know is kept and said, as an unknown permission mode is: a hook hands only passes on is never
# refused in the session for what a newer Claude Code added.
def _config_source(source: str) -> ConfigSource | Unrecognised:
    match source:
        case "user_settings" | "project_settings" | "local_settings" | "policy_settings" | "skills":
            return source
        case other:
            return Unrecognised(other)


def _path(path: str | None) -> Path | None:
    return None if path is None else Path(path)


def _trigger(trigger: str) -> CompactTrigger | Unrecognised:
    match trigger:
        case "manual" | "auto":
            return trigger
        case other:
            return Unrecognised(other)


def called(payload: Payload) -> Blocker:
    """A tool call as its hooks name it: AskUserQuestion is a question put to the user, ExitPlanMode a plan put up for
    approval, every other tool a permission to run it."""
    match payload.text("tool_name"):
        case "ExitPlanMode":
            # Claude Code reads the plan file into the input before any hook sees it.
            return Plan(Payload(payload.mapping("tool_input")).text("plan"))
        case _:
            return _tool_call(payload)


def _ran(payload: Payload) -> FinishedCall:
    """A call that ran, named as its request was, so the two can be matched."""
    match payload.text("tool_name"):
        case "ExitPlanMode":
            # Its input is what the approval sent, which is empty unless the plan was edited at the dialog.
            return PlanApproved()
        case _:
            return _tool_call(payload)


def _tool_call(payload: Payload) -> Permission | Question:
    """Named the same asked and ran: AskUserQuestion is a question put to the user, every other tool a permission to run it."""
    tool, input = payload.text("tool_name"), payload.mapping("tool_input")
    match tool:
        case "AskUserQuestion":
            return Question(tuple(_asked(block) for block in Payload(input).items("questions")), input)
        case _:
            return Permission(tool=tool, input=input)


def _asked(block: object) -> AskedQuestion:
    fields = Payload.of(block, "each question")
    options = tuple(_option(option) for option in fields.optional_items("options"))
    return AskedQuestion(fields.text("question"), options, fields.optional_flag("multiSelect"))


def _option(option: object) -> Option:
    fields = Payload.of(option, "each option")
    # Claude Code sends an empty description as often as none, and both mean the option has nothing to add.
    return Option(fields.text("label"), fields.optional_text("description") or None)


def narration(payload: Payload, key: str) -> str | None:
    """A field that only narrates its hook's turn, as text, and None when it carries none: a Stop's closing reply, or a
    StopFailure's kind of error and the text it showed."""
    match payload.fields.get(key):
        case str() as text:
            return text
        case None:
            return None
        case other:
            # Not refused, as a hook that names no turn is: the prompt_id says which turn ended, and this field only
            # how that turn is narrated. Refusing the hook over the narration would lose the turn's end, so the turn
            # is taken and the loud line says why it will be told without this field.
            logger.error(
                f"{payload.fields.get('hook_event_name')} carried {key} as {type(other).__name__}, not a string, so its turn is told without it"
            )
            return None


def _mode(payload: Payload) -> Mode | None:
    """The session's permission mode as the hook reports it, which every hook hands reads a mode from carries."""
    # Not refused when it is missing or strange, as a hook that names no turn is: the hook's event and its turn are what
    # move the session, and refusing a Stop over its mode would lose that turn's telling.
    # [LAW:no-silent-failure] a hook with no mode, or a strange one, leaves the session in the mode it last reported, and the log says why.
    event = payload.fields.get("hook_event_name")
    match (payload.fields.get("agent_id"), payload.fields.get("permission_mode")):
        case (str(), _):
            # Fired inside a subagent, which runs in its own mode: that mode is not the session's.
            return None
        case (_, str() as name):
            # An unknown mode is not logged: it is said by its name wherever the mode is, which is louder.
            return PERMISSION_MODES.get(name) or UnknownMode(name)
        case (_, None):
            logger.error(f"{event} carried no permission_mode, so the session keeps the mode it last reported")
            return None
        case (_, other):
            logger.error(
                f"{event} carried permission_mode as {type(other).__name__}, not a string, so the session keeps the mode it last reported"
            )
            return None


def _prompt(payload: Payload) -> PromptId:
    """The prompt_id that names the turn a prompt opens or a Stop ends, which every one of them carries.

    Raises Rejected for a hook that names no turn: nothing inland could match it to its records or its Stop.
    """
    return PromptId(payload.text("prompt_id"))


# [LAW:one-source-of-truth] the start sources and end reasons hands knows are their types', read off them
# rather than listed again.
_KNOWN_SOURCES: Mapping[str, StartSource] = {source: source for source in get_args(StartSource)}
_KNOWN_REASONS: Mapping[str, EndReason] = {reason: reason for reason in get_args(EndReason)}


def _start_source(source: str) -> StartSource | UnknownSource:
    # Not refused: a start refused would leave its session, the brain's among them, unjoined, every hook after it of a
    # session nobody holds.
    if source not in _KNOWN_SOURCES:
        logger.error(
            f"SessionStart source {source!r} is not one hands knows: the session joins as one started from scratch"
        )
        return UnknownSource(source)
    return _KNOWN_SOURCES[source]


def _end_reason(reason: str) -> EndReason:
    # Not refused: the shim has already removed the file, so a refused end would leave the session listed with nothing
    # left to end it. A reason this version does not know is spoken as an end nobody
    # chose, which is the loud way to be wrong.
    return _KNOWN_REASONS.get(reason, "other")


# With no mode set, ExitPlanMode goes back to the mode the session had before it planned.
_MODE_AFTER_PLAN: Mapping[ModeAfterPlan, list[object]] = {
    "resume": [],
    "acceptEdits": [{"type": "setMode", "mode": "acceptEdits", "destination": "session"}],
    "default": [{"type": "setMode", "mode": "default", "destination": "session"}],
}


def name_output(name: str) -> Mapping[str, object]:
    """What a UserPromptSubmit hook prints to set its session's name, the title Claude Code shows on its terminal."""
    return {"hookSpecificOutput": {"hookEventName": "UserPromptSubmit", "sessionTitle": name}}


@overload
def hook_output(reply: Allow | AllowWith | Approve | Deny | DenyAndInterrupt) -> Mapping[str, object]: ...
@overload
def hook_output(reply: HookReply) -> Mapping[str, object] | None: ...
def hook_output(reply: HookReply) -> Mapping[str, object] | None:
    """What a waiting PermissionRequest hook prints for Claude Code; None leaves the question to its dialog."""
    # The reply shape Claude Code parses from a PermissionRequest hook's stdout.
    match reply:
        case Allow():
            decision: dict[str, object] = {"behavior": "allow"}
        case AllowWith(input=input):
            decision = {"behavior": "allow", "updatedInput": dict(input)}
        case Approve(mode=mode):
            # What the plan dialog's own yeses send: an empty input, so the plan is read from its file as the
            # user left it, and the mode to leave plan mode for. Claude Code ignores an allow with no updatedInput for a
            # tool that asks the user something, and shows its dialog instead.
            decision = {"behavior": "allow", "updatedInput": {}, "updatedPermissions": _MODE_AFTER_PLAN[mode]}
        case Deny(message=message):
            decision = {"behavior": "deny", "message": message}
        case DenyAndInterrupt(message=message):
            # Refused, and the turn it is in ends: hands is ending it, so it runs on to no other tool.
            decision = {"behavior": "deny", "message": message, "interrupt": True}
        case Withdraw():
            return None
    return {"hookSpecificOutput": {"hookEventName": "PermissionRequest", "decision": decision}}
