"""What the user asks a session's keyboard to do besides send a draft, what came of it, and the one function that decides."""

from dataclasses import dataclass

from hands.core.effects import Command, Fritter, Key, MaybeTyped, NotTyped, Type, Typed
from hands.core.reach import AtItsDialog, SessionEnded, UnknownSession, Unreached, Unwrapped, writer
from hands.core.session import Gone, Registry, Session, SessionId
from hands.core.standing import AtDialog, AtRest, Delegating, ShellRunning, standing_of
from hands.core.tmux import Keyboard, Pane


@dataclass(frozen=True)
class SendCommand:
    session: SessionId
    command: Command


@dataclass(frozen=True)
class Interrupt:
    """Stop what the session is doing, as Escape at its keyboard does."""

    session: SessionId


KeyboardRequest = SendCommand | Interrupt


@dataclass(frozen=True)
class NothingRunning:
    """The session is at its prompt, so there is nothing to interrupt."""

    session: SessionId


@dataclass(frozen=True)
class InBackground:
    """The session is at its prompt, with subagents it started in the background still working: Escape there stops
    none of them, so there is nothing it would interrupt."""

    session: SessionId
    subagents: int


KeyboardOutcome = (
    Unreached
    | NothingRunning
    | InBackground
    | Typed[Command | Key]
    | NotTyped[Command | Key]
    | MaybeTyped[Command | Key]
)


def decide(registry: Registry, request: KeyboardRequest, pane: Keyboard) -> KeyboardOutcome | Type[Command | Key]:
    """One request in, with where keys typed for its session go in tmux; what came of it, or what to type. The registry is
    unchanged either way. No I/O."""
    id = request.session
    match registry.sessions.get(id):
        case None:
            # A session at a startup dialog is here too: Claude Code runs no hook until it is answered.
            return UnknownSession(id)
        case Gone():
            return SessionEnded(id)
        case Session(membership=member) as session:
            match (request, standing_of(session), writer(member, pane)):
                case (_, _, Unwrapped() as unwrapped):
                    return unwrapped
                case (SendCommand(), AtDialog(), _):
                    # A dialog takes the command's characters and its Return as the answer to what it asked.
                    return AtItsDialog(id)
                case (SendCommand(command=command), _, Fritter() | Pane() as by):
                    # A working session queues it, and runs it as a command once its turn ends; one at
                    # its prompt runs it at once, though a subagent works in the background.
                    return Type(id, by, command)
                case (Interrupt(), AtRest() | ShellRunning(), _):
                    return NothingRunning(id)
                case (Interrupt(), Delegating(agents=agents), _):
                    return InBackground(id, agents)
                case (Interrupt(), _, Fritter() | Pane() as by):
                    # [LAW:types-are-the-program] Escape is the one key a request can press, and at a dialog it is the
                    # dialog's own "no": it closes and the turn stops, which is what stop means.
                    return Type(id, by, Key("escape"))
