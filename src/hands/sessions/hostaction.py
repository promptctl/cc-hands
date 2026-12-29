"""A user-authorized action delivered to its owning host, and what that host knows happened."""

import asyncio
import json
from collections.abc import Awaitable, Callable, Coroutine
from dataclasses import asdict, dataclass
from typing import Literal, Protocol

from hands.core.drafts import DestinationUnavailable, DifferentDraft, DraftOutcome, Queued, SendDraft
from hands.core.effects import Allow, Deny, MaybeTyped, NotTyped, Typed
from hands.core.keyboard import InBackground, Interrupt, KeyboardOutcome, NothingRunning
from hands.core.permissions import Answered, Delivery, Undelivered
from hands.core.reach import AtItsDialog, SessionEnded, UnknownSession, Unwrapped
from hands.core.session import Held, Permission, PromptText, RequestId, Session, SessionId
from hands.core.standing import AtDialog, standing_of
from hands.sessions.hostreport import HostName
from hands.sessions.payload import Payload, Rejected, one_of, prompt_text


@dataclass(frozen=True)
class SendPrompt:
    text: PromptText


@dataclass(frozen=True)
class PressEscape:
    pass


@dataclass(frozen=True)
class AnswerPermission:
    request: RequestId
    decision: Allow | Deny


type Operation = SendPrompt | PressEscape | AnswerPermission
type Status = Literal["written", "unwritten", "possibly_written", "answered"]


@dataclass(frozen=True)
class Outcome:
    status: Status
    message: str


class DirectsActions(Protocol):
    def act_at(
        self, host: HostName, session: SessionId, epoch: int, operation: Operation, membership: str
    ) -> Awaitable[Outcome]: ...


@dataclass(frozen=True)
class Action:
    connection: str
    number: int
    session: SessionId
    operation: Operation
    membership: str

    def frame(self) -> str:
        match self.operation:
            case SendPrompt(text=text):
                fields = {"operation": "prompt", "text": str(text)}
            case PressEscape():
                fields = {"operation": "escape"}
            case AnswerPermission(request=request, decision=decision):
                fields = {
                    "operation": "permission",
                    "request": request,
                    "decision": "allow" if isinstance(decision, Allow) else "deny",
                }
                if isinstance(decision, Deny):
                    fields["message"] = decision.message
        return json.dumps(
            {
                "kind": "act",
                "connection": self.connection,
                "number": self.number,
                "session_id": self.session,
                "membership": self.membership,
                **fields,
            }
        )

    @classmethod
    def parse(cls, fields: Payload) -> "Action":
        conn, number, session = identity(fields)
        operation: Operation
        match fields.text("operation"):
            case "prompt":
                operation = SendPrompt(prompt_text(fields.text("text"), "the directed prompt"))
            case "escape":
                operation = PressEscape()
            case "permission":
                request = fields.text("request")
                if not request:
                    raise Rejected("a permission answer needs its held request ID")
                decision = one_of(fields.text("decision"), ("allow", "deny"), "permission decision")
                operation = AnswerPermission(
                    RequestId(request), Allow() if decision == "allow" else Deny(fields.text("message"))
                )
            case other:
                raise Rejected(f"unknown directed operation {other!r}")
        return cls(conn, number, session, operation, fields.text("membership"))

    def answer(self, result: Outcome) -> str:
        return json.dumps(
            {
                "kind": "action_receipt",
                "connection": self.connection,
                "number": self.number,
                "session_id": self.session,
                **asdict(result),
            }
        )


def identity(fields: Payload) -> tuple[str, int, SessionId]:
    connection, number = sequence(fields)
    return connection, number, fields.session_id()


def sequence(fields: Payload) -> tuple[str, int]:
    connection, number = fields.text("connection"), fields.integer("number")
    if not connection or number < 1:
        raise Rejected("an action needs its connection and a positive sequence number")
    return connection, number


def outcome_from(fields: Payload) -> Outcome:
    status: Status = one_of(
        fields.text("status"), ("written", "unwritten", "possibly_written", "answered"), "action outcome"
    )
    return Outcome(status, fields.text("message"))


class ActionTarget(Protocol):
    def live_session(self, session: SessionId) -> Session | None: ...
    def draft(self, request: SendDraft) -> Awaitable[DraftOutcome]: ...
    def keyboard(self, request: Interrupt) -> Awaitable[KeyboardOutcome]: ...
    def deliver(self, request: RequestId, decision: Allow | Deny) -> Awaitable[Delivery]: ...


async def apply(sessions: ActionTarget, action: Action) -> Outcome:
    session = action.session
    match action.operation:
        case SendPrompt(text=text):
            result = await sessions.draft(SendDraft(session, text))
        case PressEscape():
            result = await sessions.keyboard(Interrupt(session))
        case AnswerPermission(request=request, decision=decision):
            live = sessions.live_session(session)
            standing = standing_of(live) if live is not None else None
            if (
                not isinstance(standing, AtDialog)
                or not isinstance(standing.by, Held)
                or not isinstance(standing.by.on, Permission)
                or standing.by.request != request
            ):
                return Outcome("unwritten", "That permission request is no longer waiting.")
            # No await between checking the owning session and handing the decision to this precise hook.
            outcome = await sessions.deliver(request, decision)
            if isinstance(outcome, Undelivered):
                return Outcome("unwritten", "The answer did not reach the waiting hook. Check the session’s terminal.")
            if isinstance(outcome, Answered):
                return Outcome("answered", "The host handed the answer to the waiting permission hook.")
            return Outcome("unwritten", "The host could not apply that answer to the held permission request.")
    match result:
        case DestinationUnavailable():
            return Outcome("unwritten", "Couldn’t check the Codex chat. Nothing was queued.")
        case Queued():
            return Outcome("written", "Codex queued the prompt.")
        case Typed():
            return Outcome(
                "written",
                "The host wrote the prompt." if isinstance(action.operation, SendPrompt) else "The host wrote Escape.",
            )
        case NotTyped(reason=why):
            return Outcome("unwritten", why)
        case MaybeTyped(reason=why):
            return Outcome("possibly_written", why)
        case DifferentDraft():
            return Outcome("unwritten", "A different draft is staged. It was left in place.")
        case AtItsDialog():
            return Outcome("unwritten", "The session is waiting at a dialog.")
        case UnknownSession() | SessionEnded():
            return Outcome("unwritten", "The session is no longer on this host.")
        case Unwrapped():
            return Outcome("unwritten", "The host has no keyboard that reaches this session.")
        case NothingRunning() | InBackground():
            return Outcome("unwritten", "Nothing in the foreground can be interrupted.")
        case _:
            raise RuntimeError(f"unexpected host action result: {type(result).__name__}")


MAX_ACTIONS = 64


class Numbered(Protocol):
    @property
    def connection(self) -> str: ...
    @property
    def number(self) -> int: ...


class Received[Request: Numbered, Receipt]:
    """One ordered connection. Keep a bounded receipt history and never execute an old number again."""

    def __init__(
        self,
        connection: str,
        perform: Callable[[Request], Coroutine[object, object, Receipt]],
        refused: Callable[[str], Receipt],
        uncertain: Callable[[str], Receipt],
    ) -> None:
        self.connection = connection
        self._perform = perform
        self._refused = refused
        self._uncertain = uncertain
        self._through = 0
        self._receipts: dict[int, tuple[Request, asyncio.Future[Receipt]]] = {}

    def receive(self, action: Request, group: asyncio.TaskGroup) -> asyncio.Future[Receipt]:
        if action.connection != self.connection:
            return _finished(self._uncertain("This action belongs to an earlier connection."))
        if (prior := self._receipts.get(action.number)) is not None:
            if prior[0] == action:
                return prior[1]
            return _finished(self._refused("That sequence number was already used for a different action."))
        if action.number <= self._through:
            return _finished(self._uncertain("The receipt has expired. The action was not repeated."))
        self._through = action.number
        if len(self._receipts) >= MAX_ACTIONS:
            completed = next((n for n, (_, receipt) in self._receipts.items() if receipt.done()), None)
            if completed is None:
                return _finished(self._refused("The host is busy completing earlier actions."))
            del self._receipts[completed]
        receipt = group.create_task(self._perform(action))
        self._receipts[action.number] = action, receipt
        return receipt


class ReceivedActions(Received[Action, Outcome]):
    def __init__(self, connection: str, perform: Callable[[Action], Coroutine[object, object, Outcome]]) -> None:
        super().__init__(
            connection, perform, lambda why: Outcome("unwritten", why), lambda why: Outcome("possibly_written", why)
        )


def _finished[T](value: T) -> asyncio.Future[T]:
    answer: asyncio.Future[T] = asyncio.get_running_loop().create_future()
    answer.set_result(value)
    return answer
