"""A proposed action, the listener who heard it, and that listener's receipt."""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Literal, Protocol

from hands.clock import Clock
from hands.core.effects import Allow, Deny
from hands.core.place import ClientCall, ReplyTo
from hands.core.session import RequestId
from hands.core.spoken import for_confirmation
from hands.sessions.hostaction import AnswerPermission, DirectsActions, Operation, Outcome, PressEscape, SendPrompt
from hands.sessions.hostregistry import Connected, HostRegistry
from hands.sessions.overview import ReadDetail, overview
from hands.sessions.payload import Rejected, prompt_text
from hands.voice.clips import ReplyAddress
from hands.voice.selection import Picked, Selection
from hands.voice.tool import Body, Result, Tool, read_back, tool

Requested = Literal["prompt", "escape", "allow", "deny"]


@dataclass(eq=False)
class Proposal:
    address: ReplyAddress
    target: Picked
    membership: str
    epoch: int
    host_membership: str
    label: str
    operation: Operation
    confirmation: str
    delivered: bool = False


@dataclass(eq=False)
class Receipt:
    id: str
    proposal: Proposal
    outcome: Outcome | None = None
    pending: asyncio.Future[Outcome] | None = None

    def report(self) -> Result:
        action = self.proposal
        return {
            "action_id": self.id,
            "target": action.target.ref,
            "status": "pending" if self.outcome is None else self.outcome.status,
            "message": "Awaiting the host receipt." if self.outcome is None else self.outcome.message,
        }


@dataclass
class _Conversation:
    proposal: Proposal | None = None
    receipt: Receipt | None = None
    generation: int = 0
    repeat: Receipt | None = None

    def heard(self, proposal: Proposal) -> None:
        if self.proposal is proposal:
            proposal.delivered = True
        elif self.proposal is not None:
            # A delayed readback can be the last proposal the caller heard.
            self.proposal.delivered = False


class DirectedActions:
    def __init__(
        self,
        address: Callable[[], ReplyAddress],
        when_gone: Callable[[ClientCall], asyncio.Future[None]],
        selection: Callable[[ReplyTo | None], Selection | None],
        on_readback: Callable[[Callable[[], None]], None],
        registry: HostRegistry,
        read: ReadDetail,
        hosts: DirectsActions,
        clock: Clock,
    ) -> None:
        self._address = address
        self._when_gone = when_gone
        self._selection = selection
        self._on_readback = on_readback
        self._registry = registry
        self._read = read
        self._hosts = hosts
        self._clock = clock
        self._clients: dict[ReplyTo, _Conversation] = {}

    def _client(self, destination: ReplyTo | None) -> _Conversation | None:
        if destination == "desk":
            return self._clients.setdefault(destination, _Conversation())
        if not isinstance(destination, ClientCall):
            return None
        gone = self._when_gone(destination)
        if gone.done():
            return None
        if destination not in self._clients:
            self._clients[destination] = _Conversation()
            gone.add_done_callback(lambda _: self._clients.pop(destination, None))
        return self._clients[destination]

    async def propose(self, action: Requested, text: str) -> Result:
        address = self._address()
        client = self._client(address.destination)
        selection = self._selection(address.destination)
        if client is None or selection is None or address.turn_id is None:
            return {"error": "A directed action needs a current desk or client turn."}
        # A newer proposal supersedes an earlier one, including one still reading its question.
        client.generation += 1
        generation = client.generation
        client.proposal = None
        client.repeat = None
        picked = selection.chosen
        if picked is None:
            return {"error": "Resolve which session the speaker means before proposing an action."}
        if text and action != "prompt":
            return {"error": "Only a proposed prompt takes text."}
        seen = self._registry.locate(picked.ref["host"], picked.ref["session_id"])
        if seen is None or not isinstance(seen[0], Connected):
            return {"error": "The selected session is unavailable."}
        connection, observation = seen
        detail = await self._read(picked.ref)
        if (
            self._client(address.destination) is not client
            or client.generation != generation
            or selection.chosen is not picked
            or not self._present(picked, connection.epoch, observation.membership)
        ):
            return {"error": "The selected session or caller changed before the action was presented."}
        if detail.get("kind") not in ("dialog", "standing", "update"):
            return {"error": str(detail.get("text", "The host could not read this session."))}
        host_membership = detail.get("host_membership")
        if not isinstance(host_membership, str) or not host_membership:
            return {"error": "This host cannot identify this session for a directed action."}
        if picked.observed != (observation.membership, host_membership):
            return {"error": "The selected session changed. Select the current session before proposing an action."}
        row = next(
            row
            for row in overview(self._registry.snapshot(), include_quiet=True, qualify_hosts=True)["sessions"]
            if row["ref"] == picked.ref
        )
        if picked.choice is not None and (
            picked.choice.project != observation.session.cwd.name or picked.choice.work != (observation.session.name or "")
        ):
            return {"error": "The selected session was renamed. Select it again to confirm the current name."}
        label = (
            f"{picked.choice.label}, on host {for_confirmation(picked.ref['host'])}"
            if picked.choice is not None
            else for_confirmation(row["label"])
        )
        operation: Operation
        match action:
            case "allow" | "deny":
                request = detail.get("permission_request")
                if not isinstance(request, str) or detail.get("host_epoch") != connection.epoch:
                    return {"error": "This host has no identifiable held permission to answer."}
                decision = Allow() if action == "allow" else Deny("The user denied this request.")
                operation = AnswerPermission(RequestId(request), decision)
                confirmation = f"{action} it"
                description = f"{label} asks: {for_confirmation(str(detail['text']))} To {action} that request"
            case "escape":
                operation = PressEscape()
                confirmation = "press escape"
                description = f"To press Escape in {label}, which may dismiss its current dialog"
            case "prompt":
                try:
                    operation = SendPrompt(prompt_text(text, "the proposed prompt"))
                except Rejected as fault:
                    return {"error": str(fault)}
                confirmation = "send it"
                description = f"To send these words to {label}: {for_confirmation(text)}"
        proposal = Proposal(
            address, picked, observation.membership, connection.epoch, host_membership, label, operation, confirmation
        )
        owner: _Conversation = client
        owner.proposal = proposal

        self._on_readback(lambda: owner.heard(proposal))
        return read_back(f"{description}, say “{confirmation}”.", "the action and how to confirm it")

    def _present(self, picked: Picked, epoch: int, membership: str) -> bool:
        seen = self._registry.locate(picked.ref["host"], picked.ref["session_id"])
        return (
            seen is not None
            and isinstance(seen[0], Connected)
            and seen[0].epoch == epoch
            and seen[1].membership == membership
        )

    def offered(self, destination: ReplyTo) -> Proposal | None:
        """What this listener had heard before their first words began."""
        client = self._client(destination)
        if client is not None and client.proposal is not None and client.proposal.delivered:
            return client.proposal
        return None

    def answer(self, offered: Proposal | None, destination: ReplyTo, words: str) -> Receipt | None:
        client = self._client(destination)
        if offered is not None and offered.address.destination != destination:
            offered = None
        if client is not None:
            client.generation += 1
        current = client.proposal if client is not None else None
        previous = client.repeat if client is not None else None
        if client is not None:
            client.proposal = None
            client.repeat = None
        phrase = " ".join(words.casefold().strip().rstrip(".!?").split())
        confirmation = phrase.removeprefix("yes, ").removeprefix("yes ")
        if previous is not None and previous.proposal.confirmation == confirmation and current is None:
            # Repeating an authorization reads its receipt until the caller makes a different request.
            if client is not None:
                client.repeat = previous
            return previous
        proposal = offered or current
        if proposal is None or confirmation not in ("send it", "press escape", "allow it", "deny it"):
            return None
        selection = self._selection(destination)
        receipt = Receipt(self._clock.uuid(), proposal)
        if (
            current is not offered
            or current is None
            or not current.delivered
            or proposal.confirmation != confirmation
            or selection is None
            or selection.chosen is not proposal.target
        ):
            # This answer was meant for a directed action. Falling through to the ordinary brain could
            # interpret the same words as permission to send a completely unrelated local draft.
            receipt.outcome = Outcome(
                "unwritten", "That confirmation no longer matches a current proposal. Nothing was sent."
            )
        if client is not None:
            client.receipt = client.repeat = receipt
        return receipt

    async def apply(self, receipt: Receipt) -> Outcome:
        """Called by the stage's single consumer when it takes this authorized turn from its queue."""
        if receipt.outcome is not None:
            return receipt.outcome
        if receipt.pending is not None:
            return await asyncio.shield(receipt.pending)
        receipt.pending = asyncio.get_running_loop().create_future()
        proposal = receipt.proposal
        result = Outcome("possibly_written", "The action was interrupted before the host receipt was available.")
        try:
            client = self._client(proposal.address.destination)
            selection = self._selection(proposal.address.destination)
            if client is None or selection is None or selection.chosen is not proposal.target:
                result = Outcome("unwritten", "The caller or selected session changed before dispatch.")
            elif not self._present(proposal.target, proposal.epoch, proposal.membership):
                result = Outcome("unwritten", "The selected host connection or session membership changed.")
            else:
                ref = proposal.target.ref
                result = await self._hosts.act_at(
                    ref["host"], ref["session_id"], proposal.epoch, proposal.operation, proposal.host_membership
                )
            return result
        finally:
            receipt.outcome = result
            receipt.pending.set_result(result)

    def latest(self) -> Result:
        client = self._client(self._address().destination)
        if client is None or client.receipt is None:
            return {"error": "This conversation has no authorized action receipt."}
        return client.receipt.report()


class SpokenActions(Protocol):
    def offered(self, destination: ReplyTo) -> Proposal | None: ...
    def answer(self, offered: Proposal | None, destination: ReplyTo, words: str) -> Receipt | None: ...
    def apply(self, receipt: Receipt) -> Awaitable[Outcome]: ...


class ActionTools(Protocol):
    def propose(self, action: Requested, text: str) -> Awaitable[Result]: ...
    def latest(self) -> Result: ...


def directed_tools(actions: ActionTools | None) -> tuple[Tool[Result], Tool[Result]]:
    async def propose_session_action(action: Requested, text: str = "") -> Result:
        """Present a prompt, Escape keypress or held permission decision for the session selected by this caller.
        Hands speaks the exact proposal and listens for the user's confirmation. Wait for the user after the readback.
        Use this for an explicitly directed action across hosts.

        Args:
            action: The operation the user asked for.
            text: Exact prompt to send, for prompt only.
        """
        return await actions.propose(action, text) if actions else {"error": "Directed actions are unavailable."}

    async def session_action_receipt() -> Result:
        """Read the most recent authorized send or permission decision for this caller. This never repeats it."""
        return actions.latest() if actions else {"error": "Directed actions are unavailable."}

    propose: Body[Result] = propose_session_action
    latest: Body[Result] = session_action_receipt
    return tool(propose), tool(latest)
