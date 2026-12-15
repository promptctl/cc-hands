"""A proposed action, the listener who heard it, and that listener's receipt."""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Literal, Protocol

from hands.clock import Clock
from hands.core.effects import Allow, Asking, Decision, Deny
from hands.core.permissions import QuestionsAtStart
from hands.core.place import ClientCall, ReplyTo
from hands.core.playback import Labelled
from hands.core.session import RequestId, holds
from hands.core.spoken import for_confirmation
from hands.sessions import hoststart
from hands.sessions.hostaction import AnswerPermission, DirectsActions, Operation, Outcome, PressEscape, SendPrompt
from hands.sessions.hostregistry import Connected, HostRegistry
from hands.sessions.hostreport import host_name
from hands.sessions.overview import ReadDetail, overview
from hands.sessions.payload import Rejected, prompt_text
from hands.sessions.registry import Sessions
from hands.sessions.startsession import Started
from hands.voice.clips import ReplyAddress
from hands.voice.decisions import Questions
from hands.voice.drafts import LocalDraft, submit_draft
from hands.voice.readback import spoken_name
from hands.voice.selection import Picked, Selection
from hands.voice.tool import Body, Result, Tool, read_back, tool

Requested = Literal["prompt", "escape", "allow", "deny"]


@dataclass(eq=False)
class SessionProposal:
    address: ReplyAddress
    target: Picked
    membership: str
    epoch: int
    host_membership: str
    label: str
    operation: Operation
    confirmation: str
    delivered_at: float | None = None


@dataclass(eq=False)
class StartProposal:
    address: ReplyAddress
    target: hoststart.Target
    model: str | None
    label: str
    confirmation: str = "start it"
    delivered_at: float | None = None


@dataclass(eq=False)
class DraftProposal:
    address: ReplyAddress
    target: LocalDraft
    confirmation: str = "send it"
    delivered_at: float | None = None


type Proposal = SessionProposal | StartProposal | DraftProposal


@dataclass(frozen=True)
class LaunchOutcome:
    status: Literal["not_started", "possibly_started", "opened_unjoined", "joined"]
    message: str
    details: Result


def launch_outcome(target: hoststart.Target, result: hoststart.Result) -> LaunchOutcome:
    match result:
        case Started(session=session, pane=pane, tmux_session=tmux):
            return LaunchOutcome(
                "joined",
                "The new session joined Hands.",
                {"session": {"host": target.host, "session_id": session}, "tmux_session": tmux, "pane": pane},
            )
        case hoststart.OpenWindow(reason=reason, pane=pane, tmux_session=tmux):
            return LaunchOutcome("opened_unjoined", reason, {"tmux_session": tmux, "pane": pane})
        case hoststart.PossibleStart(reason):
            return LaunchOutcome("possibly_started", reason, {})
        case hoststart.NoStart(reason):
            return LaunchOutcome("not_started", reason, {})


type ActionResult = Outcome | LaunchOutcome


@dataclass(eq=False)
class Receipt:
    id: str
    proposal: Proposal
    listener: object = field(repr=False)
    outcome: ActionResult | None = None
    pending: asyncio.Future[ActionResult] | None = None

    def report(self) -> Result:
        action = self.proposal
        return {
            "action_id": self.id,
            "target": action.target.ref
            if not isinstance(action, StartProposal)
            else {"host": action.target.host, "project": action.target.project.path, "model": action.model},
            **(self.outcome.details if isinstance(self.outcome, LaunchOutcome) else {}),
            "status": "pending" if self.outcome is None else self.outcome.status,
            "message": "Awaiting the host receipt." if self.outcome is None else self.outcome.message,
        }


@dataclass
class _Conversation:
    listener: object = field(default_factory=object)
    proposal: Proposal | None = None
    receipt: Receipt | None = None
    generation: int = 0
    repeat: Receipt | None = None
    physical_offer: tuple[int, Proposal] | None = None
    questions: Questions = field(default_factory=Questions)
    physical_questions: tuple[int, QuestionsAtStart] | None = None

    def heard(self, proposal: Proposal, at: float) -> None:
        if self.proposal is proposal:
            proposal.delivered_at = at
        elif self.proposal is not None:
            # A delayed readback can be the last proposal the caller heard.
            self.proposal.delivered_at = None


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
        starts: hoststart.StartsProjects | None = None,
        *,
        sessions: Sessions | None = None,
        listener: Callable[[], ReplyTo | None] = lambda: "desk",
    ) -> None:
        self._address = address
        self._when_gone = when_gone
        self._selection = selection
        self._on_readback = on_readback
        self._registry = registry
        self._read = read
        self._hosts = hosts
        self._starts = starts
        self._sessions = sessions
        self._listener = listener
        self._clock = clock
        self._clients: dict[ReplyTo, _Conversation] = {}

    def _client(self, destination: ReplyTo | None) -> _Conversation | None:
        if destination == "desk" or destination == "conversation":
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

    def departed(self, destination: ReplyTo) -> None:
        # [LAW:no-ambient-temporal-coupling] Late readbacks and presses now refer to a
        # detached conversation. Retain its last receipt, never its offer or its hearing.
        if previous := self._clients.get(destination):
            self._clients[destination] = _Conversation(receipt=previous.receipt)

    def replaying(self, destination: ReplyTo | None) -> None:
        if client := self._client(destination):
            client.questions.replaying()

    def question(self, question: Asking, words: str) -> tuple[ReplyTo, Labelled] | None:
        destination = self._listener()
        client = self._client(destination)
        if destination is None or client is None or self._sessions is None:
            return None
        live = self._sessions.live_sessions()
        client.questions.pending(live)
        if not holds(live.get(question.session), question.request):
            return None
        # The draft remains staged. Its earlier readback no longer owns the next confirmation.
        client.generation += 1
        client.proposal = client.repeat = None
        label = spoken_name(self._sessions, question.session)
        return destination, client.questions.present(question, label, words, self._clock)

    def questions_at_start(self, destination: ReplyTo, turn: int | None = None) -> QuestionsAtStart:
        client = self._client(destination)
        if client is None:
            return QuestionsAtStart()
        if turn is None:
            return self._at(client, self._clock.now())
        captured = client.physical_questions
        return captured[1] if captured is not None and captured[0] == turn else QuestionsAtStart()

    def _at(self, client: _Conversation, at: float) -> QuestionsAtStart:
        if (sessions := self._sessions) is not None:
            client.questions.recover(sessions.live_sessions(), at, lambda session: spoken_name(sessions, session))
        return client.questions.at(at)

    def resolve_decision(self, request: RequestId, decision: Decision | None) -> Result | None:
        address = self._address()
        client = self._client(address.destination)
        if client is None or self._sessions is None or address.answer is None:
            return {"error": "No question was presented to this listener before they spoke. Leave it pending."}
        client.questions.pending(self._sessions.live_sessions())
        return client.questions.resolve(
            address.answer, request, decision=decision, on_readback=self._on_readback, clock=self._clock
        )

    def offer_draft(self, target: LocalDraft) -> None:
        address = self._address()
        client = self._client(address.destination)
        if client is None or address.turn_id is None:
            return
        # [LAW:single-enforcer] A local readback and a host proposal compete for
        # the same listener's next confirmation. Only one can answer “send it”.
        client.generation += 1
        proposal = DraftProposal(address, target)
        client.proposal = proposal
        client.repeat = None
        self._on_readback(lambda: client.heard(proposal, self._clock.now()))

    async def propose(self, action: Requested, text: str) -> Result:
        address = self._address()
        client = self._client(address.destination)
        selection = self._selection(address.destination)
        if address.destination == "conversation" or client is None or selection is None or address.turn_id is None:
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
            picked.choice.project != observation.session.cwd.name
            or picked.choice.work != (observation.session.name or "")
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
        proposal = SessionProposal(
            address, picked, observation.membership, connection.epoch, host_membership, label, operation, confirmation
        )
        owner: _Conversation = client
        owner.proposal = proposal

        self._on_readback(lambda: owner.heard(proposal, self._clock.now()))
        return read_back(f"{description}, say “{confirmation}”.", "the action and how to confirm it")

    async def propose_start(self, host: str, project: str, model: str) -> Result:
        address = self._address()
        caller = self._client(address.destination)
        if address.destination == "conversation" or caller is None or address.turn_id is None or self._starts is None:
            return {"error": "A host start needs a current caller and a host connection."}
        caller.generation += 1
        generation = caller.generation
        caller.proposal = None
        caller.repeat = None
        try:
            name = host_name(host)
        except Rejected as error:
            return {"error": str(error)}
        target = await self._starts.resolve_at(name, project)
        if isinstance(target, hoststart.NoStart):
            return {"error": target.reason}
        if self._client(address.destination) is not caller or caller.generation != generation:
            return {"error": "The caller or request changed before the project was presented."}
        folder = for_confirmation(target.project.path)
        chosen_model = f"the model named {for_confirmation(model)}" if model else "Claude Code’s default model"
        label = f"{folder} on host {for_confirmation(target.host)}, using {chosen_model}"
        proposal = StartProposal(address, target, model or None, label)
        caller.proposal = proposal
        self._on_readback(lambda: caller.heard(proposal, self._clock.now()))
        return read_back(f"To start a new session in {label}, say “start it”.", "the host, project and model")

    def _present(self, picked: Picked, epoch: int, membership: str) -> bool:
        seen = self._registry.locate(picked.ref["host"], picked.ref["session_id"])
        return (
            seen is not None
            and isinstance(seen[0], Connected)
            and seen[0].epoch == epoch
            and seen[1].membership == membership
        )

    def desk_capture(self, turn: int, at: float | None) -> None:
        self.capture_press("desk", at)(turn)

    def capture_press(self, call: ReplyTo, at: float | None = None) -> Callable[[int], None]:
        client, offered = self._client(call), self.offered(call)
        if offered is not None and at is not None and offered.delivered_at is not None and at < offered.delivered_at:
            offered = None

        began = self._clock.now() if at is None else at
        questions = self._at(client, began) if client is not None else QuestionsAtStart()

        def opened(turn: int) -> None:
            if client is not None:
                client.physical_questions = turn, questions
                client.physical_offer = (turn, offered) if offered is not None else None

        return opened

    def offered_on_press(self, call: ReplyTo, turn: int) -> Proposal | None:
        client = self._client(call)
        if client is not None and client.physical_offer is not None and client.physical_offer[0] == turn:
            return client.physical_offer[1]
        return None

    def offered(self, destination: ReplyTo) -> Proposal | None:
        """What this listener had heard before their first words began."""
        client = self._client(destination)
        if client is not None and client.proposal is not None and client.proposal.delivered_at is not None:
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
        if proposal is None or confirmation not in ("send it", "press escape", "allow it", "deny it", "start it"):
            return None
        if isinstance(proposal, DraftProposal) and confirmation != proposal.confirmation:
            # A session may be asking for permission while another has a draft.
            return None
        selection = self._selection(destination)
        receipt = Receipt(self._clock.uuid(), proposal, client.listener if client else None)
        if (
            current is not offered
            or current is None
            or current.delivered_at is None
            or proposal.confirmation != confirmation
            or (
                isinstance(proposal, SessionProposal) and (selection is None or selection.chosen is not proposal.target)
            )
        ):
            # This answer was meant for a directed action. Falling through to the ordinary brain could
            # interpret the same words as permission to send a completely unrelated local draft.
            reason = "That confirmation no longer matches a current proposal."
            if isinstance(proposal, DraftProposal):
                reason = f"Ask me to read the draft for {proposal.target.label} again before you say send it."
            receipt.outcome = (
                LaunchOutcome("not_started", reason, {})
                if isinstance(proposal, StartProposal)
                else Outcome("unwritten", reason + " Nothing was sent.")
            )
        if client is not None:
            client.receipt = client.repeat = receipt
        return receipt

    async def apply(self, receipt: Receipt) -> ActionResult:
        """Called by the stage's single consumer when it takes this authorized turn from its queue."""
        if receipt.outcome is not None:
            return receipt.outcome
        if receipt.pending is not None:
            return await asyncio.shield(receipt.pending)
        receipt.pending = asyncio.get_running_loop().create_future()
        proposal = receipt.proposal
        result: ActionResult = (
            LaunchOutcome("possibly_started", "The call was interrupted before the host answered.", {})
            if isinstance(proposal, StartProposal)
            else Outcome("possibly_written", "The action was interrupted before the host receipt was available.")
        )
        try:
            def still_here() -> bool:
                caller = self._client(proposal.address.destination)
                return caller is not None and caller.listener is receipt.listener

            selection = self._selection(proposal.address.destination)
            if isinstance(proposal, StartProposal):
                if not still_here() or self._starts is None:
                    result = LaunchOutcome("not_started", "The caller left before dispatch.", {})
                else:
                    result = launch_outcome(
                        proposal.target, await self._starts.start_at(proposal.target, proposal.model)
                    )
            elif isinstance(proposal, DraftProposal):
                if not still_here():
                    result = Outcome("unwritten", "The caller left before sending. Nothing was sent.")
                else:
                    result = await submit_draft(proposal.target, receipt.id, still_here)
            elif not still_here() or selection is None or selection.chosen is not proposal.target:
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
    def question(self, question: Asking, words: str) -> tuple[ReplyTo, Labelled] | None: ...
    def questions_at_start(self, destination: ReplyTo, turn: int | None = None) -> QuestionsAtStart: ...
    def offered_on_press(self, call: ReplyTo, turn: int) -> Proposal | None: ...
    def offered(self, destination: ReplyTo) -> Proposal | None: ...
    def answer(self, offered: Proposal | None, destination: ReplyTo, words: str) -> Receipt | None: ...
    def apply(self, receipt: Receipt) -> Awaitable[ActionResult]: ...


class ActionTools(Protocol):
    def resolve_decision(self, request: RequestId, decision: Decision | None) -> Result | None: ...
    def offer_draft(self, target: LocalDraft) -> None: ...
    def propose_start(self, host: str, project: str, model: str) -> Awaitable[Result]: ...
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


def host_start_tool(actions: ActionTools | None) -> Tool[Result]:
    async def propose_host_start(host: str, project: str, model: str = "") -> Result:
        """Propose a new session on the enrolled host explicitly named by the caller. Hands reads back the resolved
        directory, host and model. Wait for this caller to confirm.

        Args:
            host: The host named by the user.
            project: A project name or absolute or home-relative path on that host.
            model: A model the user requested, or empty for Claude Code's default on the host.
        """
        return (
            await actions.propose_start(host, project, model) if actions else {"error": "Host starts are unavailable."}
        )

    body: Body[Result] = propose_host_start
    return tool(body)
