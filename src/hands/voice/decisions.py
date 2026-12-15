"""The questions one listener has heard, independently of the session currently in focus."""

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from itertools import count

from hands.clock import Clock
from hands.core.effects import Allow, Answers, Approve, Asking, Decision, Deny, KeepPlanning
from hands.core.permissions import PresentedQuestion, QuestionsAtStart, SpokenAnswer, heard
from hands.core.place import ReadbackReceipt
from hands.core.playback import Labelled
from hands.core.session import RequestId, Session, SessionId, holds
from hands.core.spoken import spoken_count
from hands.voice.selection import as_heard
from hands.voice.speech import Names, missed_question
from hands.voice.tool import Result, read_back


@dataclass
class Reading:
    question: Asking
    offer: PresentedQuestion
    presented: float
    heard: float | None = None


class Questions:
    def __init__(self) -> None:
        self._readings: dict[RequestId, Reading] = {}
        self._selected: Reading | None = None
        self._numbers = count(1)

    def present(self, question: Asking, label: str, words: str, clock: Clock) -> Labelled:
        if not _mentions(words, label):
            words = f"{label}. {words}"
        offer = self._offer(question.request, label, words)
        played = self._begin(question, offer, clock, replay=False)
        return Labelled(words, f"the question from {label}", ReadbackReceipt(when_played=played))

    def _offer(self, request: RequestId, label: str, words: str) -> PresentedQuestion:
        return PresentedQuestion(request, label, words, f"request {spoken_count(next(self._numbers))}")

    def recover(self, live: Mapping[SessionId, Session], began: float, names: Names) -> None:
        # [LAW:no-ambient-temporal-coupling] The hook may still be waiting after an interrupted
        # narration or a change of listener. Its arrival permits a repeat, never an answer.
        self.pending(live)
        for session, state in live.items():
            for held in state.dialogs:
                if held.asked > began or held.request in self._readings:
                    continue
                label = names(session)
                question = Asking(session, held.request, held.on)
                offer = self._offer(held.request, label, missed_question(label, held.on))
                self._readings[held.request] = Reading(question, offer, held.asked)
                self._selected = None

    def _begin(self, question: Asking, offer: PresentedQuestion, clock: Clock, *, replay: bool) -> Callable[[], None]:
        # The new reading owns the next answer immediately. An old receipt can only finish its old reading.
        reading = Reading(question, offer, clock.now())
        self._readings[question.request] = reading
        self._selected = reading if replay or len(self._readings) == 1 else None

        def played() -> None:
            reading.heard = clock.now()

        return played

    def replaying(self) -> None:
        # [LAW:one-source-of-truth] A recording can ask about another operation in the same
        # project. Keep the choices for repeat_decision, but require a fresh hearing. Late
        # completions belong to the old readings, including ones already in flight.
        self._readings = {key: replace(reading, heard=None) for key, reading in self._readings.items()}
        self._selected = None

    def pending(self, live: Mapping[SessionId, Session]) -> None:
        self._readings = {
            request: reading for request, reading in self._readings.items()
            if holds(live.get(reading.question.session), request)
        }
        if self._selected is not None and self._selected.offer.request not in self._readings:
            self._selected = None

    def at(self, began: float) -> QuestionsAtStart:
        # [LAW:no-ambient-temporal-coupling] A press can reach the pipeline after playback finishes.
        target = self._selected
        return QuestionsAtStart(
            tuple(reading.offer for reading in self._readings.values() if reading.presented <= began),
            tuple(r for r, reading in self._readings.items() if reading.heard is not None and reading.heard <= began),
            target.offer.request if target is not None and target.heard is not None and target.heard <= began else None,
        )

    def resolve(
        self,
        turn: SpokenAnswer,
        request: RequestId,
        *,
        decision: Decision | None,
        on_readback: Callable[[Callable[[], None]], None],
        clock: Clock,
    ) -> Result | None:
        """Only a clear answer to the same question can proceed to the hook."""
        if turn.used:
            return read_back("That reply was already handled.", "the earlier reply")
        window = turn.questions
        words = as_heard(turn.words)
        if not words or any(words == as_heard(item.words) for item in window.presented):
            return {"error": "No new answer was heard. Leave the decision pending."}
        # [LAW:no-ambient-temporal-coupling] Choose from what this listener heard.
        # Only after that choice is made can the registry tell us if it is still available.
        match _target(window, words, decision):
            case PresentedQuestion() as offer if offer.request == request:
                pass
            case None if decision is not None:
                return {"error": "No clear decision was heard. Call repeat_decision and wait for an answer."}
            case _:
                turn.used = True
                choices = " ".join(f"{item.choice.capitalize()}. {item.words}" for item in window.presented)
                return read_back(f"Which request do you mean? {choices}", "the pending requests in order")

        reading = self._readings.get(request)
        turn.used = True
        if reading is None or reading.offer is not offer:
            return read_back("That request is no longer available. Check its terminal.", "the stale request")
        if decision is None:
            on_readback(self._begin(reading.question, offer, clock, replay=True))
            return read_back(offer.words, f"the question from {offer.label}")
        if request not in window.heard:
            return read_back(f"Ask me to repeat the question from {offer.label} first.", "the unheard question")
        return None


def _mentions(words: str, phrase: str) -> bool:
    return f" {as_heard(phrase)} " in f" {as_heard(words)} "


@dataclass(frozen=True)
class Clarify:
    """The listener needs to choose among the waiting requests."""


def _references(window: QuestionsAtStart, words: str) -> tuple[set[str], set[str], str]:
    numbers = set(re.findall(r"\brequest \d+\b", words))
    names = {as_heard(item.label) for item in window.presented if _mentions(words, item.label)}
    for name in sorted(names | numbers, key=len, reverse=True):
        words = f" {words} ".replace(f" {name} ", " ").strip()
    return names, numbers, words


def _target(window: QuestionsAtStart, words: str, decision: Decision | None) -> PresentedQuestion | Clarify | None:
    """Parse the spoken reference independently of the model's proposed request ID."""
    if isinstance(decision, Deny | KeepPlanning):
        # The reason can name a project or ask the session to repeat an operation.
        words = words.removesuffix(" " + as_heard(decision.message))
    if isinstance(decision, Answers):
        # Classify the command before masking free text. A proposed answer can quote
        # the whole request, including its project or request number.
        _, _, command = _references(window, words)
        if re.match(r"(?:(?:can|could|would) you )?(?:please )?repeat\b", command):
            return None
        # An option can itself be a project name. A follow-up may supply just the last answer.
        for value in decision.chosen:
            if value and _mentions(words, value):
                words = f" {words} ".replace(f" {as_heard(value)} ", " answer ").strip()

    names, numbers, words = _references(window, words)
    if numbers or names:
        choices = [
            item for item in window.presented
            if (not names or names == {as_heard(item.label)})
            and (not numbers or numbers == {as_heard(item.choice)})
        ]
        if len(choices) != 1:
            return Clarify()
        [target] = choices
    else:
        # [LAW:parse-dont-validate] Only an entire unqualified answer can inherit the
        # selected question. “Allow Billing” cannot be read as “Allow” for Shop.
        target = next((item for item in window.presented if item.request == window.selected), None)
        if target is None:
            if len(window.presented) != 1:
                return Clarify()
            [target] = window.presented
            if decision is not None and target.request in window.heard:
                return Clarify()
    if decision is not None and not _complete(words, decision):
        return None
    return target


def _complete(words: str, decision: Decision) -> bool:
    """A choice by itself, an unfinished phrase or a request to repeat supplies no decision."""
    reply = words.removeprefix("please ").removesuffix(" please").strip()
    match decision:
        case Allow() | Approve():
            return isinstance(heard(reply), Allow) or bool(re.fullmatch(
                r"(?:yes )?(?:allow|approve|go ahead|let it run|proceed)(?: (?:it|that|this|the plan|the request))?"
                r"(?: and (?:auto accept|manually approve) edits)?", reply
            ))
        case Deny() | KeepPlanning():
            return bool(re.fullmatch(
                r"(?:no )?(?:no|nope|deny|reject|don t|do not|keep planning|send it back)"
                r"(?: (?:it|this|that|the plan|the request|allow it|do that|run it))?", reply
            ))
        case Answers():
            return "answer" in reply.split() or reply in {"none", "neither", "nothing"}


def decision_note(answer: SpokenAnswer) -> str:
    offers = answer.questions.presented
    if not offers or (len(offers) == 1 and answer.questions.heard):
        return ""
    choices = ", ".join(f"{item.choice} for {item.label} (id {item.request})" for item in offers)
    return f"[hands] Pending decisions as the user started speaking: {choices}. Use repeat_decision for a missed question or a selection."
