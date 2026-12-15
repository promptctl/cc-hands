"""The questions one listener has heard, independently of the session currently in focus."""

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from hands.clock import Clock
from hands.core.effects import Allow, Approve, Asking, Decision
from hands.core.permissions import PresentedQuestion, QuestionsAtStart, SpokenAnswer, heard
from hands.core.place import ReadbackReceipt
from hands.core.playback import Labelled
from hands.core.session import RequestId, Session, SessionId, holds
from hands.core.spoken import spoken_count
from hands.voice.selection import as_heard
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
        self._selected: tuple[RequestId, float] | None = None
        self._number = 0

    def present(self, question: Asking, label: str, words: str, clock: Clock) -> Labelled:
        if not _mentions(words, label):
            words = f"{label}. {words}"
        if not self._readings:
            self._number = 0
        self._number += 1
        offer = PresentedQuestion(question.request, label, words, f"request {spoken_count(self._number)}")
        reading = Reading(question, offer, clock.now())
        self._readings[question.request] = reading
        self._selected = None

        def heard() -> None:
            reading.heard = clock.now()
            if len(self._readings) == 1 and self._readings.get(question.request) is reading:
                self._selected = question.request, reading.heard

        return Labelled(words, f"the question from {label}", ReadbackReceipt(when_played=heard))

    def pending(self, live: Mapping[SessionId, Session]) -> None:
        self._readings = {
            request: reading for request, reading in self._readings.items()
            if holds(live.get(reading.question.session), request)
        }

    def at(self, began: float) -> QuestionsAtStart:
        # [LAW:no-ambient-temporal-coupling] A press can reach the pipeline after playback finishes.
        return QuestionsAtStart(
            tuple(reading.offer for reading in self._readings.values() if reading.presented <= began),
            tuple(r for r, reading in self._readings.items() if reading.heard is not None and reading.heard <= began),
            self._selected[0] if self._selected is not None and self._selected[1] <= began else None,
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
        offers = window.presented
        if not words or any(words == as_heard(item.words) for item in offers):
            return {"error": "No new answer was heard. Leave the decision pending."}
        # [LAW:no-ambient-temporal-coupling] Resolve names before consulting live requests.
        # Withdrawal during transcription cannot make a name refer to the remaining question.
        named = [item for item in offers if _mentions(words, item.label)]
        numbered = [item for item in offers if _mentions(words, item.choice)]
        candidates = named or list(offers)
        if numbered:
            candidates = [item for item in numbered if item in candidates]
        elif not named and window.selected is not None:
            candidates = [item for item in offers if item.request == window.selected]
        if len(candidates) != 1 or candidates[0].request != request:
            turn.used = True
            choices = " ".join(f"{item.choice.capitalize()}. {item.words}" for item in offers)
            return read_back(f"Which request do you mean? {choices}", "the pending requests in order")

        [offer] = candidates
        reading = self._readings.get(request)
        if reading is None or reading.offer is not offer:
            turn.used = True
            return read_back("That request is no longer available. Check its terminal.", "the stale request")
        if decision is None:
            turn.used = True

            def selected() -> None:
                if self._readings.get(request) is reading:
                    reading.heard = clock.now()
                    self._selected = request, reading.heard

            on_readback(selected)
            return read_back(offer.words, f"the question from {offer.label}")
        if request not in window.heard or (not named and not numbered and window.selected != request):
            return read_back(f"Ask me to repeat the question from {offer.label} first.", "the unheard question")
        if _needs_repeat(words, offer, decision):
            return {"error": "No clear decision was heard. Call repeat_decision and wait for an answer."}
        turn.used = True
        return None


def _mentions(words: str, phrase: str) -> bool:
    return f" {as_heard(phrase)} " in f" {as_heard(words)} "


def _needs_repeat(words: str, offer: PresentedQuestion, decision: Decision) -> bool:
    # A name or a request number identifies a question without answering it.
    rest = f" {words} ".replace(f" {as_heard(offer.label)} ", " ").replace(f" {as_heard(offer.choice)} ", " ").strip()
    if not rest or re.search(r"\brepeat\b|\b(?:say|hear|read|ask)\b.*\bagain\b|\bwhat was that\b", rest):
        return True
    if isinstance(decision, Allow | Approve):
        if re.search(r"\b(?:no|not|don t|deny|reject|wait)\b", rest):
            return True
        return not isinstance(heard(rest), Allow) and not re.search(
            r"\b(?:yes|allow|approve|go ahead|let it|proceed)\b", rest
        )
    return False


def decision_note(answer: SpokenAnswer) -> str:
    offers = answer.questions.presented
    if len(offers) < 2:
        return ""
    choices = ", ".join(f"{item.choice} for {item.label} (id {item.request})" for item in offers)
    return f"[hands] Pending decisions as the user started speaking: {choices}. Use repeat_decision for a selection."
