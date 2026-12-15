"""The questions one listener has heard, independently of the session currently in focus."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass

from hands.clock import Clock
from hands.core.effects import Asking
from hands.core.permissions import QuestionsAtStart, SpokenAnswer
from hands.core.place import ReadbackReceipt
from hands.core.playback import Labelled
from hands.core.session import RequestId, Session, SessionId, holds
from hands.voice.selection import as_heard
from hands.voice.tool import Result, read_back


@dataclass
class Reading:
    question: Asking
    label: str
    words: str
    presented: float
    heard: float | None = None


class Questions:
    def __init__(self) -> None:
        self._readings: dict[RequestId, Reading] = {}
        self._selected: tuple[RequestId, float] | None = None

    def present(self, question: Asking, label: str, words: str, clock: Clock) -> Labelled:
        reading = Reading(question, label, words, clock.now())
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
            tuple(r for r, reading in self._readings.items() if reading.presented <= began),
            tuple(r for r, reading in self._readings.items() if reading.heard is not None and reading.heard <= began),
            self._selected[0] if self._selected is not None and self._selected[1] <= began else None,
        )

    def resolve(
        self,
        turn: SpokenAnswer,
        request: RequestId,
        *,
        repeat: bool,
        on_readback: Callable[[Callable[[], None]], None],
        clock: Clock,
    ) -> Result | None:
        """Only a clear answer to the same question can proceed to the hook."""
        window = turn.questions
        reading = self._readings.get(request)
        if reading is None or request not in window.presented:
            turn.used = True
            return read_back("That request is no longer available. Ask what needs your attention.", "the stale request")
        if turn.used:
            return read_back("That reply was already handled.", "the earlier reply")
        words = as_heard(turn.words)
        if not words or any(words == as_heard(r.words) for r in self._readings.values()):
            return {"error": "No new answer was heard. Leave the decision pending."}
        matches = [
            r for r, item in self._readings.items()
            if r in window.presented and f" {as_heard(item.label)} " in f" {words} "
        ]
        if (matches and matches != [request]) or (
            len(window.presented) > 1 and not matches and window.selected != request
        ):
            labels = list(dict.fromkeys(r.label for r in self._readings.values()))
            return read_back(f"Which request do you mean? {', '.join(labels)}.", "which request to answer")
        if repeat:
            turn.used = True

            def heard() -> None:
                if self._readings.get(request) is reading:
                    reading.heard = clock.now()
                    self._selected = request, reading.heard

            on_readback(heard)
            return read_back(reading.words, f"the question from {reading.label}")
        if request not in window.heard or (not matches and window.selected != request):
            return read_back(f"Ask me to repeat the question from {reading.label} first.", "the unheard question")
        if words in ("repeat", "repeat that", "say that again", "what was that", "say it again"):
            return {"error": "They asked to hear the question again. Call repeat_decision."}
        turn.used = True
        return None
