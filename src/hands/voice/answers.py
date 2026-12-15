"""Questions about a completed turn, whether named directly or picked from the spoken list."""

from dataclasses import dataclass

from hands.core.drilldown import drill
from hands.core.effects import Summarise, ToldByStop
from hands.core.session import SessionId
from hands.core.standing import spoken_state
from hands.core.summaries import bounded
from hands.core.summarytree import THE_TESTS
from hands.core.turn import Interruption, Ran
from hands.sessions.registry import Sessions
from hands.voice.narrator import HeldSummaries, TurnSummaries
from hands.voice.readback import spoken_name
from hands.voice.speech import MISSING_REPORTS, REPLY_SHOWN, told
from hands.voice.tool import Result


@dataclass(frozen=True)
class CompletedAnswer:
    """A single reading. A queued story and an older transcript never describe the same answer."""

    session: SessionId
    name: str
    completion: Summarise | None
    held: TurnSummaries | None

    @classmethod
    def read(cls, sessions: Sessions, summaries: HeldSummaries, session: SessionId) -> "CompletedAnswer":
        latest = sessions.completed(session)
        held = summaries.of(session)
        # [LAW:no-ambient-temporal-coupling] Identical words and prompt ids can arrive twice.
        # Only the exact decision handed to the narrator can supply its details.
        if held and held.source is not latest:
            held = None
        return cls(session, spoken_name(sessions, session), latest, held)

    @property
    def reference(self) -> Result:
        return {"answer_id": self.completion.answer_id} if self.completion else {}

    def unavailable(self, answer_id: str) -> Result | None:
        if answer_id and (not self.completion or self.completion.answer_id != answer_id):
            return {"error": f"The answer from {self.name} has changed. Ask whether to use the latest answer."}
        if self.completion:
            ending = self.completion.ending
            if isinstance(ending, ToldByStop) and ending.failure:
                return {
                    "error": f"{self.name} could not finish its answer ({ending.failure.diagnostic()}).",
                    **self.reference,
                }
        return None

    def limitation(self) -> str:
        if not self.completion:
            return ""
        if not self.held:
            return f"Hands is still reading the details of {self.name}’s last turn."
        if self.held.unread:
            return f"Hands could not read the complete record of {self.name}’s last turn."
        return ""

    def tell(self, sessions: Sessions, answer_id: str = "") -> Result:
        if error := self.unavailable(answer_id):
            return error
        live = sessions.live_session(self.session)
        if live is None:
            return {"error": f"no running session has the id {self.session!r}; take one from list_sessions"}
        if not self.completion and not self.held:
            return {
                "error": f"no turn of {self.name} has finished since hands started; read_session reads what it did before"
            }
        limit = self.limitation()
        if limit:
            closing = self.completion.closing if self.completion else None
            if not closing:
                return {"error": limit, "now": spoken_state(live), **self.reference}
            turn = f"{self.name} replied:\n{bounded(closing, REPLY_SHOWN)}\n{limit}"
        elif self.held and (self.held.summaries or self.held.unread):
            turn = ""
            if self.held.summaries:
                answer_id = self.completion.answer_id if self.completion else ""
                turn = told(self.session, self.name, self.held.summaries, "full", answer_id=answer_id)
            if self.held.unread:
                rest = "the rest of " if turn else ""
                turn = (
                    turn
                    + f"\n\n[hands] hands could not read {rest}the turn the Claude Code session {self.name} finished. Tell the user so."
                ).strip()
        else:
            turn = f"[hands] The Claude Code session {self.name} finished a turn with nothing in it hands could tell. Tell the user so."
        return {"turn": turn, "now": spoken_state(live), **self.reference}

    def expand(self, summaries: HeldSummaries, part: str, answer_id: str) -> Result:
        if error := self.unavailable(answer_id):
            return error
        if limit := self.limitation():
            return {"error": limit, **self.reference}
        held = self.held
        topic = part.strip().lower()
        gap = ""
        if held and topic == THE_TESTS.name:
            steps = tuple(step for segment in held.parts for step in segment.covers)
            if any(isinstance(step, Interruption) for step in steps):
                gap = "The turn was interrupted. "
            if any(isinstance(step, Ran) and step.failed is None for step in steps):
                gap += "A command was requested but its result is missing."
            if any(summary.missing_reports for summary in held.summaries):
                gap = f"{gap.strip()} {MISSING_REPORTS}".strip()
            if not any(segment.topic == THE_TESTS for segment in held.parts):
                reason = f"No test result was recorded for this turn in {self.name}."
                if gap:
                    reason = f"Hands found no test result in the available records for {self.name}."
                return {"error": f"{reason} {gap}".strip(), **self.reference}
        if held is None or not held.parts:
            return {
                "error": f"hands holds no finished turn of {self.name} to open; read_session and read_turn read what it did"
            }
        chosen = held.parts if not topic else tuple(segment for segment in held.parts if segment.topic.name == topic)
        if not chosen:
            named = ", ".join(dict.fromkeys(segment.topic.name for segment in held.parts))
            return {"error": f"the last turn of {self.name} has no part {part!r}; its parts are {named}"}
        depth = summaries.open(self.session, topic) + 1 if topic else 0
        drilled = drill(chosen, depth)
        return {
            "parts": [{"part": topic, "told": text} for topic, text in drilled.told],
            "deeper": drilled.deeper,
            "depth": depth,
            **({"limitation": gap.strip()} if gap else {}),
            **self.reference,
        }
