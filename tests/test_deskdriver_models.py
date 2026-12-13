"""The desk's end-of-turn detection on the real models; test_deskdriver.py drives the desk on a scripted turn detector."""

from typing import override

import caches
import pytest
from conftest import model_facts
from echoes import OPENING, double_talk_onset, replayed, take
from pipecat.audio.vad.vad_analyzer import VADState
from speech import silence, spoken
from test_deskdriver import Rig, stopped

from hands.sessions.wide import WideEvent
from hands.virtualclock import VirtualClock
from hands.voice.deskdriver import MAX_JUDGED_SILENCE_SECS, STOP_SECS, loaded
from hands.voice.dtln import pretrained
from hands.voice.hubmodels import SMART_TURN

pytestmark = [pytest.mark.outside, pytest.mark.loads(caches.SMART_TURN)]


class _Ticking(VirtualClock):
    """A clock that passes a tenth of a second at every read, so what is timed between two reads is never zero, and no real
    second is waited."""

    @override
    def now(self) -> float:
        self.at += 0.1
        return self.at


async def test_loading_the_models_is_its_own_unit_of_work() -> None:
    events: list[WideEvent] = []
    async with loaded(_Ticking(), 16000, events.append, "desk.loaded") as turn_detector:
        assert await turn_detector.detect(bytes(1024)) == VADState.QUIET
    [loaded_event] = events
    facts = model_facts(loaded_event)
    # Smart Turn's warm-up took some time on the clock it was given, and how much is on the load.
    warmup = facts.pop("smart_turn_warmup_secs")
    assert isinstance(warmup, float)
    assert warmup > 0
    assert (loaded_event.event, loaded_event.outcome, facts) == (
        "desk.loaded",
        "ok",
        {
            "smart_turn": SMART_TURN.repo,
            "smart_turn_revision": SMART_TURN.revision,
            "vad_stop_secs": STOP_SECS,
            "smart_turn_max_judged_silence_secs": MAX_JUDGED_SILENCE_SECS,
        },
    )


@pytest.mark.parametrize(
    ("said", "complete"), [("create a ticket to read session history.", True), ("can you tell me about the", False)]
)
async def test_smart_turn_judges_a_finished_sentence_complete_and_one_broken_off_not(said: str, complete: bool) -> None:
    # As the trigger gives it: the speech as speech, then the silence the detector ends it at, then the question.
    audio = spoken(said)
    async with loaded(VirtualClock(), 16000, lambda event: None, "desk.loaded") as models:
        for at in range(0, len(audio), 640):
            models.heard(audio[at : at + 640], True)
        models.heard(silence(STOP_SECS), False)
        assert (await models.judge()).complete is complete


async def test_a_pause_between_words_is_inside_the_turn_heard_by_the_real_models() -> None:
    rig = Rig(verdicts=[])
    # Two phrases with a breath between them, then silence past Smart Turn's own stop: one turn, whatever it judges.
    audio = spoken("create a ticket") + silence(0.4) + spoken("to read session history") + silence(4.0)
    async with loaded(rig.clock, 16000, rig.events.append, "desk.loaded") as models:
        driving = rig.start(models)
        await rig.choose("conversation")
        await rig.hear(*(audio[at : at + 640] for at in range(0, len(audio), 640)))
        # Turning conversation mode off is heard after every buffer, so conversation mode ends once all of it is heard.
        await rig.drained()
        await rig.choose("off")
        await rig.until(lambda: "deafen" in rig.made)
        await stopped(driving)
    assert rig.made == ["listen", "arm", "start", "stop", "deafen"]
    # The turn ended on its own, by a verdict or by the silence after it, not by the listening mode going off.
    desk = next(
        event for event in rig.events if event.event == "desk" and event.facts["listening_mode"] == "conversation"
    )
    verdicts = [event.facts["complete"] for event in rig.events if event.event == "desk.judged"]
    assert verdicts.count(True) + desk.counts["ended_on_silence"] == 1


async def test_hands_alone_at_the_desk_through_the_canceller_arms_no_turn_though_its_opening_is_heard_uncancelled() -> (
    None
):
    # A canceller's first reply at the desk's speaker, up to where a person cuts into the next: heard as captured until
    # the canceller reads its echo path (hands.voice.echo.EchoPath), 0.28 s in, longer than after a pause, too short a
    # stretch of hands for Silero to start on. Heard all as captured, it arms a turn.
    heard = replayed(pretrained().stages(), *take(OPENING)).cancelled[: 2 * int(double_talk_onset(OPENING) * 16000)]
    rig = Rig(verdicts=[])
    async with loaded(rig.clock, 16000, rig.events.append, "desk.loaded") as models:
        driving = rig.start(models)
        await rig.choose("conversation")
        await rig.hear(*(heard[at : at + 640] for at in range(0, len(heard), 640)))
        await rig.drained()
        await rig.choose("off")
        await rig.until(lambda: "deafen" in rig.made)
        await stopped(driving)
    assert rig.made == ["listen", "deafen"]
