"""The phone listening for its wake word: what a page sends of its detector and its mode (`wake`, `mode`, `detector`) moves the
gate in the step that reads it, and every press and wake of the page's is answered once, `opened` or `unopened`, and every
clip ended once. The calls are real ones made by aiortc over loopback, as in test_phone.py; the page's messages are those the
next ticket's page will send."""

import asyncio
import json
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import cast

import pytest
from conftest import Running, events, running
from test_clipowner import Heeding, Scripted
from test_phone import LOUD, Call, calling, calls

from hands.clock import SYSTEM
from hands.sessions.payload import Rejected
from hands.sessions.wide import WideEvent
from hands.voice.callprotocol import silence_message
from hands.voice.clipowner import ClipOwner
from hands.voice.clips import Clip, Sound
from hands.voice.floorcontrol import GatedAudio, GateWritten
from hands.voice.latency import LatencyObserver
from hands.voice.milestone import ClipOpened
from hands.voice.phone import (
    DetectorAnswered,
    DetectorFailed,
    DetectorLoaded,
    DetectorWaiting,
    Ignored,
    ModeSet,
    ScreenKept,
    ScreenUnkept,
    Unreadable,
    Wake,
    parse_said,
)
from hands.voice.trigger import PHONE_WAKE
from hands.voice.wakeword import THRESHOLD

# The silence the page sends outside a turn, and the pre-roll it keeps ahead of a wake.
SILENCE = silence_message(960)
PRE_ROLL = [LOUD] * 5


def wake_message(score: object = 0.93) -> str:
    return json.dumps({"kind": "wake", "score": score})


def mode_message(mode: str) -> str:
    return json.dumps({"kind": "mode", "mode": mode})


def detector_message(state: str, why: str | None = None) -> str:
    return json.dumps(
        {"kind": "detector", "state": state, "browser": "Safari 26", **({} if why is None else {"why": why})}
    )


@pytest.mark.parametrize(
    ("said", "read"),
    [
        (wake_message(0.93), Wake(0.93)),
        (wake_message(0), Wake(0.0)),
        (wake_message(1), Wake(1.0)),
        (mode_message("wake word"), ModeSet("wake word")),
        (mode_message("off"), ModeSet("off")),
        (detector_message("loaded"), DetectorLoaded("Safari 26")),
        (
            detector_message("waiting", "hands did not answer within 60 s"),
            DetectorWaiting("Safari 26", "hands did not answer within 60 s"),
        ),
        (detector_message("answered"), DetectorAnswered("Safari 26")),
        (detector_message("failed", "out of memory"), DetectorFailed("Safari 26", "out of memory")),
        (json.dumps({"kind": "ignored", "score": 0.8}), Ignored(0.8)),
        (json.dumps({"kind": "screen", "state": "kept"}), ScreenKept()),
        (
            json.dumps({"kind": "screen", "state": "unkept", "why": "this browser has no screen wake lock"}),
            ScreenUnkept("this browser has no screen wake lock"),
        ),
    ],
)
def test_what_the_page_says_of_its_detector_and_its_listening_mode_is_read(said: str, read: object) -> None:
    assert parse_said(said, 48000) == read


@pytest.mark.parametrize("score", [-0.1, 1.5, "0.9", None, True, [0.9], float("nan"), float("inf")])
def test_a_wake_whose_score_is_no_probability_is_still_a_wake_the_page_numbered(score: object) -> None:
    # A wake the page counted is a number hands must answer, so it is read, as unreadable, and never refused outright.
    assert isinstance(parse_said(wake_message(score), 48000), Unreadable)


def test_a_wake_with_no_score_is_still_a_wake() -> None:
    assert isinstance(parse_said(json.dumps({"kind": "wake"}), 48000), Unreadable)


@pytest.mark.parametrize(
    "said",
    [
        mode_message("conversation"),
        mode_message(""),
        json.dumps({"kind": "mode"}),
        json.dumps({"kind": "detector", "browser": "Safari"}),
        json.dumps({"kind": "detector", "state": "loaded"}),
        json.dumps({"kind": "detector", "state": "dead", "browser": "x"}),
        # A detector that is waiting or has failed says why: a record with no reason would be read as one the page never gave.
        detector_message("failed"),
        detector_message("waiting"),
        json.dumps({"kind": "ignored", "score": 1.5}),
        json.dumps({"kind": "ignored"}),
        json.dumps({"kind": "screen", "state": "unkept"}),
        json.dumps({"kind": "screen", "state": "asleep"}),
        json.dumps({"kind": "hello"}),
    ],
)
def test_a_mode_a_detector_or_a_screen_hands_cannot_read_is_not_read(said: str) -> None:
    with pytest.raises(Rejected):
        parse_said(said, 48000)


@dataclass
class Heard:
    """The pipeline's input from the call, fed to a clip owner whose observer tells the page, with a listener that keeps what
    each clip opened with."""

    given: list[GateWritten | GatedAudio]
    heeding: Heeding
    run: Running


@asynccontextmanager
async def hearing(call: Call, transcriber: Scripted) -> AsyncGenerator[Heard]:
    heeding = Heeding("kept")
    owner = ClipOwner(SYSTEM, transcriber, (heeding,), call.recorded.append)
    given: list[GateWritten | GatedAudio] = []
    # [LAW:no-silent-failure] the feed runs in a task group, so a feed that fails ends the test with its error and never
    # leaves it waiting on frames that stopped coming.
    async with running([owner], [LatencyObserver(SYSTEM, owner, call.phone.tell)]) as run, asyncio.TaskGroup() as group:

        async def feed() -> None:
            while True:
                given.append(await call.received.get())
                await run.worker.queue_frame(given[-1])

        feeding = group.create_task(feed())
        try:
            yield Heard(given, heeding, run)
        finally:
            feeding.cancel()


def told(call: Call) -> list[dict[str, object]]:
    return [json.loads(cast(str, each)) for each in call.page.told]


def wakes(call: Call) -> list[WideEvent]:
    return events(call.recorded, "phone.wake")


@pytest.mark.outside
async def test_a_wake_opens_a_turn_at_the_phone_made_by_no_hand_that_starts_with_the_pre_roll_sent_before_it() -> None:
    async with calling() as call, hearing(call, Scripted([None])) as heard:
        for said in [mode_message("wake word"), SILENCE, *PRE_ROLL, SILENCE]:
            call.page.send(said)
        await call.until(lambda: call.floor_control.gate.state == "listening")
        for said in [wake_message(), LOUD, LOUD]:
            call.page.send(said)
        await call.until(lambda: len(call.page.told) == 1)
        assert told(call) == [{"kind": "opened", "press": 1, "clip": 1}]
        assert (call.floor_control.gate.state, call.floor_control.gate.opened, call.floor_control.gate.place) == (
            "down",
            PHONE_WAKE,
            "phone",
        )
        # The tones follow the moves the gate made, as the button's do: the press arms, and the turn starts.
        assert [call.phone.moves.get_nowait() for _ in range(3)] == ["listen", "arm", "start"]
        # The call's own event names the client it was, as it ends.
        await call.phone.hang_up("hung up")
        [up] = calls(call.recorded)
        # The clip was opened with what the phone sent while it listened, the pre-roll before the wake, and carries the call
        # that woke it, which its reply goes back to.
        match heard.heeding.given[0]:
            case ("opened", (Clip() as clip, Sound() as before)):
                assert (clip.number, clip.opener, clip.call) == (1, PHONE_WAKE, up.facts["client"])
                assert any(before.cancelled)
            case other:
                pytest.fail(f"the listener was not first told of an opened clip: {other}")
        [event] = wakes(call)
        assert (event.outcome, event.facts) == (
            "ok",
            {"score": 0.93, "threshold": 0.5, "while_speaking": False, "opened": True, "press": 1},
        )


@pytest.mark.outside
async def test_a_wake_while_hands_is_at_the_desk_opens_nothing_and_the_next_one_at_the_phone_does() -> None:
    async with calling() as call:
        call.page.send(mode_message("wake word"))
        await call.until(lambda: call.floor_control.gate.phone_mode == "wake word")
        # A hand at the desk takes hands there: the call is up, and hands is not at it.
        call.floor_control.move("start", "push-to-talk")
        call.floor_control.end(call.floor_control.gate.turn, "stop", "push-to-talk")
        call.page.send(wake_message())
        await call.until(lambda: len(call.page.told) == 1)
        assert told(call) == [{"kind": "unopened", "press": 1, "reason": "elsewhere", "why": "hands is at the desk"}]
        assert (call.floor_control.gate.place, call.floor_control.gate.turn_open, call.floor_control.gate.ended) == (
            "desk",
            False,
            ("sent",),
        )
        # Hands being at the desk is no mistake of the page's, for the page cannot know it.
        [refused] = wakes(call)
        assert (refused.outcome, refused.facts["opened"]) == ("ok", False)
        # The button brings hands back, and the next wake is a turn and no mistake.
        for said in ["press", "release"]:
            call.page.send(said)
        await call.until(lambda: call.floor_control.gate.place == "phone" and call.floor_control.gate.turn == 2)
        call.page.send(wake_message())
        await call.until(lambda: call.floor_control.gate.turn_open)
        assert (call.floor_control.gate.opened, [event.outcome for event in wakes(call)]) == (PHONE_WAKE, ["ok", "ok"])


@pytest.mark.outside
async def test_a_wake_at_off_or_over_an_open_turn_opens_nothing_and_is_the_pages_mistake() -> None:
    async with calling() as call:
        call.page.send(wake_message())
        await call.until(lambda: len(call.page.told) == 1)
        assert told(call) == [
            {"kind": "unopened", "press": 1, "reason": "deaf", "why": "the phone is not listening for the wake word"}
        ]
        call.page.send(mode_message("wake word"))
        call.page.send("press")
        await call.until(lambda: call.floor_control.gate.state == "down")
        call.page.send(wake_message())
        await call.until(lambda: len(wakes(call)) == 2)
        assert call.floor_control.gate.opened == "phone push-to-talk"
        assert call.floor_control.gate.ended == ()
        assert [(event.outcome, event.facts["opened"]) for event in wakes(call)] == [
            ("failed", False),
            ("failed", False),
        ]
        assert [event.error for event in wakes(call)] == [
            "the page's wake opened nothing: the phone is not listening for the wake word",
            "the page's wake opened nothing: a turn is open",
        ]


@pytest.mark.outside
async def test_a_wake_whose_score_is_unreadable_is_counted_answered_unopened_and_failed_and_the_next_press_keeps_its_number() -> (
    None
):
    async with calling() as call:
        call.page.send(mode_message("wake word"))
        call.page.send(wake_message("loud"))
        call.page.send("press")
        await call.until(lambda: call.floor_control.gate.state == "down")
        [event] = wakes(call)
        assert (event.outcome, event.facts["score"], event.facts["opened"]) == ("failed", None, False)
        assert call.phone.moves.get_nowait() == "listen"
        # The press is the page's second: it is told under that number.
        call.phone.tell(ClipOpened(Clip(1, "phone push-to-talk"), call.floor_control.gate.turn))
        await call.until(lambda: len(call.page.told) == 2)
        assert told(call)[0]["press"] == 1
        assert told(call)[1] == {"kind": "opened", "press": 2, "clip": 1}


@pytest.mark.outside
async def test_the_phone_listens_where_its_page_says_and_each_change_is_an_event_and_a_call_starts_at_off() -> None:
    async with calling() as call:
        assert call.floor_control.gate.at_phone == "off"
        for said in [
            mode_message("wake word"),
            mode_message("wake word"),
            mode_message("off"),
            mode_message("wake word"),
        ]:
            call.page.send(said)
        await call.until(lambda: len(events(call.recorded, "phone.mode_changed")) == 3)
        assert (call.floor_control.gate.state, call.floor_control.gate.at_phone) == ("listening", "wake word")
        assert [event.facts for event in events(call.recorded, "phone.mode_changed")] == [
            {"was": "off", "now": "wake word", "by": "listening mode"},
            {"was": "wake word", "now": "off", "by": "listening mode"},
            {"was": "off", "now": "wake word", "by": "listening mode"},
        ]
        # The call ending takes the listening with it, and a call that comes starts at off.
        await call.phone.hang_up("hung up")
        assert call.floor_control.gate.phone_mode == "off"


@pytest.mark.outside
async def test_the_desks_listening_mode_and_the_phones_do_not_move_each_other() -> None:
    async with calling() as call:
        # The desk at its wake word, the phone at off: the gate rests at up while hands is at the phone.
        call.floor_control.move("listen", "wake word")
        assert (call.floor_control.gate.state, call.floor_control.gate.phone_mode) == ("up", "off")
        call.page.send(mode_message("wake word"))
        await call.until(lambda: call.floor_control.gate.state == "listening")
        call.page.send(mode_message("off"))
        await call.until(lambda: call.floor_control.gate.state == "up")
        # Hands is back at the desk and the desk is listening again.
        await call.phone.hang_up("hung up")
        assert call.floor_control.gate.state == "listening"


@pytest.mark.outside
async def test_the_listening_mode_going_off_during_a_wakes_turn_sends_it_and_the_page_is_told_released() -> None:
    # [LAW:no-ambient-temporal-coupling] the clip is held in transcription until its release has been read, so what it came
    # to is told after it and never arrives with it.
    transcribing = asyncio.Event()
    async with calling() as call, hearing(call, Scripted([transcribing])):
        call.page.send(mode_message("wake word"))
        for said in [SILENCE, wake_message(), LOUD, LOUD]:
            call.page.send(said)
        await call.until(lambda: call.floor_control.gate.state == "down")
        call.page.send(mode_message("off"))
        call.page.send(SILENCE)
        await call.until(lambda: len(call.page.told) == 2)
        assert told(call) == [
            {"kind": "opened", "press": 1, "clip": 1},
            {"kind": "milestone", "milestone": "released", "clip": 1},
        ]
        assert (call.floor_control.gate.state, call.floor_control.gate.ended) == ("up", ("sent",))
        transcribing.set()
        await call.until(lambda: len(call.page.told) == 3)
        assert told(call)[2:] == [{"kind": "milestone", "milestone": "no words", "clip": 1}]


@pytest.mark.outside
async def test_a_press_over_a_wakes_turn_sends_it_and_opens_the_buttons_own_each_answered_and_ended_under_its_own_number() -> (
    None
):
    # [LAW:no-ambient-temporal-coupling] the wake's clip is held in transcription until the button's is released, as a
    # real transcription outlasts the press's next frame: the two clips are one user turn, so the page is told it had no
    # words once, under the button's number, the last released.
    transcribing = asyncio.Event()
    async with calling() as call, hearing(call, Scripted([transcribing, None])):
        call.page.send(mode_message("wake word"))
        for said in [SILENCE, wake_message(), LOUD, "press", LOUD, "release", SILENCE]:
            call.page.send(said)
        await call.until(lambda: len(call.page.told) == 4)
        assert told(call) == [
            {"kind": "opened", "press": 1, "clip": 1},
            {"kind": "milestone", "milestone": "released", "clip": 1},
            {"kind": "opened", "press": 2, "clip": 2},
            {"kind": "milestone", "milestone": "released", "clip": 2},
        ]
        assert call.floor_control.gate.ended == ("sent", "sent")
        transcribing.set()
        await call.until(lambda: len(call.page.told) == 5)
        assert told(call)[4:] == [{"kind": "milestone", "milestone": "no words", "clip": 2}]


@pytest.mark.outside
async def test_a_press_after_a_wakes_turn_was_found_wordless_opens_the_buttons_own_and_each_turn_is_told_its_no_words_under_its_own_number() -> (
    None
):
    # [LAW:no-ambient-temporal-coupling] the press's next frame is sent only once the wake's clip is resolved, so the
    # button's clip opens after: two user turns, each told it had no words under its own number.
    async with calling() as call, hearing(call, Scripted([None, None])):
        call.page.send(mode_message("wake word"))
        for said in [SILENCE, wake_message(), LOUD, "press"]:
            call.page.send(said)
        await call.until(lambda: len(call.page.told) == 3)
        assert told(call) == [
            {"kind": "opened", "press": 1, "clip": 1},
            {"kind": "milestone", "milestone": "released", "clip": 1},
            {"kind": "milestone", "milestone": "no words", "clip": 1},
        ]
        for said in [LOUD, "release", SILENCE]:
            call.page.send(said)
        await call.until(lambda: len(call.page.told) == 6)
        assert told(call)[3:] == [
            {"kind": "opened", "press": 2, "clip": 2},
            {"kind": "milestone", "milestone": "released", "clip": 2},
            {"kind": "milestone", "milestone": "no words", "clip": 2},
        ]
        assert call.floor_control.gate.ended == ("sent", "sent")


@pytest.mark.outside
async def test_a_hand_at_the_desk_taking_hands_during_a_wakes_turn_sends_it_and_the_page_is_told_released() -> None:
    # [LAW:no-ambient-temporal-coupling] the clip is held in transcription until its release has been read, as in the
    # listening-mode test above.
    transcribing = asyncio.Event()
    async with calling() as call, hearing(call, Scripted([transcribing])):
        call.page.send(mode_message("wake word"))
        for said in [SILENCE, wake_message(), LOUD, LOUD]:
            call.page.send(said)
        # The turn is open at the clip owner, which tells the page, before the hand takes it: a hand that takes it any sooner
        # takes a turn the owner has heard none of.
        await call.until(lambda: len(call.page.told) == 1)
        # The hand's move alone sends the wake's turn: no desk frame arrives after it.
        call.floor_control.move("start", "push-to-talk")
        await call.until(lambda: len(call.page.told) == 2)
        assert told(call)[1:] == [{"kind": "milestone", "milestone": "released", "clip": 1}]
        assert call.floor_control.gate.place == "desk"
        transcribing.set()
        await call.until(lambda: len(call.page.told) == 3)
        assert told(call)[2:] == [{"kind": "milestone", "milestone": "no words", "clip": 1}]


@pytest.mark.outside
async def test_the_call_ending_during_a_wakes_turn_sends_it_and_tells_the_page_nothing() -> None:
    async with calling() as call:
        call.page.send(mode_message("wake word"))
        for said in [SILENCE, wake_message(), LOUD]:
            call.page.send(said)
        await call.until(lambda: call.floor_control.gate.state == "down")
        await call.phone.hang_up("hung up")
        assert (call.floor_control.gate.place, call.floor_control.gate.ended) == ("desk", ("sent",))
        assert told(call) == []


@pytest.mark.outside
async def test_what_became_of_a_detector_is_an_event_with_the_browser_the_page_is_in_and_a_waiting_one_is_not_a_failed_one() -> (
    None
):
    async with calling() as call:
        for said in [
            detector_message("waiting", "hands did not answer within 60 s"),
            detector_message("answered"),
            detector_message("loaded"),
            detector_message("failed", "out of memory"),
        ]:
            call.page.send(said)
        await call.until(lambda: len(events(call.recorded, "phone.detector")) == 4)
        waiting, answered, loaded, failed = events(call.recorded, "phone.detector")
        assert (waiting.outcome, waiting.facts) == (
            "ok",
            {"browser": "Safari 26", "state": "waiting", "why": "hands did not answer within 60 s"},
        )
        assert (answered.outcome, answered.facts) == ("ok", {"browser": "Safari 26", "state": "answered"})
        assert (loaded.outcome, loaded.facts) == ("ok", {"browser": "Safari 26", "state": "loaded"})
        assert (failed.outcome, failed.error, failed.facts) == (
            "failed",
            "out of memory",
            {"browser": "Safari 26", "state": "failed"},
        )


@pytest.mark.outside
async def test_a_word_the_page_heard_and_opened_no_turn_for_is_an_event_with_its_score_and_so_is_the_screen_it_could_not_keep_on() -> (
    None
):
    async with calling() as call:
        for said in [
            json.dumps({"kind": "ignored", "score": 0.8}),
            json.dumps({"kind": "screen", "state": "kept"}),
            json.dumps({"kind": "screen", "state": "unkept", "why": "no lock"}),
        ]:
            call.page.send(said)
        await call.until(lambda: len(events(call.recorded, "phone.screen")) == 2)
        [ignored] = events(call.recorded, "phone.ignored")
        assert (ignored.outcome, ignored.facts) == ("ok", {"score": 0.8, "threshold": THRESHOLD})
        kept, unkept = events(call.recorded, "phone.screen")
        assert (kept.outcome, kept.facts) == ("ok", {"state": "kept"})
        assert (unkept.outcome, unkept.error, unkept.facts) == ("failed", "no lock", {"state": "unkept"})
