"""Latency from the release that asked for each reply, across the production observer's processor boundaries."""

import json

import pytest
from loguru import logger
from pipecat.frames.frames import BotStoppedSpeakingFrame, Frame, InterruptionFrame, TTSAudioRawFrame
from pipecat.processors.filters.identity_filter import IdentityFilter
from pipecat.processors.frame_processor import FrameProcessor

from hands.core.place import ClientCall, ReplyTo
from hands.core.playback import Own
from hands.sessions.wide import begun
from hands.virtualclock import VirtualClock
from hands.voice import turnstop
from hands.voice.clips import Clip, Synthesis
from hands.voice.conversation import ReplyText
from hands.voice.latency import LatencyObserver
from hands.voice.milestone import ClipDiscarded, ClipMilestone, ClipOpened, ClipReleased, Told, TurnUnopened
from hands.voice.phone import wire
from hands.voice.synthesis import SpeakingIn
from hands.voice.trigger import PHONE_WAKE
from hands.voice.turnstop import ClipSent, GateTurnOpened, TurnFailed, TurnOpened, TurnResolved, Words


class Observed:
    def __init__(self) -> None:
        self.input = IdentityFilter()
        self.brain = IdentityFilter()
        self.output = IdentityFilter()
        self.clock = VirtualClock()
        self.events: list[tuple[Told, ReplyTo | None]] = []
        self.observer = LatencyObserver(self.clock, self.input, self.tell, self.output)

    def tell(self, event: Told, destination: ReplyTo | None) -> None:
        self.events.append((event, destination))

    def push(self, source: FrameProcessor, *frames: Frame) -> None:
        for frame in frames:
            self.observer.pushed(source, frame)

    def release(self, clip: Clip) -> None:
        self.push(self.input, GateTurnOpened(clip=clip, turn=clip.number), ClipSent(clip=clip))

    def transcribe(self, clip: Clip) -> None:
        self.push(self.input, Words("what is waiting?", "", "", clip=clip), TurnResolved(clip=clip))

    def milestones(self) -> list[ClipMilestone]:
        return [event for event, _ in self.events if isinstance(event, ClipMilestone)]


def sentence(clip: Clip | None) -> SpeakingIn:
    return SpeakingIn(Synthesis("alba", "A reply.", begun(VirtualClock()), clip=clip, line=Own("A reply.")))


def chunk() -> TTSAudioRawFrame:
    return TTSAudioRawFrame(bytes(32), 16000, 1)


@pytest.mark.parametrize("another_device", [True, False], ids=["overlapping-calls", "two-questions-on-one-call"])
def test_late_tokens_and_played_audio_name_their_own_release(another_device: bool) -> None:
    observed = Observed()
    first = Clip(1, "phone push-to-talk", ClientCall("Mac", "A"))
    second = Clip(2, "phone push-to-talk", ClientCall("phone", "B") if another_device else first.call)
    observed.release(first)
    observed.transcribe(first)
    observed.clock.advance(2)
    observed.release(second)
    observed.transcribe(second)
    observed.clock.advance(1)
    lines: list[str] = []
    sink = logger.add(lambda message: lines.append(message.record["message"]), filter="hands.voice.latency")
    try:
        for clip in (first, second):
            token, words = ReplyText("A reply.", clip=clip), sentence(clip)
            observed.push(observed.brain, token, words, chunk())
            observed.push(observed.output, token, words, chunk(), chunk())
    finally:
        logger.remove(sink)
    expected = [
        ClipMilestone(first, "transcript"),
        ClipMilestone(second, "transcript"),
        ClipMilestone(first, "first LLM token"),
        ClipMilestone(first, "first audio"),
        ClipMilestone(second, "first LLM token"),
        ClipMilestone(second, "first audio"),
    ]
    assert observed.milestones() == expected
    assert [(event, destination) for event, destination in observed.events if isinstance(event, ClipMilestone)] == [
        (event, event.clip.reply_to) for event in expected
    ]
    assert lines == [
        f"latency: {event.milestone} {3000 if event.clip == first else 1000} ms after the clip's end"
        for event in expected[2:]
    ]
    assert json.loads(wire(expected[3])) == {"kind": "milestone", "milestone": "first audio", "clip": 1}


def test_open_release_discard_and_refused_presses_are_reported_once_at_the_owner() -> None:
    seen = Observed()
    desk, typed = Clip(3, "push-to-talk"), Clip(4, "typed")
    frames = (
        GateTurnOpened(clip=desk, turn=8),
        turnstop.ClipDiscarded(clip=desk),
        TurnResolved(clip=desk, sent=False),
        turnstop.TurnUnheard(turn=9),
        TurnOpened(clip=typed),
        ClipSent(clip=typed),
    )
    seen.push(seen.input, *frames)
    seen.push(seen.output, *frames)
    assert seen.events == [
        (ClipOpened(desk, 8), "desk"),
        (ClipDiscarded(desk), "desk"),
        (TurnUnopened(9), None),
        (ClipReleased(typed), "conversation"),
    ]


@pytest.mark.parametrize("failed", [True, False], ids=["transcriber-failed", "silence"])
def test_a_wordless_turn_finishes_at_its_own_destination_while_an_older_reply_is_still_coming(
    failed: bool,
) -> None:
    seen = Observed()
    a, b = Clip(1, "push-to-talk"), Clip(2, "phone push-to-talk", ClientCall("phone", "B"))
    seen.release(a)
    seen.release(b)
    seen.transcribe(a)
    if failed:
        seen.push(seen.input, TurnFailed(error="no transcription", reply_to=b.reply_to, clip=b))
    seen.push(seen.input, TurnResolved(clip=b))
    seen.push(seen.output, sentence(None), chunk(), sentence(a), chunk())
    assert seen.milestones() == [
        ClipMilestone(a, "transcript"),
        ClipMilestone(b, "failed" if failed else "no words"),
        ClipMilestone(a, "first audio"),
    ]


def test_a_failed_clip_in_a_turn_with_words_does_not_fail_the_reply() -> None:
    seen = Observed()
    a, b = Clip(1, "push-to-talk"), Clip(2, "push-to-talk")
    seen.release(a)
    seen.release(b)
    seen.push(seen.input, TurnFailed(error="no transcription", reply_to="desk", clip=a), TurnResolved(clip=a))
    seen.transcribe(b)
    seen.push(seen.brain, ReplyText("hello", clip=b))
    assert seen.milestones() == [ClipMilestone(b, "transcript"), ClipMilestone(b, "first LLM token")]


# A phone's wake and the press over it, both of one call.
WOKEN = Clip(1, PHONE_WAKE, ClientCall("phone", "A"))
PRESSED = Clip(2, "phone push-to-talk", WOKEN.call)


@pytest.mark.parametrize(
    ("frames", "told"),
    [
        # The press's clip was released before the wake's was resolved: the two were open together, and are told they had no
        # words once, under the last released.
        (
            (
                GateTurnOpened(clip=WOKEN, turn=1),
                ClipSent(clip=WOKEN),
                GateTurnOpened(clip=PRESSED, turn=2),
                ClipSent(clip=PRESSED),
                TurnResolved(clip=WOKEN),
                TurnResolved(clip=PRESSED),
            ),
            [ClipMilestone(PRESSED, "no words")],
        ),
        # The press's clip opened before the wake's was resolved and was released after it, as a press held longer than the
        # wake's transcription is: the two were open together, so the wake's clip, resolved while it was still the last
        # released, is not told on its own.
        (
            (
                GateTurnOpened(clip=WOKEN, turn=1),
                ClipSent(clip=WOKEN),
                GateTurnOpened(clip=PRESSED, turn=2),
                TurnResolved(clip=WOKEN),
                ClipSent(clip=PRESSED),
                TurnResolved(clip=PRESSED),
            ),
            [ClipMilestone(PRESSED, "no words")],
        ),
        # The wake's clip was resolved before the press opened its own: neither was open with the other, so each is told
        # under its own number.
        (
            (
                GateTurnOpened(clip=WOKEN, turn=1),
                ClipSent(clip=WOKEN),
                TurnResolved(clip=WOKEN),
                GateTurnOpened(clip=PRESSED, turn=2),
                ClipSent(clip=PRESSED),
                TurnResolved(clip=PRESSED),
            ),
            [ClipMilestone(WOKEN, "no words"), ClipMilestone(PRESSED, "no words")],
        ),
    ],
    ids=["both-released-first", "pressed-past-the-wakes-transcription", "one-after-the-other"],
)
def test_each_group_of_a_callers_wordless_clips_open_together_is_told_no_words_once_under_its_last_released(
    frames: tuple[Frame, ...], told: list[ClipMilestone]
) -> None:
    seen = Observed()
    seen.push(seen.input, *frames)
    assert seen.milestones() == told


def test_a_failed_reply_or_interrupted_audio_does_not_advance_the_new_question() -> None:
    seen = Observed()
    a, b = Clip(1, "push-to-talk"), Clip(2, "push-to-talk")
    for clip in (a, b):
        seen.release(clip)
        seen.transcribe(clip)
    failure = TurnFailed(error="brain failed", reply_to="desk", turn_id="old reply", clip=a)
    seen.push(seen.brain, failure)
    seen.push(seen.output, failure, sentence(a), chunk(), sentence(b), InterruptionFrame(), chunk())
    assert seen.milestones() == [
        ClipMilestone(a, "transcript"),
        ClipMilestone(b, "transcript"),
        ClipMilestone(a, "failed"),
    ]


def test_unsolicited_speech_is_timed_once_per_utterance_even_with_a_question_waiting() -> None:
    seen = Observed()
    seen.release(Clip(1, "push-to-talk"))
    lines: list[str] = []
    sink = logger.add(lambda message: lines.append(message.record["message"]), filter="hands.voice.latency")
    try:
        for _ in range(2):
            seen.push(seen.output, sentence(None), chunk(), chunk(), sentence(None), chunk(), BotStoppedSpeakingFrame())
    finally:
        logger.remove(sink)
    assert lines == ["latency: first audio, answering no user turn"] * 2
    assert seen.milestones() == []
