"""What the desk sees at the clip, stage, and local speaker boundaries."""

import pytest
from pipecat.frames.frames import Frame, InterruptionFrame, LLMFullResponseEndFrame, VADUserStartedSpeakingFrame
from pipecat.processors.filters.identity_filter import IdentityFilter

from hands.core.place import ClientCall
from hands.core.playback import Own, hands_says
from hands.sessions.wide import begun
from hands.virtualclock import VirtualClock
from hands.voice.clips import Clip, Synthesis, Trigger
from hands.voice.conversation import ReplyStarted
from hands.voice.miniplayer import IDLE_SECONDS, MiniPlayer
from hands.voice.pipeline import DeskActivity
from hands.voice.turnstop import ClipDiscarded, ClipSent, SpeechHeard, TurnOpened, TurnResolved, Words


class Desk:
    def __init__(self) -> None:
        self.clock = VirtualClock()
        self.player = MiniPlayer(self.clock)
        self.stt = IdentityFilter()
        self.next = IdentityFilter()
        self.output = IdentityFilter()
        self.reader = DeskActivity(self.stt, self.output, self.player)

    def send(self, *frames: Frame) -> None:
        for frame in frames:
            # [LAW:behavior-not-structure] Pipecat reports the very same frame at every boundary.
            for source in (self.stt, self.next):
                self.reader.pushed(source, frame)

    def say(self, text: str, turn_id: str | None = None, clip: Clip | None = None) -> None:
        self.player.sentence(Synthesis("alba", text, begun(self.clock), "desk", turn_id, clip, line=Own(text)))


@pytest.mark.parametrize("opener", ["push-to-talk", "wake word", "conversation mode", "follow-up window"])
def test_addressed_speech_holds_through_transcription_then_fades_even_if_no_words(opener: Trigger) -> None:
    desk = Desk()
    view = desk.player.view
    clip = Clip(1, opener)
    desk.send(VADUserStartedSpeakingFrame(), TurnOpened(clip=clip))
    assert not view()["visible"]
    desk.send(SpeechHeard(clip=clip, first=0.2))
    assert view()["visible"]
    assert view()["activity"] == "Listening"
    desk.send(ClipSent(clip=clip))
    desk.clock.advance(30)
    assert view()["visible"]
    assert view()["activity"] == "Thinking"
    desk.send(TurnResolved(clip=clip))
    assert view()["visible"]
    assert view()["activity"] == "Ready"
    desk.clock.advance(IDLE_SECONDS)
    assert not view()["visible"]
    assert view()["fade"]


def test_quick_exchange_between_reads_and_fresh_speech_during_fade() -> None:
    desk = Desk()
    view = desk.player.view
    clip = Clip(1, "push-to-talk")
    desk.send(
        TurnOpened(clip=clip),
        ClipSent(clip=clip),
        Words("What time?", "", "", clip=clip),
        TurnResolved(clip=clip),
    )
    assert view()["visible"]
    desk.say("Three.", "turn", clip)
    desk.player.quiet()
    desk.clock.advance(IDLE_SECONDS - 1)
    assert view()["visible"]
    assert view()["messages"] == [
        {"who": "You", "text": "What time?"},
        {"who": "Hands", "text": "Three."},
    ]
    desk.clock.advance(1)
    assert view()["fade"]
    new = Clip(2, "follow-up window")
    desk.send(TurnOpened(clip=new), SpeechHeard(clip=new, first=0.4))
    assert view()["visible"]
    assert not view()["fade"]
    desk.send(ClipDiscarded(clip=new), TurnResolved(clip=new, sent=False))
    desk.clock.advance(IDLE_SECONDS)
    assert view()["fade"]
    assert view()["activity"] == "Ready"


def test_non_desk_turns_and_silent_taps_neither_reveal_nor_enter_history() -> None:
    desk = Desk()
    for clip in (Clip(1, "phone wake word", ClientCall("device", "call")), Clip(2, "typed")):
        desk.send(
            TurnOpened(clip=clip),
            SpeechHeard(clip=clip, first=0.1),
            ClipSent(clip=clip),
            Words("From another client", "", "", clip=clip),
            TurnResolved(clip=clip),
        )
    tap = Clip(3, "push-to-talk")
    desk.send(TurnOpened(clip=tap), ClipDiscarded(clip=tap), TurnResolved(clip=tap, sent=False))
    assert not desk.player.view()["visible"]
    assert desk.player.view()["messages"] == []


def test_hide_during_capture_suppresses_the_transcript_and_its_whole_reply() -> None:
    desk = Desk()
    clip = Clip(1, "wake word")
    desk.send(TurnOpened(clip=clip), SpeechHeard(clip=clip, first=0.1))
    desk.player.choose("hide")
    desk.send(ClipSent(clip=clip), Words("Hello", "", "", clip=clip), TurnResolved(clip=clip))
    desk.say("Hi.", "first", clip)
    desk.say("How are you?", "first", clip)
    desk.player.quiet()
    assert not desk.player.view()["visible"]
    assert not desk.player.view()["fade"]
    desk.say("Your timer just went off.", "timer")
    assert desk.player.view()["visible"]


def test_voice_hide_outlasts_its_own_acknowledgment_and_a_new_question_can_show_again() -> None:
    desk = Desk()
    player = desk.player
    turn: str | None = "command"
    player.bind(lambda: turn is not None, lambda: turn)
    player.choose("show")
    desk.clock.advance(45)
    assert player.view()["visible"]
    assert player.view()["activity"] == "Thinking"
    player.choose("hide")
    turn = None
    desk.say("Hidden.", "command")
    assert not player.view()["visible"]
    player.quiet()
    assert player.view()["activity"] == "Ready"
    assert not player.view()["visible"]
    player.opened(2)
    player.heard(2)
    assert player.view()["visible"]


def test_background_work_cannot_bring_back_a_faded_player() -> None:
    desk = Desk()
    desk.player.choose("show")
    desk.clock.advance(IDLE_SECONDS)
    assert desk.player.view()["fade"]
    desk.player.bind(lambda: True, lambda: None)
    assert not desk.player.view()["visible"]
    desk.player.choose("auto")
    assert not desk.player.view()["visible"]


def test_slow_synthesis_holds_until_audio_takes_over_or_a_barge_in_cancels_the_reply() -> None:
    desk = Desk()
    player = desk.player
    player.choose("show")
    desk.reader.pushed(desk.output, ReplyStarted(reply_to="desk", turn_id="slow"))
    desk.clock.advance(45)
    assert player.view()["activity"] == "Thinking"
    assert player.view()["visible"]
    desk.say("Almost there.", "slow")
    desk.reader.pushed(desk.output, LLMFullResponseEndFrame())
    assert player.view()["activity"] == "Speaking"
    player.quiet()
    desk.reader.pushed(desk.output, ReplyStarted(reply_to="desk", turn_id="cut"))
    desk.reader.pushed(desk.output, InterruptionFrame())
    desk.clock.advance(IDLE_SECONDS)
    assert player.view()["activity"] == "Ready"
    assert player.view()["fade"]
    desk.reader.pushed(desk.output, ReplyStarted(reply_to=ClientCall("phone", "call"), turn_id="call"))
    assert not player.view()["visible"]
    assert player.view()["activity"] == "Ready"


def test_hands_speaks_first_holds_through_the_last_sentence_and_can_be_hidden_mid_reply() -> None:
    desk = Desk()
    desk.say("First.", "turn")
    desk.clock.advance(60)
    assert desk.player.view()["visible"]
    assert desk.player.view()["activity"] == "Speaking"
    desk.player.choose("hide")
    desk.say("Second.", "turn")
    assert not desk.player.view()["visible"]
    desk.player.quiet()
    desk.say("Next.", "next")
    desk.clock.advance(60)
    desk.player.quiet()
    assert desk.player.view()["visible"]
    desk.clock.advance(IDLE_SECONDS)
    assert desk.player.view()["fade"]


def test_screen_notice_is_quiet_but_spoken_announcement_summons_the_player() -> None:
    desk = Desk()
    desk.player.notice("No microphone")
    assert not desk.player.view()["visible"]
    line = hands_says("Desktop build passed.")
    desk.player.sentence(Synthesis("alba", line.text, begun(desk.clock), line=line))
    desk.player.quiet()
    assert desk.player.view()["visible"]
    assert desk.player.view()["messages"] == [
        {"who": "Notice", "text": "No microphone"},
        {"who": "Notice", "text": line.text},
    ]
    for number in range(100):
        desk.player.notice(str(number))
    assert len(desk.player.view()["messages"]) < 100
    assert desk.player.view()["messages"][-1]["text"] == "99"


def test_size_is_independent_of_stay_auto_show_and_hide() -> None:
    desk = Desk()
    player = desk.player
    player.choose("dot")
    assert not player.view()["visible"]
    player.choose("stay")
    player.choose("large")
    desk.clock.advance(3600)
    assert player.view()["size"] == "large"
    assert player.view()["visible"]
    assert player.view()["pinned"]
    player.choose("auto")
    assert player.view()["visible"]
    assert not player.view()["pinned"]
    desk.clock.advance(IDLE_SECONDS)
    assert player.view()["fade"]
    player.choose("show")
    assert player.view()["visible"]
    assert not player.view()["pinned"]
    player.choose("stay")
    player.choose("hide")
    player.choose("medium")
    assert not player.view()["visible"]
    assert not player.view()["pinned"]
    assert not player.view()["fade"]


def test_reading_holds_auto_without_changing_the_size_or_pinning() -> None:
    clock = VirtualClock()
    player = MiniPlayer(clock)
    player.choose("dot")
    player.choose("conversation")
    assert player.view()["visible"]
    assert player.view()["panel"] == "conversation"
    player.choose("notices")
    clock.advance(3600)
    assert player.view()["visible"]
    assert not player.view()["pinned"]
    assert player.view()["panel"] == "notices"
    player.choose("sessions")
    clock.advance(3600)
    player.choose("collapse")
    clock.advance(IDLE_SECONDS - 1)
    assert player.view()["visible"]
    assert player.view()["panel"] is None
    assert player.view()["size"] == "dot"
    clock.advance(1)
    assert player.view()["fade"]


def test_hide_and_resize_dismiss_panels_and_only_hide_unpins() -> None:
    player = MiniPlayer(VirtualClock())
    player.choose("stay")
    player.choose("sessions")
    player.choose("medium")
    assert player.view()["pinned"]
    assert player.view()["panel"] is None
    player.choose("conversation")
    player.choose("hide")
    assert not player.view()["visible"]
    player.heard(1)
    assert player.view()["visible"]
    assert not player.view()["pinned"]
    assert player.view()["size"] == "medium"
    assert player.view()["panel"] is None
