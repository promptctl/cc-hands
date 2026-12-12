"""What the latency observer logs, and how often: one line per utterance, not one per processor it crosses."""

import pytest
from loguru import logger
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    ErrorFrame,
    Frame,
    LLMTextFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.observers.base_observer import FramePushed
from pipecat.processors.filters.identity_filter import IdentityFilter

from hands.virtualclock import VirtualClock
from hands.voice.clips import Clip
from hands.voice.latency import LatencyObserver
from hands.voice.milestone import ClipDiscarded as Discarded
from hands.voice.milestone import ClipOpened, ClipReleased, Told, TurnUnopened
from hands.voice.turnstop import ClipDiscarded, ClipSent, GateTurnOpened, TurnOpened, TurnResolved, TurnUnheard, Words

# The clip owner, and the boundary after it: a frame is pushed first by the processor that made it, and every push of
# it after that is the same frame crossing the next boundary.
CLIPS, BETWEEN = IdentityFilter(), IdentityFilter()


async def observed(*frames: Frame) -> tuple[list[str], list[Told]]:
    """The lines the observer writes as those frames cross it, and what it tells, each in order."""
    lines: list[str] = []
    milestones: list[Told] = []
    sink = logger.add(lambda message: lines.append(message.record["message"]), level="INFO", filter="hands")
    observer = LatencyObserver(VirtualClock(), CLIPS, lambda milestone, _destination: milestones.append(milestone))
    pushed: set[int] = set()
    try:
        for frame in frames:
            source = BETWEEN if frame.id in pushed else CLIPS
            pushed.add(frame.id)
            await observer.on_push_frame(
                FramePushed(source=source, destination=None, frame=frame, direction=None, timestamp=0)
            )
    finally:
        logger.remove(sink)
    return lines, milestones


async def logged(*frames: Frame) -> list[str]:
    lines, _ = await observed(*frames)
    return lines


def clip(number: int) -> Clip:
    return Clip(number, "push-to-talk")


def opened(number: int) -> GateTurnOpened:
    return GateTurnOpened(clip=clip(number), turn=number - 1)


def sent(number: int) -> ClipSent:
    return ClipSent(clip=clip(number))


def resolved(number: int) -> TurnResolved:
    return TurnResolved(clip=clip(number))


def by_push_to_talk(number: int) -> list[Told]:
    """What is told of a push-to-talk clip as it opens and as it is sent."""
    return [ClipOpened(clip(number), number - 1), ClipReleased(clip(number))]


async def told(*frames: Frame) -> list[Told]:
    _, milestones = await observed(*frames)
    return milestones


async def test_an_answered_turn_is_told_milestone_by_milestone_each_once_however_often_its_frames_cross() -> None:
    opening, release = opened(1), sent(1)
    transcript = Words(text="hello", user_id="u", timestamp="t")
    token = LLMTextFrame("Hi")
    speaking = BotStartedSpeakingFrame()
    ended = UserStoppedSpeakingFrame()
    milestones = await told(
        opening,
        opening,
        release,
        release,
        transcript,
        transcript,
        resolved(1),
        ended,
        ended,
        token,
        token,
        speaking,
        speaking,
    )
    assert milestones == [*by_push_to_talk(1), "transcript", "first LLM token", "first audio"]


async def test_a_release_still_crossing_boundaries_as_the_next_clip_opens_is_one_release() -> None:
    """A move between places sends the clip open and opens the next in one step, so the first clip's release is still
    being pushed after the next clip's opening."""
    release = sent(1)
    assert await told(opened(1), release, opened(2), release) == [*by_push_to_talk(1), ClipOpened(clip(2), 1)]


async def test_a_release_names_the_clip_it_sent() -> None:
    phone = Clip(1, "phone push-to-talk")
    assert await told(GateTurnOpened(clip=phone, turn=4), ClipSent(clip=phone)) == [
        ClipOpened(phone, 4),
        ClipReleased(phone),
    ]


async def test_words_typed_open_no_turn_of_the_gate_and_are_told_only_as_released() -> None:
    typed = Clip(1, "typed")
    assert await told(TurnOpened(clip=typed), ClipSent(clip=typed)) == [ClipReleased(typed)]


def discarded(number: int) -> ClipDiscarded:
    return ClipDiscarded(clip=clip(number))


async def test_a_clip_thrown_away_is_told_once_as_discarded_naming_it_and_never_as_released() -> None:
    thrown = discarded(1)
    assert await told(opened(1), thrown, thrown, resolved(1), UserStoppedSpeakingFrame()) == [
        ClipOpened(clip(1), 0),
        Discarded(clip(1)),
    ]


async def test_a_turn_the_clip_owner_never_heard_open_is_told_once_as_unopened_and_opens_no_window() -> None:
    unheard = TurnUnheard(turn=4)
    assert await told(unheard, unheard, BotStartedSpeakingFrame()) == [TurnUnopened(4)]
    assert await logged(unheard, BotStartedSpeakingFrame()) == ["latency: first audio, answering no user turn"]


async def test_a_turn_with_no_words_in_it_is_told_and_what_hands_says_next_is_no_answer_to_it() -> None:
    """Nothing is sent to the model for it, so the page would wait on a reply that is not coming; and left open, its
    window would time the next announcement as that reply."""
    ended = UserStoppedSpeakingFrame()
    lines, milestones = await observed(opened(1), sent(1), resolved(1), ended, ended, BotStartedSpeakingFrame())
    assert milestones == [*by_push_to_talk(1), "no words"]
    assert lines[-1] == "latency: first audio, answering no user turn"


@pytest.mark.parametrize(("barged_in", "answered"), [(False, True), (True, False)])
async def test_a_wordless_turn_that_took_nothing_over_leaves_the_reply_on_its_way_timed_from_its_own_release(
    barged_in: bool, answered: bool
) -> None:
    """A turn the voice opened that heard no words cut nothing off, so the reply still coming answers the turn before;
    one that took over cut that reply off, so what hands says next answers nothing."""
    asked: list[Frame] = [
        opened(1),
        UserStartedSpeakingFrame(),
        sent(1),
        Words(text="hello", user_id="u", timestamp="t"),
        resolved(1),
        UserStoppedSpeakingFrame(),
    ]
    noise: list[Frame] = [
        opened(2),
        *([UserStartedSpeakingFrame()] if barged_in else []),
        sent(2),
        resolved(2),
        UserStoppedSpeakingFrame(),
    ]
    lines, milestones = await observed(*asked, *noise, LLMTextFrame("Hi"), BotStartedSpeakingFrame())
    assert milestones == [
        *by_push_to_talk(1),
        "transcript",
        *by_push_to_talk(2),
        "no words",
        *(["first LLM token", "first audio"] if answered else []),
    ]
    assert (lines[-1] == "latency: first audio, answering no user turn") is not answered


async def test_the_last_turns_barge_in_still_crossing_boundaries_takes_nothing_over_for_the_next() -> None:
    """Every frame is pushed once per boundary it crosses, so the last turn's cut is still being pushed after its stop
    began the next turn: it is the last turn's, numbered ahead of that stop."""
    cut = UserStartedSpeakingFrame()
    asked: list[Frame] = [
        opened(1),
        cut,
        sent(1),
        Words(text="hello", user_id="u", timestamp="t"),
        resolved(1),
        UserStoppedSpeakingFrame(),
        cut,
    ]
    noise: list[Frame] = [opened(2), sent(2), resolved(2), UserStoppedSpeakingFrame()]
    milestones = await told(*asked, *noise, LLMTextFrame("Hi"), BotStartedSpeakingFrame())
    assert milestones == [
        *by_push_to_talk(1),
        "transcript",
        *by_push_to_talk(2),
        "no words",
        "first LLM token",
        "first audio",
    ]


async def test_a_reply_that_finished_while_a_wordless_turn_was_open_is_not_given_back_its_window() -> None:
    """Its audio played out while the user's turn held another window, so it closed as any answered window does: what
    hands says next answers nothing."""
    asked: list[Frame] = [
        opened(1),
        UserStartedSpeakingFrame(),
        sent(1),
        Words(text="hello", user_id="u", timestamp="t"),
        resolved(1),
        UserStoppedSpeakingFrame(),
    ]
    noise: list[Frame] = [opened(2), sent(2), BotStoppedSpeakingFrame(), resolved(2), UserStoppedSpeakingFrame()]
    lines, milestones = await observed(
        *asked, LLMTextFrame("Hi"), BotStartedSpeakingFrame(), *noise, BotStartedSpeakingFrame()
    )
    assert milestones == [
        *by_push_to_talk(1),
        "transcript",
        "first LLM token",
        "first audio",
        *by_push_to_talk(2),
        "no words",
    ]
    assert lines[-1] == "latency: first audio, answering no user turn"


async def test_another_clip_done_with_says_nothing_of_the_clip_still_being_transcribed() -> None:
    """A wake that asked nothing thrown away while the clip before it is with Whisper is done with at once; the earlier
    clip's words are still to come."""
    milestones = await told(
        opened(1),
        sent(1),
        opened(2),
        discarded(2),
        resolved(2),
        Words(text="hello", user_id="u", timestamp="t"),
        resolved(1),
        UserStoppedSpeakingFrame(),
    )
    assert milestones == [*by_push_to_talk(1), ClipOpened(clip(2), 1), Discarded(clip(2)), "transcript"]


async def test_a_clip_with_no_words_in_a_turn_that_has_some_is_still_answered_and_timed_from_its_release() -> None:
    """A press while Whisper is on the clip before joins that clip's turn. Its own silence sends nothing more, but the
    turn is sent with the earlier clip's words, and the reply is the answer to the release the user made last."""
    lines, milestones = await observed(
        opened(1),
        sent(1),
        opened(2),
        Words(text="hello", user_id="u", timestamp="t"),
        resolved(1),
        sent(2),
        resolved(2),
        UserStoppedSpeakingFrame(),
        LLMTextFrame("Hi"),
        BotStartedSpeakingFrame(),
    )
    assert milestones == [
        *by_push_to_talk(1),
        ClipOpened(clip(2), 1),
        "transcript",
        ClipReleased(clip(2)),
        "first LLM token",
        "first audio",
    ]
    assert lines[-1].startswith("latency: first audio")
    assert "after the clip's end" in lines[-1]


async def test_a_clip_thrown_away_after_a_turn_was_sent_says_nothing_of_the_reply_still_awaited() -> None:
    """The turn the thrown-away clip opened ends with no words, and it released nothing: the window still open is the
    turn's before it."""
    lines, milestones = await observed(
        opened(1),
        sent(1),
        Words(text="hello", user_id="u", timestamp="t"),
        resolved(1),
        UserStoppedSpeakingFrame(),
        opened(2),
        discarded(2),
        resolved(2),
        UserStoppedSpeakingFrame(),
        BotStartedSpeakingFrame(),
    )
    assert milestones == [*by_push_to_talk(1), "transcript", ClipOpened(clip(2), 1), Discarded(clip(2)), "first audio"]
    assert "after the clip's end" in lines[-1]


async def test_a_stage_failing_while_a_release_waits_is_told_as_failed_and_never_as_no_words() -> None:
    """Whisper pushes its error and then says it is done with the clip, so the turn ends with no words in it: the page
    and the log would both say the user said nothing. What hands says next is the failure, and no answer."""
    error = ErrorFrame("Whisper could not transcribe clip 1")
    lines, milestones = await observed(
        opened(1), sent(1), error, error, resolved(1), UserStoppedSpeakingFrame(), BotStartedSpeakingFrame()
    )
    assert milestones == [*by_push_to_talk(1), "failed"]
    assert lines[-1] == "latency: first audio, answering no user turn"


async def test_a_clip_whisper_failed_on_in_a_turn_that_has_words_fails_nothing_and_the_reply_is_timed() -> None:
    """The turn is sent with the other clip's words and answered. The error's frame is still crossing boundaries
    upstream after the turn has ended, and is the same failure it was."""
    error = ErrorFrame("Whisper could not transcribe clip 1")
    lines, milestones = await observed(
        opened(1),
        sent(1),
        opened(2),
        sent(2),
        error,
        resolved(1),
        Words(text="hello", user_id="u", timestamp="t"),
        resolved(2),
        UserStoppedSpeakingFrame(),
        error,
        LLMTextFrame("Hi"),
        BotStartedSpeakingFrame(),
    )
    assert milestones == [*by_push_to_talk(1), *by_push_to_talk(2), "transcript", "first LLM token", "first audio"]
    assert "after the clip's end" in lines[-1]


async def test_an_error_with_no_release_waiting_says_nothing_of_the_next_turn() -> None:
    """A narration nobody asked for failing is no failure of the clip opened after it."""
    milestones = await told(ErrorFrame("no voice"), opened(1), sent(1), resolved(1), UserStoppedSpeakingFrame())
    assert milestones == [*by_push_to_talk(1), "no words"]


async def test_the_model_failing_after_the_words_were_heard_is_told_as_failed() -> None:
    milestones = await told(
        opened(1),
        sent(1),
        Words(text="hello", user_id="u", timestamp="t"),
        resolved(1),
        UserStoppedSpeakingFrame(),
        ErrorFrame("LLM completion timeout"),
    )
    assert milestones == [*by_push_to_talk(1), "transcript", "failed"]


async def test_one_utterance_nobody_asked_for_is_one_line_however_often_it_is_announced() -> None:
    """A turn's summary was measured raising four started-speaking frames between one start and one stop, and
    four identical lines read as four utterances."""
    speaking = BotStartedSpeakingFrame()
    assert await logged(speaking, speaking, speaking, speaking) == ["latency: first audio, answering no user turn"]


async def test_the_next_utterance_is_its_own_line_once_the_speaker_has_stopped() -> None:
    lines = await logged(
        BotStartedSpeakingFrame(), BotStartedSpeakingFrame(), BotStoppedSpeakingFrame(), BotStartedSpeakingFrame()
    )
    assert lines == ["latency: first audio, answering no user turn"] * 2


async def test_speech_that_answers_a_user_turn_is_measured_from_the_release_instead() -> None:
    lines = await logged(
        opened(1),
        sent(1),
        Words(text="hello", user_id="u", timestamp="t"),
        BotStartedSpeakingFrame(),
    )
    assert [line.split(" ")[1] for line in lines] == ["transcript", "first"]
    assert all("after the clip's end" in line for line in lines)


@pytest.mark.parametrize("frame", [BotStartedSpeakingFrame(), Words(text="x", user_id="u", timestamp="t")])
async def test_nothing_is_measured_from_a_release_that_never_happened(frame: Frame) -> None:
    """A transcript with no user turn open has no release to be late from, so it is not reported as instant."""
    assert all("after the clip's end" not in line for line in await logged(frame))


async def test_a_clip_thrown_away_is_no_release_to_measure_a_narration_from() -> None:
    lines = await logged(opened(1), discarded(1), BotStartedSpeakingFrame())
    assert lines == ["latency: first audio, answering no user turn"]


async def test_a_narration_after_a_user_turn_is_still_measured_as_answering_nobody() -> None:
    """The turn a user opened has to close when the audio it was waiting for finishes. Left open, the first user
    turn of a session stays open for the rest of it, every later narration finds `first audio` already marked,
    and the line this observer exists for is written nowhere — while the numbers in docs/architecture.md come
    from exactly that line."""
    lines = await logged(
        opened(1),
        sent(1),
        Words(text="hello", user_id="u", timestamp="t"),
        BotStartedSpeakingFrame(),
        BotStoppedSpeakingFrame(),
        BotStartedSpeakingFrame(),
        BotStoppedSpeakingFrame(),
        BotStartedSpeakingFrame(),
    )
    assert lines[-2:] == ["latency: first audio, answering no user turn"] * 2


async def test_a_barge_in_keeps_the_turn_it_opened_while_the_speaker_is_stopping() -> None:
    """The user interrupting releases push-to-talk before the speaker's stop arrives, and the window that release
    opened is waiting for its own first audio — so the stop belonging to the utterance being cut off leaves it
    open, and the next turn is still measured."""
    lines = await logged(
        opened(1),
        sent(1),
        Words(text="first", user_id="u", timestamp="t"),
        BotStartedSpeakingFrame(),
        opened(2),
        BotStoppedSpeakingFrame(),
        sent(2),
        Words(text="second", user_id="u", timestamp="t"),
    )
    assert lines[-1].startswith("latency: transcript")
    assert "after the clip's end" in lines[-1]


async def test_a_barge_in_over_a_still_pushing_utterance_keeps_its_own_measurement() -> None:
    """One utterance raises several started-speaking frames. A user barging in between two of them has a window
    opened by their release that those trailing frames would otherwise mark `first audio` on — before any reply
    exists — and the stop ending the cut-off utterance would then close the window and drop the reply's
    transcript, first token and first audio together. What marks first audio is the speaker going from silent to
    sounding, and a trailing push of an utterance already sounding starts nothing."""
    lines = await logged(
        BotStartedSpeakingFrame(),
        opened(1),
        BotStartedSpeakingFrame(),
        BotStoppedSpeakingFrame(),
        sent(1),
        Words(text="wait", user_id="u", timestamp="t"),
        BotStartedSpeakingFrame(),
    )
    assert [line.split(" ")[1] for line in lines] == ["first", "transcript", "first"]
    assert all("after the clip's end" in line for line in lines[1:])


async def test_an_announcement_that_starts_while_push_to_talk_is_held_is_still_said() -> None:
    """The larger half of what this daemon says starts whenever a session stops, including mid-press, and its
    own time is what a Stop's audit line is subtracted from. A turn opened at the press and waiting for a
    release used to swallow that announcement: it was logged nowhere, and the trailing push of the very same
    utterance then marked `first audio` on the release when it came, destroying the reply's measurement."""
    lines = await logged(
        opened(1),
        BotStartedSpeakingFrame(),
        sent(1),
        BotStartedSpeakingFrame(),
        BotStoppedSpeakingFrame(),
        Words(text="held", user_id="u", timestamp="t"),
        BotStartedSpeakingFrame(),
    )
    assert lines[0] == "latency: first audio, answering no user turn"
    # The reply's own audio is what `first audio` measures, never the announcement still playing at the release.
    assert [line.split(" ")[1] for line in lines[1:]] == ["transcript", "first"]
    assert all("after the clip's end" in line for line in lines[1:])


async def test_one_release_is_one_window_however_often_it_crosses_a_boundary() -> None:
    """The release is pushed once per processor boundary, as every other frame here is. A window opened on each push
    would throw away the milestones the first push's window took and restart the measurement from a later zero — so a
    milestone landing between two pushes is said twice, the second time timed from a moment the user had already
    finished speaking at."""
    release = sent(1)
    transcript = Words(text="once", user_id="u", timestamp="t")
    lines = await logged(opened(1), release, transcript, release, transcript, BotStartedSpeakingFrame())
    assert [line.split(" ")[1] for line in lines] == ["transcript", "first"]
