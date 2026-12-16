"""The desk: push-to-talk opens turns in every listening mode, triple taps set the mode, and the voice opens turns in two."""

from collections.abc import Sequence
from typing import Literal

import pytest

from hands.core.playback import Asked
from hands.voice.clips import Trigger
from hands.voice.cues import mode_cue
from hands.voice.desk import (
    FOLLOW_UP_WINDOW_SECONDS,
    Act,
    ByHand,
    ByVoice,
    Chosen,
    Closer,
    Desk,
    Event,
    FollowUp,
    FollowUpWindow,
    FollowUpWindowClosed,
    FollowUpWindowOpened,
    FollowUpWindowOver,
    InputChanged,
    InWindow,
    Loaded,
    Made,
    ModeChanged,
    ModelReset,
    ModelsLoaded,
    NoFollowUpWindow,
    Phase,
    Resting,
    Starting,
    Unopened,
    Woke,
    Woken,
    model_reset,
    step,
)
from hands.voice.handsvoice import DeskQuiet, HandsStartedSpeaking, HandsStoppedSpeaking
from hands.voice.listening import ListeningMode
from hands.voice.pushtotalk import (
    CommandPressed,
    CommandReleased,
    LongPressed,
    OtherInput,
    Pressed,
    Released,
    TapInterrupted,
    Typing,
)
from hands.voice.voiceturn import (
    NO_INPUT_SECONDS,
    Judging,
    MaxSpeechTimeout,
    NoInputTimeout,
    Speaking,
    SpeechStarted,
    SpeechStarting,
    SpeechStopped,
    TurnEnded,
    TurnId,
    Waiting,
    deadlines,
)

T1, T2 = TurnId(1), TurnId(2)
# What hands' last words put to the user, which a window opens for.
ASKED = Asked("Should I push?")
# The desk once the models it hears with are loaded, as every test but the load's starts.
LOADED = Desk(Loaded(Resting("off")))


def run(events: Sequence[Event], desk: Desk = LOADED) -> tuple[Desk, list[Act]]:
    made: list[Act] = []
    for event in events:
        desk, acts = step(desk, event)
        made.extend(acts)
    return desk, made


def at(mode: ListeningMode) -> Desk:
    return run([Chosen(mode, "tool")])[0]


def held(t: float) -> list[Event]:
    return [Pressed(t), LongPressed(t), Released()]


def taps(t: float, command: bool = False) -> list[Event]:
    return [
        e
        for i in range(3)
        for e in ([CommandPressed(t + i / 10), CommandReleased(t + i / 10 + 0.05)] if command else [Pressed(t + i / 10), Released()])
    ]


KEY_TURN = [Made("arm", "push-to-talk"), Made("start", "push-to-talk"), Made("stop", "push-to-talk")]
TAP_SHIFT = [Made("arm", "push-to-talk"), Made("disarm", "push-to-talk")] * 2 + [Made("arm", "push-to-talk")]


def moves(acts: list[Act]) -> list[Act]:
    return [act for act in acts if isinstance(act, Made)]


def test_the_desk_starts_off_and_deaf_and_push_to_talk_talks() -> None:
    assert Desk.starting("off").mode == "off"
    assert run(held(1.0), Desk.starting("off"))[1] == KEY_TURN


def test_a_mode_chosen_while_the_models_load_is_listened_in_once_they_are_and_not_before() -> None:
    loading, made = run(held(1.0), Desk.starting("conversation"))
    # Nothing hears the room yet: the desk's listening is off, holding the mode chosen, and only push-to-talk moves the gate.
    assert (loading.mode, loading.chosen, made) == ("off", "conversation", KEY_TURN)
    loaded, made = run([ModelsLoaded()], loading)
    assert (loaded.mode, made) == (
        "conversation",
        [Made("listen", "conversation mode"), ModeChanged("off", "conversation", "start")],
    )
    # The models load once a run: told so again, the desk was stepped wrongly, and says so.
    with pytest.raises(RuntimeError, match="already were"):
        run([ModelsLoaded()], loaded)


def test_the_last_mode_chosen_while_the_models_load_is_the_one_listened_in_and_said_by_its_chooser() -> None:
    # Right Shift's triple tap from the conversation mode the start chose is off, and the tool then chose the wake word.
    loading, made = run([*taps(1.0), Chosen("wake word", "tool")], Desk.starting("conversation"))
    assert (loading.mode, loading.chosen, made) == ("off", "wake word", [*TAP_SHIFT, Made("disarm", "push-to-talk")])
    assert run([ModelsLoaded()], loading)[1] == [Made("listen", "wake word"), ModeChanged("off", "wake word", "tool")]
    # Loaded at off, as chosen, there is nothing to listen for and no change to say.
    assert run([*taps(1.0), ModelsLoaded()], Desk.starting("conversation"))[1] == [
        *TAP_SHIFT,
        Made("disarm", "push-to-talk"),
    ]


@pytest.mark.parametrize("mode", ["off", "wake word", "conversation"])
def test_push_to_talk_opens_a_turn_in_every_listening_mode(mode: ListeningMode) -> None:
    desk, made = run(held(1.0), at(mode))
    assert made == KEY_TURN
    assert desk.mode == mode


@pytest.mark.parametrize(
    ("start", "events", "mode", "made"),
    [
        # Right Command's triple tap toggles the wake word, from off and back.
        (
            "off",
            taps(1.0, command=True),
            "wake word",
            [Made("listen", "wake word"), ModeChanged("off", "wake word", "tap")],
        ),
        (
            "wake word",
            taps(1.0, command=True),
            "off",
            [ModeChanged("wake word", "off", "tap"), Made("deafen", "wake word")],
        ),
        # Right Shift's toggles conversation mode as its third press is let go, known then not to mean talk.
        (
            "off",
            taps(1.0),
            "conversation",
            [
                *TAP_SHIFT,
                Made("listen", "conversation mode"),
                Made("disarm", "push-to-talk"),
                ModeChanged("off", "conversation", "tap"),
            ],
        ),
        # Either switches straight from the other, with the desk listening throughout.
        ("conversation", taps(1.0, command=True), "wake word", [ModeChanged("conversation", "wake word", "tap")]),
        # Two taps are nothing, and a key between starts the count again.
        (
            "off",
            [
                CommandPressed(1.0),
                CommandReleased(1.05),
                OtherInput(),
                CommandPressed(1.1),
                CommandReleased(1.15),
                CommandPressed(1.2),
            ],
            "off",
            [],
        ),
    ],
)
def test_a_triple_tap_sets_the_listening_mode(
    start: ListeningMode, events: list[Event], mode: ListeningMode, made: list[Act]
) -> None:
    desk, acts = run(events, at(start))
    assert desk.mode == mode
    assert acts == made


def test_a_press_held_to_a_turn_is_no_tap() -> None:
    desk, _ = run([Pressed(1.0), Released(), Pressed(1.1), LongPressed(1.1), Released(), Pressed(1.3), Released()])
    assert desk.mode == "off"


def test_a_third_press_held_to_talk_is_a_turn_and_no_tap() -> None:
    desk, made = run([Pressed(1.0), Released(), Pressed(1.1), Released(), *held(1.2)])
    assert desk.mode == "off"
    assert made == [*TAP_SHIFT[:4], *KEY_TURN]


def test_under_the_wake_word_the_word_opens_a_turn_and_end_of_turn_closes_it() -> None:
    desk, made = run(
        [
            Woken(1.0, over_hands=False, built_in=False),
            SpeechStopped(),
            SpeechStarted(1.5),
            SpeechStopped(),
            TurnEnded("verdict", T1),
        ],
        at("wake word"),
    )
    assert made == [
        Made("arm", "wake word"),
        Made("start", "wake word"),
        Judging(Speaking(T1, 1.0)),
        Made("stop", "wake word"),
    ]
    assert desk.mode == "wake word"


@pytest.mark.parametrize("mode", ["off", "conversation"])
def test_the_wake_word_opens_nothing_but_in_wake_word_mode(mode: ListeningMode) -> None:
    assert run([Woken(1.0, over_hands=False, built_in=False)], at(mode))[1] == []


def test_the_wake_word_over_hands_on_the_macs_own_pair_opens_nothing_and_said_after_it_opens_a_turn() -> None:
    desk, made = run(
        [Woken(1.0, over_hands=True, built_in=True), Woken(2.0, over_hands=False, built_in=True)], at("wake word")
    )
    assert made == [Made("arm", "wake word"), Made("start", "wake word")]
    assert desk.turns == 1


def test_the_wake_word_over_hands_on_any_other_pair_opens_a_turn() -> None:
    assert run([Woken(1.0, over_hands=True, built_in=False)], at("wake word"))[1] == [
        Made("arm", "wake word"),
        Made("start", "wake word"),
    ]


@pytest.mark.parametrize("mode", ["off", "wake word"])
def test_speech_alone_opens_nothing_but_conversation_mode(mode: ListeningMode) -> None:
    assert run([SpeechStarting(), SpeechStarted(1.0), SpeechStopped()], at(mode))[1] == []


def test_conversation_mode_speech_opens_a_turn_and_a_noise_disarms() -> None:
    _, made = run(
        [SpeechStarting(), SpeechStopped(), SpeechStarted(2.0), SpeechStopped(), TurnEnded("silence", T1)],
        at("conversation"),
    )
    assert made == [
        Made("arm", "conversation mode"),
        Made("disarm", "conversation mode"),
        Made("arm", "conversation mode"),
        Made("start", "conversation mode"),
        Judging(Speaking(T1, 2.0)),
        Made("stop", "conversation mode"),
    ]


@pytest.mark.parametrize(
    ("mode", "opening"),
    [
        ("wake word", [Woken(1.0, over_hands=False, built_in=False)]),
        ("conversation", [SpeechStarting()]),
    ],
)
def test_push_to_talk_over_what_the_voice_has_open_talks_and_leaves_the_gate_to_send_or_take_what_the_voice_had(
    mode: ListeningMode, opening: list[Event]
) -> None:
    # The gate can take an arming or a spoken turn. Only the desk knows if a wake is still waiting.
    _, made = run([*opening, Pressed(2.0), LongPressed(2.0), Released()], at(mode))
    assert moves(made)[-3:] == [
        Made("arm", "push-to-talk"),
        Made("start", "push-to-talk"),
        Made("stop", "push-to-talk"),
    ]


@pytest.mark.parametrize(
    ("mode", "opening"),
    [("wake word", [Woken(1.0, over_hands=False, built_in=False)]), ("conversation", [SpeechStarted(1.0)])],
)
def test_shift_typed_over_a_voice_turn_leaves_it_open(mode: ListeningMode, opening: list[Event]) -> None:
    trigger = "wake word" if mode == "wake word" else "conversation mode"
    desk, made = run(
        [
            *opening,
            SpeechStarted(1.5),
            Pressed(2.0),
            OtherInput(),
            Released(),
            SpeechStopped(),
            TurnEnded("verdict", T1),
        ],
        at(mode),
    )
    assert moves(made)[-1] == Made("stop", trigger)
    assert Made("arm", "push-to-talk") not in made
    assert desk.mode == mode


def test_push_to_talk_begun_under_a_voice_turn_that_ends_opens_its_own() -> None:
    _, made = run(
        [SpeechStarted(1.0), Pressed(2.0), SpeechStopped(), TurnEnded("verdict", T1), LongPressed(2.0), Released()],
        at("conversation"),
    )
    assert moves(made)[-4:] == [Made("stop", "conversation mode"), *KEY_TURN]


def test_shift_typing_under_a_voice_turn_that_ends_opens_nothing() -> None:
    _, made = run(
        [SpeechStarted(1.0), Pressed(2.0), OtherInput(), SpeechStopped(), TurnEnded("verdict", T1), Released()],
        at("conversation"),
    )
    assert moves(made)[-1] == Made("stop", "conversation mode")


@pytest.mark.parametrize("mode", ["wake word", "conversation"])
def test_the_voice_opens_nothing_while_push_to_talk_is_down(mode: ListeningMode) -> None:
    _, made = run(
        [
            Pressed(1.0),
            LongPressed(1.0),
            Woken(1.2, over_hands=False, built_in=False),
            SpeechStarted(1.2),
            SpeechStopped(),
            TurnEnded("verdict", T1),
            Released(),
        ],
        at(mode),
    )
    assert made == KEY_TURN


@pytest.mark.parametrize(
    ("mode", "opening", "opened_by", "heard_for"),
    [
        ("wake word", [Woken(1.0, over_hands=False, built_in=False), SpeechStarted(2)], "wake word", "wake word"),
        ("conversation", [SpeechStarted(1.0)], "conversation mode", "conversation mode"),
        # The turn is the follow-up window's, and the room was heard for the wake word.
        ("wake word", [HandsStoppedSpeaking(1.0, "desk", ASKED), SpeechStarted(2.0)], "follow-up window", "wake word"),
    ],
)
def test_a_mode_left_with_a_voice_turn_open_sends_it_and_the_gate_stops_hearing_for_what_it_heard_for(
    mode: ListeningMode, opening: list[Event], opened_by: Trigger, heard_for: Trigger
) -> None:
    desk, made = run([*opening, Chosen("off", "tool")], at(mode))
    assert made[-3:] == [Made("stop", opened_by), ModeChanged(mode, "off", "tool"), Made("deafen", heard_for)]
    assert desk.mode == "off"


def test_a_push_to_talk_turn_goes_on_across_a_change_of_listening_mode() -> None:
    _, made = run([Pressed(1.0), LongPressed(1.0), Chosen("conversation", "tool"), Released()])
    assert made == [
        Made("arm", "push-to-talk"),
        Made("start", "push-to-talk"),
        Made("listen", "conversation mode"),
        ModeChanged("off", "conversation", "tool"),
        Made("stop", "push-to-talk"),
    ]


def test_a_mode_chosen_again_changes_nothing() -> None:
    assert run([Chosen("off", "tool")])[1] == []


def test_a_voice_turn_open_past_the_limit_is_sent_and_a_stale_limit_is_nothing() -> None:
    _, made = run(
        [Woken(1.0, over_hands=False, built_in=False), MaxSpeechTimeout(T2), MaxSpeechTimeout(T1)], at("wake word")
    )
    assert moves(made) == [Made("arm", "wake word"), Made("start", "wake word"), Made("timeout", "wake word")]


@pytest.mark.parametrize(
    "events",
    [
        # Before what is asked has started, a stop or silence ends nothing: it is the end of the wake word.
        [Woken(1.0, over_hands=False, built_in=False), SpeechStopped(), TurnEnded("silence", T1)],
        # The wake word said again inside a turn is part of the turn.
        [
            Woken(1.0, over_hands=False, built_in=False),
            SpeechStarted(1.5),
            Woken(2.0, over_hands=False, built_in=False),
        ],
    ],
)
def test_the_wake_words_own_pause_and_its_saying_again_end_nothing(events: list[Event]) -> None:
    assert moves(run(events, at("wake word"))[1]) == [Made("arm", "wake word"), Made("start", "wake word")]


def test_each_listening_mode_has_its_own_cue() -> None:
    assert (
        len(
            {mode_cue(ModeChanged("off", now, "tap")) for now in ("wake word", "conversation")}
            | {mode_cue(ModeChanged("conversation", "off", "tap"))}
        )
        == 3
    )


def test_a_wake_with_nothing_asked_after_it_is_thrown_away_and_a_stale_one_is_nothing() -> None:
    assert (NO_INPUT_SECONDS + 1.0, NoInputTimeout(T1)) in deadlines(Waiting(T1, 1.0))
    desk, made = run(
        [Woken(1.0, over_hands=False, built_in=False), NoInputTimeout(T2), NoInputTimeout(T1)], at("wake word")
    )
    assert moves(made) == [Made("arm", "wake word"), Made("start", "wake word"), Made("drop", "wake word")]
    assert desk.mode == "wake word"
    _, asked = run(
        [Woken(1.0, over_hands=False, built_in=False), SpeechStarted(1.5), NoInputTimeout(T1)], at("wake word")
    )
    assert Made("drop", "wake word") not in asked


def test_each_turn_the_voice_opens_is_named_apart_from_the_last_though_it_opens_at_the_same_instant() -> None:
    # The first turn ends and the second opens at the very instant the first did: a verdict for the first, late, is none
    # of the second's, and the second ends by its own.
    _, made = run(
        [
            SpeechStarted(1.0),
            TurnEnded("verdict", T1),
            SpeechStarted(1.0),
            TurnEnded("verdict", T1),
            SpeechStopped(),
            TurnEnded("verdict", T2),
        ],
        at("conversation"),
    )
    assert moves(made) == [
        Made("arm", "conversation mode"),
        Made("start", "conversation mode"),
        Made("stop", "conversation mode"),
        Made("arm", "conversation mode"),
        Made("start", "conversation mode"),
        Made("stop", "conversation mode"),
    ]
    assert made.count(Judging(Speaking(T2, 1.0))) == 1


# The follow-up window, its moves all its own.
LISTEN, DEAFEN, ARM, DISARM, START, STOP = (
    Made(move, "follow-up window") for move in ("listen", "deafen", "arm", "disarm", "start", "stop")
)
STOPPED_SPEAKING = HandsStoppedSpeaking(1.0, "desk", ASKED)
UNTIL = 1.0 + FOLLOW_UP_WINDOW_SECONDS
OPENED = FollowUpWindowOpened(FollowUpWindowOver(UNTIL))
# The listening modes in which speech alone opens no turn between turns.
Unasked = Literal["off", "wake word"]
WOKEN = Woken(2.0, over_hands=False, built_in=False)
WAKE = [Made("arm", "wake word"), Made("start", "wake word")]


def closed(by: Closer) -> FollowUpWindowClosed:
    return FollowUpWindowClosed(by)


@pytest.mark.parametrize(("mode", "listen"), [("off", [LISTEN]), ("wake word", [])])
def test_hands_asking_something_at_the_desk_opens_the_window_cued_its_end_asked_for_the_gate_told_it_listens_where_it_did_not(
    mode: Unasked, listen: list[Act]
) -> None:
    desk, made = run([STOPPED_SPEAKING], at(mode))
    assert made == [*listen, OPENED]
    assert desk.phase == InWindow(FollowUpWindow(mode, UNTIL))
    assert desk.mode == mode


@pytest.mark.parametrize(
    ("desk", "stopped", "why"),
    [
        # Speech opens every turn in conversation mode, a window's or not.
        (at("conversation"), STOPPED_SPEAKING, "conversation"),
        (run([SpeechStarted(0.5)], at("conversation"))[0], STOPPED_SPEAKING, "conversation"),
        # Hands' last words put nothing to the user: news of a session, an acknowledgement.
        (at("off"), HandsStoppedSpeaking(1.0, "desk", None), "not asked"),
        (at("wake word"), HandsStoppedSpeaking(1.0, "desk", None), "not asked"),
        (
            at("off"),
            HandsStoppedSpeaking(1.0, "undelivered", ASKED),
            "undelivered",
        ),
        (
            at("off"),
            HandsStoppedSpeaking(1.0, "phone", ASKED),
            "phone",
        ),  # Hands spoke at the phone, where its own page listens.
        (
            at("off"),
            HandsStoppedSpeaking(1.0, "deaf desk", ASKED),
            "deaf desk",
        ),  # No microphone at the desk could hear a follow-up.
        (run([InputChanged(False)], at("off"))[0], STOPPED_SPEAKING, "deaf desk"),  # Nor a stream detached from it.
        (
            run([Pressed(0.5), LongPressed(0.5)], at("off"))[0],
            STOPPED_SPEAKING,
            "busy",
        ),  # A turn of the user's is open.
        (
            run([STOPPED_SPEAKING, SpeechStarting(), HandsStartedSpeaking()], at("off"))[0],
            STOPPED_SPEAKING,
            "busy",
        ),  # A follow-up begun goes on.
        (Desk.starting("off"), STOPPED_SPEAKING, "loading"),  # Nothing hears the room until the models are loaded.
    ],
)
def test_hands_stopping_speaking_where_no_window_can_open_opens_none_and_says_why(
    desk: Desk, stopped: HandsStoppedSpeaking, why: Unopened
) -> None:
    assert run([stopped], desk) == (desk, [NoFollowUpWindow(why)])


@pytest.mark.parametrize(("mode", "listen", "deafen"), [("off", [LISTEN], [DEAFEN]), ("wake word", [], [])])
def test_speech_in_the_window_answers_it_with_a_turn_its_end_closes_and_the_desk_goes_back_to_its_listening_mode(
    mode: Unasked, listen: list[Act], deafen: list[Act]
) -> None:
    desk, made = run(
        [STOPPED_SPEAKING, SpeechStarting(), SpeechStarted(2.0), SpeechStopped(), TurnEnded("verdict", T1)], at(mode)
    )
    assert made == [*listen, OPENED, ARM, START, closed("answered"), Judging(Speaking(T1, 2.0)), STOP, *deafen]
    assert desk.phase == Resting(mode)
    assert desk.turns == 1


def test_a_start_that_came_to_nothing_disarms_and_the_window_goes_on_until_its_own_time() -> None:
    desk, made = run([STOPPED_SPEAKING, SpeechStarting(), SpeechStopped()], at("off"))
    assert made == [LISTEN, OPENED, ARM, DISARM]
    assert desk.phase == InWindow(FollowUpWindow("off", UNTIL))
    # The end of a window opened before it closes nothing.
    assert run([FollowUpWindowOver(UNTIL - 1.0)], desk) == (desk, [])
    desk, made = run([FollowUpWindowOver(UNTIL)], desk)
    assert made == [DEAFEN, closed("time")]
    assert desk.phase == Resting("off")
    assert desk.turns == 0


@pytest.mark.parametrize(("close", "by"), [(FollowUpWindowOver(UNTIL), "time"), (HandsStartedSpeaking(), "hands")])
def test_speech_that_started_in_the_window_goes_on_once_it_closes_to_the_turn_it_opens_or_to_nothing(
    close: FollowUpWindowOver | HandsStartedSpeaking, by: Closer
) -> None:
    desk, made = run([STOPPED_SPEAKING, SpeechStarting(), close, SpeechStarted(2.0)], at("off"))
    assert made == [LISTEN, OPENED, ARM, closed(by), START]
    assert desk.phase == ByVoice(FollowUp("off"), Speaking(T1, 2.0))
    desk, made = run([STOPPED_SPEAKING, SpeechStarting(), close, SpeechStopped()], at("off"))
    assert made == [LISTEN, OPENED, ARM, closed(by), DISARM, DEAFEN]
    assert desk.phase == Resting("off")


@pytest.mark.parametrize(("mode", "listen", "deafen"), [("off", [LISTEN], [DEAFEN]), ("wake word", [], [])])
def test_hands_speaking_again_closes_the_window_and_the_next_stop_opens_another(
    mode: Unasked, listen: list[Act], deafen: list[Act]
) -> None:
    desk, made = run([STOPPED_SPEAKING, HandsStartedSpeaking()], at(mode))
    assert made == [*listen, OPENED, *deafen, closed("hands")]
    assert desk.phase == Resting(mode)
    assert run([HandsStoppedSpeaking(3.0, "desk", ASKED)], desk)[0].phase == InWindow(
        FollowUpWindow(mode, 3.0 + FOLLOW_UP_WINDOW_SECONDS)
    )


def test_the_wake_word_said_in_the_window_opens_its_own_turn_unless_hands_may_have_said_it() -> None:
    desk, made = run([STOPPED_SPEAKING, WOKEN], at("wake word"))
    assert made == [OPENED, *WAKE, closed("wake word")]
    assert desk.phase == Woke(Waiting(T1, 2.0))
    # Said as what started in the window, its start is the wake's.
    assert run([STOPPED_SPEAKING, SpeechStarting(), WOKEN], at("wake word"))[1] == [
        OPENED,
        ARM,
        DISARM,
        *WAKE,
        closed("wake word"),
    ]
    desk, made = run([STOPPED_SPEAKING, Woken(2.0, over_hands=True, built_in=True)], at("wake word"))
    assert made == [OPENED]
    assert desk.phase == InWindow(FollowUpWindow("wake word", UNTIL))


def test_an_interrupted_hold_forgets_its_taps_and_audio_in_conversation_mode() -> None:
    desk, made = run([Pressed(1), Released(), Pressed(1.1), TapInterrupted(), Released()], at("conversation"))
    assert made[-3:] == [
        Made("disarm", "push-to-talk"), Made("deafen", "conversation mode"), Made("listen", "conversation mode")
    ]
    assert run([Pressed(1.2), Released()], desk)[0].mode == "conversation"


def test_losing_the_stream_drops_the_answer_first_and_ignores_a_press_during_reopen() -> None:
    desk, made = run([
        STOPPED_SPEAKING, SpeechStarted(2), Pressed(3), LongPressed(3),
        InputChanged(False), Released(), Pressed(4), InputChanged(True), LongPressed(4), Released(),
    ])
    assert made == [LISTEN, OPENED, ARM, START, closed("answered"), Made("drop", "follow-up window"), DEAFEN]
    assert run(held(5), desk)[1] == KEY_TURN


def test_push_to_talk_held_in_the_window_takes_the_desk_and_the_gate_stops_hearing_it_off() -> None:
    desk, made = run([STOPPED_SPEAKING, SpeechStarting(), Pressed(2.0), LongPressed(2.0)], at("off"))
    assert made == [
        LISTEN,
        OPENED,
        ARM,
        Made("arm", "push-to-talk"),
        Made("start", "push-to-talk"),
        DEAFEN,
        closed("push-to-talk"),
    ]
    assert run([Released()], desk)[1] == [Made("stop", "push-to-talk")]


def test_a_turn_the_window_opened_and_push_to_talk_took_over_leaves_the_gate_deaf_off_once_it_is_sent() -> None:
    desk, made = run([STOPPED_SPEAKING, SpeechStarted(2.0), *held(3.0)], at("off"))
    assert made == [
        LISTEN,
        OPENED,
        ARM,
        START,
        closed("answered"),
        Made("stop", "follow-up window"),
        DEAFEN,
    ]
    assert desk.phase == Resting("off")


@pytest.mark.parametrize(("was", "now"), [("off", "wake word"), ("wake word", "off")])
def test_a_change_between_off_and_the_wake_word_keeps_the_window_and_its_deadline(
    was: Unasked, now: Unasked
) -> None:
    desk, _ = run([STOPPED_SPEAKING, Chosen(now, "tool")], at(was))
    assert desk.phase == InWindow(FollowUpWindow(now, UNTIL))
    assert run([SpeechStarted(3.0)], desk)[1] == [ARM, START, closed("answered")]
    ended, made = run([FollowUpWindowOver(UNTIL), SpeechStarted(7.0)], desk)
    assert closed("time") in made
    assert ended.phase == Resting(now)


@pytest.mark.parametrize(("mode", "listen"), [("off", [LISTEN]), ("wake word", [])])
def test_choosing_conversation_mode_closes_the_window_and_speech_starting_in_it_and_leaving_it_opens_none(
    mode: Unasked, listen: list[Act]
) -> None:
    changed = ModeChanged(mode, "conversation", "tool")
    desk, made = run([STOPPED_SPEAKING, Chosen("conversation", "tool")], at(mode))
    assert made == [*listen, OPENED, changed, closed("mode")]
    assert desk.phase == Resting("conversation")
    assert run([SpeechStarting(), Chosen("conversation", "tool")], run([STOPPED_SPEAKING], at(mode))[0])[1] == [
        ARM,
        DISARM,
        changed,
        closed("mode"),
    ]
    left, _ = run(taps(2.0), desk)
    assert (left.mode, left.window) == ("off", None)


def test_an_unanswered_wake_is_dropped_on_exit() -> None:
    desk, made = run([WOKEN, *taps(3, command=True)], at("wake word"))
    assert desk.mode == "off"
    assert moves(made) == [*WAKE, Made("drop", "wake word"), Made("deafen", "wake word")]


WINDOW = FollowUpWindow("wake word", UNTIL)


@pytest.mark.parametrize(
    ("was", "now", "how"),
    [
        # Begun to hear the room, or in another listening mode: nothing of the room before is heard.
        (Resting("off"), Resting("wake word"), "full"),
        (Resting("wake word"), Resting("conversation"), "full"),
        (Resting("off"), InWindow(FollowUpWindow("off", UNTIL)), "full"),
        # Heeding speech the desk ignored: push-to-talk come up, or the window opened, in a listening mode that listens.
        (ByHand("wake word", Typing()), Resting("wake word"), "speech_state"),
        (Resting("wake word"), InWindow(WINDOW), "speech_state"),
        # Hearing on for the same, or deaf.
        (InWindow(WINDOW), Starting(WINDOW), None),
        (Starting(WINDOW), InWindow(WINDOW), None),
        (InWindow(WINDOW), Resting("wake word"), None),
        (Resting("wake word"), Resting("off"), None),
        (ByHand("off", Typing()), Resting("off"), None),
    ],
)
def test_the_models_are_reset_where_what_the_desk_listens_for_changed(
    was: Phase, now: Phase, how: ModelReset | None
) -> None:
    assert model_reset(was, now) == how


def test_an_exit_gesture_spanning_the_end_of_playback_leaves_conversation_mode_with_no_window() -> None:
    first, *rest = taps(0.98)
    desk, acts = run([first, STOPPED_SPEAKING, *rest], at("conversation"))
    assert desk.phase == Resting("off")
    assert NoFollowUpWindow("conversation") in acts


def test_a_press_spanning_the_end_of_playback_off_is_disarmed_into_the_window_it_may_be_the_exit_gesture_of() -> None:
    desk, made = run([Pressed(0.98), STOPPED_SPEAKING], at("off"))
    assert made == [Made("arm", "push-to-talk"), LISTEN, Made("disarm", "push-to-talk"), OPENED]
    assert isinstance(desk.phase, InWindow)


@pytest.mark.parametrize(
    ("mode", "asked", "quiet", "made"),
    [
        # Off, the room is heard in the quiet only after words that ask, as the window they open hears it.
        ("off", ASKED, True, [LISTEN]),
        ("off", None, False, []),
        # Under the wake word the room is heard throughout; the quiet keeps what is said for the window.
        ("wake word", ASKED, True, []),
        ("wake word", None, False, []),
        # Conversation mode has no window to keep it for.
        ("conversation", ASKED, False, []),
    ],
)
def test_the_quiet_after_hands_words_is_kept_for_an_answer_only_where_the_window_would_open_after_them(
    mode: ListeningMode, asked: Asked | None, quiet: bool, made: list[Act]
) -> None:
    desk, acts = run([DeskQuiet(asked)], at(mode))
    assert (desk.phase, acts) == (Resting(mode, quiet), made)
    # A later sentence that asks nothing ends the quiet; one that asks opens the window as hands stops.
    assert run([DeskQuiet(None)], desk)[0].phase == Resting(mode)
    assert isinstance(run([STOPPED_SPEAKING], desk)[0].phase, InWindow) == (mode != "conversation")
