"""The desk's listening mode, as the brain's tools say it and choose it; and a wake word model that cannot be heard
with, refused as the desk loads it."""

import asyncio
from pathlib import Path
from typing import get_args

import pytest

from hands.voice.clips import Trigger
from hands.voice.desk import Desk, Loaded, Resting
from hands.voice.listening import LISTENING_MODES, ListeningMode, ListeningModes, ModeChoice
from hands.voice.tools import listening_tools
from hands.voice.trigger import PHONE_WAKE_BUTTON, PhoneListeningMode, by_hand, described, place_of, turn_start
from hands.voice.wake import Unheard, WakeWord
from hands.voice.wakemodels import EMBEDDING, MELSPECTROGRAM, Files
from hands.voice.wakeword import HEY_HANDS, Word

# A model of two words, as openWakeWord scores them, which no wake word is: tests/fixtures/two_words.onnx scores both 0.5.
TWO_WORDS = Path(__file__).parent / "fixtures" / "two_words.onnx"


def listening_at(mode: ListeningMode) -> Desk:
    """A desk resting in `mode`, its models loaded, as its driver reports it."""
    return Desk(Loaded(Resting(mode)))


OFF = "Push-to-talk. Hold right Shift to talk and release it to send. After I ask you something, you can just answer for five seconds. Triple-tap right Command for the wake word or right Shift for conversation."


def test_the_follow_up_window_is_promised_off_and_under_the_wake_word_and_never_in_conversation_mode() -> None:
    promised = {mode: "After I ask you something" in described(mode, HEY_HANDS) for mode in LISTENING_MODES}
    assert promised == {"off": True, "wake word": True, "conversation": False}


async def test_the_listening_mode_is_said_and_starts_off() -> None:
    said, _ = listening_tools(ListeningModes("off"), lambda: None, HEY_HANDS)
    assert await said.body() == {"mode": "off", "readback": OFF}


async def test_a_restarts_listening_mode_is_not_said_until_the_desk_listens_in_it() -> None:
    modes = ListeningModes("conversation")
    said, _ = listening_tools(modes, lambda: None, HEY_HANDS)
    # The run carried conversation mode, and its desk is yet to step it: the microphone is closed, and the tool says so.
    assert await said.body() == {"mode": "off", "readback": OFF}
    modes.stepped(listening_at("conversation"))
    assert (await said.body())["mode"] == "conversation"


async def test_a_listening_mode_not_built_is_refused() -> None:
    _, choose = listening_tools(ListeningModes("off"), lambda: None, HEY_HANDS)
    assert "error" in await choose.body(mode="clap")


async def test_a_listening_mode_chosen_goes_to_the_desk_and_is_said_once_the_desk_is_in_it() -> None:
    modes = ListeningModes("off")
    said, choose = listening_tools(modes, lambda: None, HEY_HANDS)
    asked: list[str] = []

    async def driver() -> None:
        # The driver reports the transition's previous and active modes.
        while True:
            choice = await modes.taken()
            asked.append(f"{choice.mode} by {choice.by}")
            was = modes.mode
            modes.stepped(listening_at(choice.mode))
            modes.answer(choice, ModeChoice(was, modes.mode))

    driving = asyncio.create_task(driver())
    chosen = await choose.body(mode="wake word")
    assert (chosen["mode"], chosen["was"]) == ("wake word", "off")
    assert str(chosen["readback"]).startswith("Okay. Say Hey Hands, then your question.")
    assert (await said.body())["mode"] == "wake word"
    assert str((await choose.body(mode="wake word"))["readback"]).startswith("Already. Say Hey Hands")
    assert asked == ["wake word by tool", "wake word by tool"]
    driving.cancel()


async def test_the_wake_word_the_settings_name_is_the_one_said(tmp_path: Path) -> None:
    for word, phrase in (
        (HEY_HANDS, "Hey Hands"),
        (Word("Hey Computer", tmp_path / "hey_computer.onnx"), "Hey Computer"),
    ):
        modes = ListeningModes("off")
        modes.stepped(listening_at("wake word"))
        said, _ = listening_tools(modes, lambda: None, word)
        assert str((await said.body())["readback"]).startswith(f"Say {phrase}, then your question.")


@pytest.mark.outside
async def test_a_trained_wake_word_is_heard_with_its_own_model(tmp_path: Path, models: Path) -> None:
    # The shipped Hey Hands model stands in for one the user trained, under a name of their own.
    trained = tmp_path / "hey_computer.onnx"
    trained.write_bytes(HEY_HANDS.model.read_bytes())
    WakeWord(Files(models / MELSPECTROGRAM.name, models / EMBEDDING.name, trained))


@pytest.mark.parametrize(
    ("model", "said"),
    [
        (b"not a model", "the wake word model at {model} cannot be loaded: "),
        pytest.param(
            TWO_WORDS.read_bytes(),
            "the wake word model at {model} scores 2 words, and a wake word is one",
            marks=pytest.mark.outside,
        ),
    ],
)
def test_a_trained_wake_word_it_cannot_hear_with_is_refused_naming_the_model(
    tmp_path: Path, models: Path, model: bytes, said: str
) -> None:
    trained = tmp_path / "hey_computer.onnx"
    trained.write_bytes(model)
    with pytest.raises(Unheard) as refused:
        WakeWord(Files(models / MELSPECTROGRAM.name, models / EMBEDDING.name, trained))
    assert str(refused.value).startswith(said.format(model=trained))


@pytest.mark.outside
@pytest.mark.parametrize("name", ["wake_score_vector.onnx", "wake_input_matrix.onnx"])
def test_a_loadable_onnx_model_that_cannot_score_wake_audio_is_refused(models: Path, name: str) -> None:
    trained = TWO_WORDS.parent / name
    with pytest.raises(Unheard, match="cannot be loaded"):
        WakeWord(Files(models / MELSPECTROGRAM.name, models / EMBEDDING.name, trained))


def test_a_wake_heard_on_the_phone_is_a_trigger_of_the_phone_made_by_no_hand_that_cuts_hands_off_once_a_person_is_heard() -> (
    None
):
    assert (place_of("phone wake word"), by_hand("phone wake word"), turn_start("phone wake word")) == (
        "phone",
        False,
        "on a person",
    )
    # Beside the button, whose turn cuts hands off at once, and the desk's own triggers.
    assert [
        (trigger, place_of(trigger), by_hand(trigger), turn_start(trigger))
        for trigger in ("phone push-to-talk", "wake word")
    ] == [
        ("phone push-to-talk", "phone", True, "on the clip"),
        ("wake word", "desk", False, "on a person"),
    ]
    triggers: tuple[Trigger, ...] = get_args(Trigger)
    assert {trigger for trigger in triggers if place_of(trigger) == "phone"} == {
        "phone push-to-talk",
        "phone wake word",
    }


@pytest.mark.parametrize(("mode", "listens"), [("off", False), ("wake word", True)])
async def test_where_hands_is_at_the_phone_the_tools_say_the_phones_listening_mode_and_the_button_that_sets_it_and_change_neither_mode(
    mode: PhoneListeningMode, listens: bool
) -> None:
    modes = ListeningModes("off")
    said, choose = listening_tools(modes, lambda: mode, HEY_HANDS)
    readback = str((await said.body())["readback"])
    assert (await said.body())["mode"] == mode
    assert PHONE_WAKE_BUTTON in readback
    assert readback.count("Right") == 0
    assert ("is not listening between turns" in readback) == (not listens)
    assert ("listens for the wake word" in readback) == listens
    # A choice made at the phone is the page's to make: it says so, and the desk's mode and the phone's stay where they were.
    chosen = await choose.body(mode="conversation")
    assert (chosen["mode"], PHONE_WAKE_BUTTON in str(chosen["readback"])) == (mode, True)
    assert (modes.mode, modes.unanswered) == ("off", 0)


def test_spoken_instructions_follow_the_selected_talk_key() -> None:
    from hands.voice.talkkey import Side

    for mode in LISTENING_MODES:
        spoken = described(mode, HEY_HANDS, Side.LEFT)
        assert "left" in spoken and "right" not in spoken
