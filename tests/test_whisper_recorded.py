"""Whisper as hands runs it, on speech recorded once and committed (tests/speech.py): the real model at its pinned weights,
prompted with a vocabulary of the shape hands prompts with, given each clip push-to-talk sends."""

import re
from difflib import SequenceMatcher

import numpy as np
import pytest
from caches import WHISPER
from echoes import (
    CANCELLED,
    NO_ECHO,
    OPENING,
    OVER_CANCELLED,
    double_talk_onset,
    reference_frames,
    replayed,
    take,
)
from speech import RATE, silence, spoken

from hands.virtualclock import VirtualClock
from hands.voice import vocabulary
from hands.voice.clips import SLOT, Clip, Sound
from hands.voice.dtln import pretrained
from hands.voice.whisper import Whisper

pytestmark = [pytest.mark.outside, pytest.mark.loads(WHISPER), pytest.mark.usefixtures("whisper_loaded")]


@pytest.fixture(autouse=True)
def no_whisper_weights() -> None:
    """These tests are about the weights: the suite's stand-in for the model is not put in its place here."""


# A vocabulary as hands prompts with one: the focused repository's newest file names, then the running sessions'
# projects, 40 words in all (hands.voice.vocabulary), as promptctl-voice-i15t.a5s.8z9 measured the release pass with.
VOCABULARY = vocabulary.prompt(
    [
        *[
            "atdesk",
            "backends",
            "backlogpage",
            "bearerroute",
            "brainpage",
            "briefing",
            "clipowner",
            "clips",
            "conversation",
            "conversationpage",
            "coreaudio",
            "cues",
        ],
        *[
            "deskdriver",
            "devicechoice",
            "eventtap",
            "floor",
            "gallerypage",
            "longpoll",
            "microphone",
            "milestone",
            "modelswitch",
            "narrator",
            "phoneaddress",
        ],
        *[
            "readback",
            "recorder",
            "refocus",
            "summarising",
            "synthesis",
            "taps",
            "transcript",
            "turnstart",
            "turnstop",
            "utterance",
        ],
        *["voiceprints", "wakeword", "whisper", "working", "houdini-mcp", "macklebox", "phosphene"],
    ]
)

# Sentences naming words of the vocabulary no dictionary holds, and those words. Unprimed, Whisper spelled none of them
# as named: "clip counter", "MacLeBox", "Phosphine", "Houdini MCP", "the clog page", "read back".
NAMED = {
    "Open clipowner and look at how turnstop ends a hold.": {"clipowner", "turnstop"},
    "Switch to macklebox and run the tests again.": {"macklebox"},
    "Ask phosphene whether the release build finished.": {"phosphene"},
    "File a ticket in houdini-mcp for the broken export.": {"houdini-mcp"},
    "The voiceprints change broke backlogpage, so revert it.": {"voiceprints", "backlogpage"},
    "Move the narrator code next to readback and summarising.": {"readback", "summarising"},
}

PROSE = [
    "I want the summary to say what changed, not how we got there.",
    "Keep the old behavior behind the flag until the migration lands.",
    "When the build fails on the second machine, read the log before you rerun anything.",
    "Write the test first, then make the smallest change that passes it.",
    "The release notes should name every setting a user has to change by hand.",
    "If the cache is cold, the first request takes almost four seconds.",
    "Rename the helper so its name says what it returns, and drop the comment.",
    "We agreed on Tuesday that the export runs nightly, not every hour.",
    "Tell me which of the three branches still has work nobody merged.",
    "Before lunch, send the draft to the reviewers and ask for comments by Friday.",
    "The installer should refuse to run when the disk has less than a gigabyte free.",
    "Leave the retry loop alone, and log each attempt with its delay.",
    "After the meeting, close the tickets we decided not to build.",
    "Read the error out loud to me, then suggest one fix and wait.",
]

# The pauses between a dictation's sentences, in seconds, in turn: a person stopping to think.
PAUSES = [1.0, 3.0, 2.0, 5.0, 1.5, 4.0]


def whisper(prompt: str | None) -> Whisper:
    async def prompted() -> str | None:
        return prompt

    return Whisper(clock=VirtualClock(), prompt=prompted, record=lambda _: None)


def held(clip: bytes) -> Sound:
    """A push-to-talk clip hands played nothing over: nothing of it is hands' own."""
    return Sound(clip, clip, (None,) * (len(clip) // 320))


def words(text: str) -> list[str]:
    return re.findall(r"[\w'-]+", text.lower())


def room(seconds: float, dbfs: float) -> bytes:
    """A quiet room as the microphone hands it over: noise at `dbfs`, the same on every run."""
    noise = np.random.default_rng(0).standard_normal(round(RATE * seconds)) * 10 ** (dbfs / 20) * 32768
    return noise.astype(np.int16).tobytes()


@pytest.mark.parametrize("text", NAMED)
async def test_a_name_dictated_comes_back_spelled_as_the_vocabulary_spells_it(text: str) -> None:
    said = await whisper(VOCABULARY).transcribed(Clip(1, "push-to-talk"), held(spoken(text)))

    assert said is not None, said
    assert NAMED[text] <= set(words(said)), said


# The user's silent holds were digital silence, -103 to -118 dBFS; a room is louder.
@pytest.mark.parametrize(
    "audio", [silence(3), silence(10), room(3, -60)], ids=["3 s of silence", "10 s of silence", "3 s of a quiet room"]
)
@pytest.mark.parametrize("prompt", [None, VOCABULARY], ids=["unprompted", "prompted"])
async def test_a_push_to_talk_clip_nobody_spoke_in_sends_nothing(audio: bytes, prompt: str | None) -> None:
    # Whisper heard "Thank you." in each unprompted, and prompted, read back the vocabulary's last words.
    assert await whisper(prompt).transcribed(Clip(1, "push-to-talk"), held(audio)) is None


async def test_a_push_to_talk_clip_held_on_after_the_words_sends_only_the_words() -> None:
    # Whisper heard "Thank you." in the silent window after the sentence, from 30 s to 60 s.
    text = "Switch to macklebox and run the tests again."

    said = await whisper(VOCABULARY).transcribed(Clip(1, "push-to-talk"), held(spoken(text) + silence(35)))

    assert said is not None, said
    assert words(said) == words(text), said


# Over a clip hands played over, Whisper times each word, which moves where each window after the first begins.
@pytest.mark.parametrize("over", [0.0, 0.5], ids=["hands played nothing over it", "hands played over its start"])
async def test_a_long_dictation_comes_back_whole(over: float) -> None:
    # Two minutes held, past four of Whisper's 30 s windows, each decoded on its own; hands' first sentence played over
    # its first `over` seconds.
    sentences = [*NAMED, *PROSE]
    audio = b"".join(spoken(text) + silence(PAUSES[index % len(PAUSES)]) for index, text in enumerate(sentences))

    said = await whisper(VOCABULARY).transcribed(
        Clip(1, "push-to-talk"), Sound(audio, audio, reference_frames((0.0,), over, 0.0, len(audio) / (2 * RATE)))
    )

    assert said is not None
    # Every sentence is there, in order, near enough word for word: a window lost loses whole sentences, while Whisper
    # spelling a word its own way ("re-run", "4") or losing one at a window's edge loses a word.
    spoken_words = [(index, word) for index, text in enumerate(sentences) for word in words(text)]
    matcher = SequenceMatcher(None, [word for _, word in spoken_words], words(said), autojunk=False)
    heard = {position for block in matcher.get_matching_blocks() for position in range(block.a, block.a + block.size)}
    kept = [
        sum(position in heard for position, (index, _) in enumerate(spoken_words) if index == sentence)
        / len(words(text))
        for sentence, text in enumerate(sentences)
    ]
    assert min(kept) >= 0.75, (said, list(zip(sentences, kept, strict=True)))


async def test_far_end_single_talk_through_the_canceller_sends_nothing() -> None:
    # Up to where the second voice first speaks: no word of hands' is left to match.
    sound, slots = replayed(pretrained().stages(), *take(CANCELLED)), round(double_talk_onset(CANCELLED) * 100)
    single_talk = Sound(
        sound.cancelled[: 2 * SLOT * slots], sound.capture[: 2 * SLOT * slots], (sound.reference or ())[:slots]
    )

    assert await whisper(VOCABULARY).transcribed(Clip(1, "push-to-talk"), single_talk) is None


async def test_a_person_saying_hands_words_over_hands_through_the_canceller_is_sent_every_word() -> None:
    # "the build is" and "Say the next step", said where hands says them: the person's, whatever hands says.
    said = await whisper(VOCABULARY).transcribed(
        Clip(1, "push-to-talk"), replayed(pretrained().stages(), *take(CANCELLED))
    )

    assert said is not None, said
    assert words(said) == words(" ".join(OVER_CANCELLED)), said


async def test_a_person_saying_hands_words_over_hands_in_headphones_is_sent_every_word() -> None:
    # No echo of hands' reached the microphone: the canceller, reading so, passes on what it captured, unducked.
    said = await whisper(VOCABULARY).transcribed(
        Clip(1, "push-to-talk"), replayed(pretrained().stages(), *take(NO_ECHO))
    )

    assert said is not None, said
    assert words(said) == words(" ".join(OVER_CANCELLED)), said


async def test_hands_heard_alone_over_each_replys_opening_on_the_desks_speaker_sends_nothing() -> None:
    # Up to where the second voice first speaks: each reply's opening is heard as the microphone captured it until a
    # stretch reads the echo path there, 0.26 s of it, too short for Whisper to write a word from.
    sound, slots = replayed(pretrained().stages(), *take(OPENING)), round(double_talk_onset(OPENING) * 100)
    alone = Sound(
        sound.cancelled[: 2 * SLOT * slots], sound.capture[: 2 * SLOT * slots], (sound.reference or ())[:slots]
    )

    assert await whisper(VOCABULARY).transcribed(Clip(1, "push-to-talk"), alone) is None
