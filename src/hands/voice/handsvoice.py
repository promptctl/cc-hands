"""Hands' own voice, as the speaker plays it: each time it starts speaking, each time it stops, and what its words asked.

The sender knows which sentence ends a reply. The device knows when its last sample plays.
Either can report first. A quiet desk can retain the beginning of an answer while the sender finishes.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

from hands.core.playback import Labelled, Line, Utterance, offers_decision, utterances
from hands.core.summarytree import asked_in
from hands.voice.pushtotalk import Instant


@dataclass(frozen=True)
class RoomAudio:
    """One echo-cancelled microphone buffer, timed at its first sample on the desk clock."""

    audio: bytes
    at: Instant


# Where hands spoke: at the desk, with a microphone there to hear an answer or with none, or at the phone.
Spoken = Literal["desk", "deaf desk", "phone", "undelivered"]


@dataclass(frozen=True)
class HandsStartedSpeaking:
    """Hands started speaking."""


@dataclass(frozen=True)
class HandsStoppedSpeaking:
    """Hands stopped speaking, at `at`, having spoken `to` the desk or the phone, its words heard at the desk having
    `asked` the user what they did (`asks`)."""

    at: Instant
    to: Spoken
    asked: tuple[str, ...]


@dataclass(frozen=True)
class DeskQuiet:
    """Desk speech has played out, its words so far having `asked` the user what they did (`asks`). The sender may still
    have another sentence."""

    asked: tuple[str, ...]


HandsVoice = HandsStartedSpeaking | DeskQuiet | HandsStoppedSpeaking


def asks(said: Iterable[Line]) -> tuple[str, ...]:
    """What hands' words `said` at the desk since it last stopped speaking put to the user to answer: the readbacks and
    sentences that ask, none where they ask nothing.

    [LAW:single-enforcer] the one rule for whether hands' words ask the user something. Each thing said is read on its own
    (`utterances`), and what any of them asks stays asked through the rest, so a question still waits on its answer
    through the news hands passes on after it, and a choice through the list read back after it. A readback of a decision
    asks by its receipt, whatever its words: "Docs asks: may it run make check? Say yes or no." puts no sentence to the
    listener in `asked_in`'s reading. Any other line asks where `asked_in` finds a question in it, and a run of the brain's
    words is read whole, the reply it was made to read: each piece keeps the paragraph break ahead of it
    (`FenceAggregator`), so a list read out is asked by the sentence above it, and "Why did it fail? The cache was stale."
    is the reply asking itself and answering."""
    return tuple(sentence for utterance in utterances(said) for sentence in _asked(utterance))


def _asked(utterance: Utterance) -> list[str]:
    match utterance:
        case Labelled(text=text) if offers_decision(utterance):
            return [text]
        case Labelled(text=text):
            return asked_in(text)
        case tuple():
            return asked_in(" ".join(own.text for own in utterance))
