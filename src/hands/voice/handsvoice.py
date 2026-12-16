"""Hands' own voice, as the speaker plays it: each time it starts speaking, each time it stops, and what its words asked.

The sender knows which sentence ends a reply. The device knows when its last sample plays.
Either can report first. A quiet desk can retain the beginning of an answer while the sender finishes.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

from hands.core.place import ReadbackReceipt, SelectionReceipt
from hands.core.playback import Labelled, Line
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


def asks(heard: Iterable[Line]) -> tuple[str, ...]:
    """What hands' words `heard` at the desk since it last stopped speaking put to the user to answer: the readbacks and
    sentences that ask, none where they ask nothing.

    [LAW:single-enforcer] the one rule for whether hands' words ask the user something, read over everything the user heard
    since hands began speaking, so a question stays asked through the news said after it in the same breath. A readback of a
    decision asks by its receipt, whatever its words: "Docs asks: may it run make check? Say yes or no." puts no sentence to
    the listener in `asked_in`'s reading. The other words ask where `asked_in` finds a question in them, read as one text,
    the reply it was made to read: each piece of the brain's reply keeps the paragraph break ahead of it (`FenceAggregator`),
    so a list read out is asked by the sentence above it, and "Should I push? Once you say so I will open the PR." asks by
    its first sentence, which its last alone would not."""
    lines = tuple(heard)
    told = " ".join(line.text for line in lines if not _decides(line))
    return (*(line.text for line in lines if _decides(line)), *asked_in(told))


def _decides(line: Line) -> bool:
    """Whether `line` reads back a decision for the user to make: a draft, a proposal, a session's question. A list read
    back offers its choices by its words, as a plain overview of what is open is read back with the same receipt."""
    match line:
        case Labelled(receipt=SelectionReceipt()):
            return False
        case Labelled(receipt=ReadbackReceipt()):
            return True
        case _:
            return False
