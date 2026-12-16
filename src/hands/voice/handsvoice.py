"""Hands' own voice, as the speaker plays it: each time it starts speaking, and each time it stops.

The sender knows which sentence ends a reply. The device knows when its last sample plays.
Either can report first. A quiet desk can retain the beginning of an answer while the sender finishes.
"""

from dataclasses import dataclass
from typing import Literal

from hands.core.playback import Asked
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
    """Hands stopped speaking, at `at`, having spoken `to` the desk or the phone, its last words at the desk having
    `asked` the user what they did, if anything."""

    at: Instant
    to: Spoken
    asked: Asked | None


@dataclass(frozen=True)
class DeskQuiet:
    """Desk speech has played out, its last words having `asked` the user what they did, if anything. The sender may still
    have another sentence."""

    asked: Asked | None


HandsVoice = HandsStartedSpeaking | DeskQuiet | HandsStoppedSpeaking
