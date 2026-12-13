"""Hands' own voice, as the speaker plays it: each time it starts speaking, and each time it stops.

Pipecat's output transport says hands stopped, for a TTS's audio, only on the stop frame the TTS sends behind the last
audio of a response, or once it has had nothing more to say for its `stop_frame_timeout_s`: stopping is the end of
what hands said, played, and not a pause between its sentences.
"""

from dataclasses import dataclass
from typing import Literal

from hands.voice.pushtotalk import Instant

# Where hands spoke: at the desk, with a microphone there to hear an answer or with none, or at the phone.
Spoken = Literal["desk", "deaf desk", "phone", "undelivered"]


@dataclass(frozen=True)
class HandsStartedSpeaking:
    """Hands started speaking."""


@dataclass(frozen=True)
class HandsStoppedSpeaking:
    """Hands stopped speaking, at `at`, having spoken `to` the desk or the phone."""

    at: Instant
    to: Spoken


HandsVoice = HandsStartedSpeaking | HandsStoppedSpeaking
