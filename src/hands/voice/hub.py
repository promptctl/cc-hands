"""The weights hands loads from the Hugging Face hub, each at the revision measured for it, and the groups hands loads them in.

[LAW:one-source-of-truth] the one home of the hub's pins: the voice modules fetch and load what is named here, tests/fetches.py
fetches each group as the module that loads it does, and CI caches each group by its pins (tests/weight_caches.py). Stdlib only,
as the packages above it are, so CI reads it without installing the voice stack, which takes longer than the read.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, override


@dataclass(frozen=True)
class Pin:
    """A model's repository on the hub at one commit, a commit naming its files for good: a Pin is all of it, and a FilePin
    one file of it."""

    repo: str
    revision: str

    @property
    def what(self) -> str:
        """What is fetched, as a run says it: each part that, moved, is another weight."""
        return f"{self.repo} at {self.revision}"


@dataclass(frozen=True)
class FilePin(Pin):
    """One file of a repository of many, which is all of it that is fetched."""

    file: str

    @property
    @override
    def what(self) -> str:
        return f"{self.file} from {self.repo} at {self.revision}"


STREAMING = Pin("nvidia/nemotron-speech-streaming-en-0.6b", "ebe59e5a817142986528bbbee5dba8db7b38ed50")
DIARIZATION = Pin("mlx-community/Nemotron-3-Diarization", "59ed2dbfc1346dcea9d423c71306a3a2499c568f")
SMART_TURN = Pin("mlx-community/smart-turn-v3", "74af1538ebace37b0fcc667a6a8a3d902d73eee0")
WHISPER = Pin("mlx-community/whisper-large-v3-turbo", "a4aaeec0636e6fef84abdcbe3544cb2bf7e9f6fb")
VOICEPRINT = FilePin(
    "csukuangfj/speaker-embedding-models",
    "0743f301363dec56491a490f6d6cbc9d67f9a3bf",
    "3dspeaker_speech_eres2net_sv_en_voxceleb_16k.onnx",
)

# A group by its name, as a test's `weights` marks, a run's --weights and CI's caches give it.
Group = Literal["streaming", "smart_turn", "whisper", "voiceprint"]

# The weights hands loads together, a group to each voice module that loads them: the streaming pair is one group, since
# neither model is loaded without the other. So a test loads whole groups, and CI caches each apart.
GROUPS: Mapping[Group, tuple[Pin, ...]] = {
    "streaming": (STREAMING, DIARIZATION),
    "smart_turn": (SMART_TURN,),
    "whisper": (WHISPER,),
    "voiceprint": (VOICEPRINT,),
}
