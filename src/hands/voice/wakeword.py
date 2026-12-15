"""Which wake word the desk listens for in wake word mode (`hands.voice.wake`): a phrase and the openWakeWord model
trained on it. hands ships Hey Hands, trained with this repo's pipeline (wake-training/, docs/wake-word-training.md);
config.toml names another the user trained (`hands.daemon.config`). Nothing here loads a model.
"""

from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path

# openWakeWord's default threshold, the one the training pipeline measures a model's recall and false wakes at.
THRESHOLD = 0.5


class Unheard(Exception):
    """A model the wake word cannot be heard with, and why."""


@dataclass(frozen=True)
class Word:
    """A wake word: the phrase it was trained on, which is what hands tells the user to say, and the ONNX model trained on
    it with openWakeWord."""

    phrase: str
    model: Path


# [LAW:one-type-per-behavior] the word hands ships is a word like any the user trains: a phrase and its model, here one
# in the package.
HEY_HANDS = Word("Hey Hands", Path(str(files("hands.voice") / "hey_hands.onnx")))
