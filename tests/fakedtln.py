"""DTLN-aec's two parts as arithmetic (hands.voice.dtln.Stages), for tests whose verdict is the plumbing around the model
and not its weights: they run no inference, so they take no model's time."""

import numpy as np

from hands.voice.dtln import BLOCK, Model, Stages

BINS = BLOCK // 2 + 1


def recording(seen: list[np.ndarray]) -> Stages:
    """Parts that leave the microphone as it is (a mask of ones, and a refinement taking a quarter of each block, as four
    blocks overlap each sample), and put each state they were given in `seen`."""

    def mask(microphone: np.ndarray, reference: np.ndarray, state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        seen.append(state.copy())
        return np.ones(BINS, np.float32), state + 1

    def refine(masked: np.ndarray, reference: np.ndarray, state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return masked / 4, state

    return Stages(mask, refine, (1,), (1,))


def pass_through() -> Stages:
    """Parts that leave the microphone as it is."""
    return recording([])


def referencing() -> Stages:
    """Parts that give the reference they were given, so the sound out is the reference read as the model reads it."""

    def mask(microphone: np.ndarray, reference: np.ndarray, state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return np.zeros(BINS, np.float32), state

    def refine(masked: np.ndarray, reference: np.ndarray, state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return reference / 4, state

    return Stages(mask, refine, (1,), (1,))


def silencing() -> Stages:
    """Parts that take all of the microphone out, so whatever the canceller cancels is heard as silence."""

    def mask(microphone: np.ndarray, reference: np.ndarray, state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return np.zeros(BINS, np.float32), state

    def refine(masked: np.ndarray, reference: np.ndarray, state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return masked, state

    return Stages(mask, refine, (1,), (1,))


# The model a voice is built with in a test: it has no files, and each canceller's parts leave the microphone as it is.
PASS_THROUGH = Model({}, pass_through)
