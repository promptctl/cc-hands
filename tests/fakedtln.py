"""DTLN-aec's two parts as arithmetic (hands.voice.dtln.Stages), for tests whose verdict is the plumbing around the model
and not its weights: they run no inference, so they take no model's time."""

import numpy as np

from hands.voice.dtln import BLOCK, Stages

BINS = BLOCK // 2 + 1


def passing(seen: list[np.ndarray] | None = None) -> Stages:
    """Parts that leave the microphone as it is (a mask of ones, and a refinement taking a quarter of each block, as four
    blocks overlap each sample), and say each state they were given."""

    def mask(microphone: np.ndarray, reference: np.ndarray, state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if seen is not None:
            seen.append(state.copy())
        return np.ones(BINS, np.float32), state + 1

    def refine(masked: np.ndarray, reference: np.ndarray, state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return masked / 4, state

    return Stages(mask, refine, (1,), (1,))
