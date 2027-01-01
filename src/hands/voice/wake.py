"""The wake word: in the desk's wake word mode (`hands.voice.desk`), saying it opens a turn with no hand on push-to-talk,
and end-of-turn detection closes it, with the models conversation mode hears with (`hands.voice.deskdriver`).

The word is config.toml's (`hands.daemon.config`): Hey Hands, the word hands ships, unless it names one the user trained
with openWakeWord. The detector hears the same processed microphone audio as conversation mode, including during
playback. Keeping a second of audio before the turn opens preserves the wake word and any speech that followed while
the detector confirmed it.
"""

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from functools import partial
from typing import Protocol, cast

import numpy as np
import numpy.typing as npt
from numpy import frombuffer
from onnxruntime.capi.onnxruntime_pybind11_state import (
    EPFail,
    EngineError,
    Fail,
    InvalidArgument,
    InvalidGraph,
    InvalidProtobuf,
    NoModel,
    NoSuchFile,
    RuntimeException,
)
from onnxruntime.capi.onnxruntime_pybind11_state import NotImplemented as UnsupportedOperator
from openwakeword.model import Model

from hands.clock import Clock
from hands.sessions import wide
from hands.sessions.wide import WideEvent, annotate, count, unit
from hands.threads import off_loop
from hands.voice import loads
from hands.voice.desk import Woken
from hands.voice.wakemodels import Files
from hands.voice.wakeword import THRESHOLD, Word
from hands.voice.wakeword import Unheard as Unheard

# The only rate openWakeWord's models hear.
SAMPLE_RATE = 16_000
# One inference window of openWakeWord's streaming predictor (80 ms).
_PROBE_AUDIO = bytes(2 * 1280)
_CANNOT_LOAD = (
    OSError, ValueError, IndexError, Fail, NoSuchFile, NoModel, InvalidArgument, InvalidProtobuf, InvalidGraph,
    UnsupportedOperator, RuntimeException, EngineError, EPFail,
)


class _Detector(Protocol):
    @property
    def model_outputs(self) -> Mapping[str, int]: ...

    def predict(self, audio: npt.NDArray[np.int16]) -> Mapping[str, float]: ...

    def reset(self) -> None: ...


class WakeWord:
    """A wake word's model, run locally on the CPU with ONNX Runtime, on 16 kHz mono audio, from `files`
    (`hands.voice.wakemodels`). Raises Unheard for a model it cannot hear the word with."""

    def __init__(self, files: Files) -> None:
        heard = files.word
        self._name = heard.stem
        try:
            model = Model(
                wakeword_models=[str(heard)],
                melspec_model_path=str(files.melspectrogram),
                embedding_model_path=str(files.embedding),
                inference_framework="onnx",
            )
            self._model = cast(_Detector, model)
            scores = self._model.model_outputs.get(self._name)
            if scores is None:
                raise Unheard(f"the wake word model at {heard} has no score for {self._name}")
            if scores != 1:
                raise Unheard(f"the wake word model at {heard} scores {scores} words, and a wake word is one")
            # [LAW:parse-dont-validate] ONNX can load a model whose feature input is incompatible with the detector.
            # Use the real scoring path once, then clear the probe from its history.
            _ = self.score(_PROBE_AUDIO)
            self.reset()
        # ONNX has distinct load errors and openWakeWord indexes incompatible tensor shapes.
        except _CANNOT_LOAD as error:
            raise Unheard(f"the wake word model at {heard} cannot be loaded: {error}") from error

    def score(self, audio: bytes) -> float:
        """How sure the model is that the wake word has just been said, from 0 to 1, with `audio` heard last."""
        # Without `timing`, each model's score by the model's name.
        samples = frombuffer(audio, dtype=np.int16)
        return float(self._model.predict(samples)[self._name])

    def reset(self) -> None:
        """Forget the audio heard so far, so one saying of the wake word wakes hands once."""
        self._model.reset()


async def loaded(
    clock: Clock, sample_rate: int, files: Files, word: Word, emit: Callable[[WideEvent], None]
) -> WakeWord:
    """`word`'s model, loaded off the loop as its own unit of work."""
    with loads.loading(clock, "desk.wake_word_loaded", emit):
        # [LAW:nothing-unseen] which word the desk listens for, and the file it is heard with.
        annotate(phrase=word.phrase, model=str(files.word))
        if sample_rate != SAMPLE_RATE:
            raise Unheard(
                f"the wake word is heard at {SAMPLE_RATE} Hz, and the desk's microphone runs at {sample_rate} Hz"
            )
        return await off_loop(partial(WakeWord, files), "loading the desk's wake model")


def listening(
    clock: Clock,
    word: WakeWord,
    emit: Callable[[WideEvent], None],
) -> Callable[[bytes, bool], Awaitable[Woken | None]]:
    """Reset the detector on entry to wake word mode so earlier speech cannot open a turn."""

    async def woken(audio: bytes, begun: bool) -> Woken | None:
        if begun:
            await asyncio.to_thread(word.reset)
        score = await asyncio.to_thread(word.score, audio)
        if score < THRESHOLD:
            return None
        # Resetting refills seconds of features, so it runs off the event loop too.
        await asyncio.to_thread(word.reset)
        count(wake_words=1)
        # [LAW:nothing-unseen] Record each detection separately from the turns the desk opens.
        with unit("desk.wake_word_heard", emit, wide.begun(clock)):
            annotate(score=score, threshold=THRESHOLD)
        return Woken(clock.now())

    return woken
