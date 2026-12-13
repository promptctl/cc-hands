"""Speech and silence in a 16 kHz mono clip, measured by the bundled Silero model."""

from collections.abc import Iterator
from importlib.resources import files
from itertools import groupby
from typing import Protocol

from numpy import concatenate
from pipecat.audio.vad.silero import SileroOnnxModel

from hands.voice.clips import RATE, Samples

# Silero's voice activity detector as Pipecat ships it, and the samples it scores at a time: 32 ms at RATE.
_SILERO = files("pipecat.audio.vad.data") / "silero_vad.onnx"
_FRAME = 512

# The least confidence Silero has in its surest frame of a segment anyone spoke in. Whisper hears words where nobody spoke,
# sure of them, whatever it is prompted with: unprompted, each of the user's 26 silent push-to-talk clips came back "Thank you." at -0.21 to
# -0.61, and prompted with file names, the last of the names read back; a clip spoken in for 2 s and held silent for 35 s more
# came back with "Thank you." heard from 30 s to 60 s, a stretch Silero was 0.024 sure of. Over the user's clips, every one
# Silero was at most 0.23 sure of came back as a stock phrase ("Thank you.", "you", "Okay.", "I'm going to go ahead and do
# it.") or nothing, and speech was 0.31 or more: distant voices 0.31 to 0.49, the quiet LibriVox reader 0.98, `say` 0.996
# at any level down to -55 dBFS (promptctl-voice-i15t.a5s.x48).
MIN_SPEECH_PROBABILITY = 0.25

# The longest silence Whisper hears, in Silero frames: a longer one is cut to it. Prompted with the vocabulary, Whisper
# answers a clip with a long leading silence with the vocabulary's own words, sure of them (avg_logprob -0.9, so no gate drops
# them), as one segment from 0.0 to 30.0 s, and the person's words are lost: the takes `hands_over_an_opening` (the person
# speaks at 9.5 s) and `hands_no_echo_in_two_voices` (8.1 s); from 1 to 3 s before the person speaks it reads them too
# (promptctl-voice-i15t.65f.qem). Cut to half a second, the same as is heard after the clip, all twelve recorded takes are
# read whole, prompted, with every word the person said and none of the vocabulary's.
_LONGEST_SILENCE = (RATE // 2) // _FRAME


class _Silero(Protocol):
    def reset_states(self) -> None: ...
    def __call__(self, samples: Samples, rate: int, /) -> Samples: ...


class SpeechFrames:
    def __init__(self) -> None:
        self._silero: _Silero = SileroOnnxModel(str(_SILERO))

    def without_long_silence(self, samples: Samples) -> Samples:
        """`samples` with every stretch Silero is under `MIN_SPEECH_PROBABILITY` sure of in each of its 32 ms frames cut to `_LONGEST_SILENCE` frames,
        half of it from either end of the stretch, so a voice keeps the lead and the trail it had. What Whisper writes of a
        clip is then timed in these samples, not the clip's."""
        speech = [confidence >= MIN_SPEECH_PROBABILITY for confidence in self._confidences(samples)]
        kept: list[Samples] = []
        first = 0
        for is_speech, run in groupby(speech):
            end = first + len(list(run))
            if is_speech or end - first <= _LONGEST_SILENCE:
                kept.append(samples[first * _FRAME : end * _FRAME])
            else:
                # A silence too long: its first and last frames, half of `_LONGEST_SILENCE` from either end.
                kept += [
                    samples[first * _FRAME : (first + _LONGEST_SILENCE // 2) * _FRAME],
                    samples[(end - (_LONGEST_SILENCE - _LONGEST_SILENCE // 2)) * _FRAME : end * _FRAME],
                ]
            first = end
        # The few samples after the last whole frame.
        return concatenate([*kept, samples[len(speech) * _FRAME :]])

    def _confidences(self, samples: Samples) -> Iterator[float]:
        """How sure Silero is that anyone spoke in each 32 ms frame of `samples`, from a fresh state, read as it is asked
        for."""
        self._silero.reset_states()
        for start in range(0, len(samples) - _FRAME + 1, _FRAME):
            yield float(self._silero(samples[start : start + _FRAME], RATE).item())

    def voiced(self, samples: Samples) -> float:
        """How sure Silero is that anyone spoke in `samples`: its confidence in the surest of its 32 ms frames, from a fresh
        state, read only until one is `MIN_SPEECH_PROBABILITY` sure, all a segment is kept for. Speech is that sure within a few frames,
        so a segment someone spoke in costs next to nothing; one nobody did is read through, at 2.4 ms a second of it."""
        surest = 0.0
        for confidence in self._confidences(samples):
            surest = max(surest, confidence)
            if surest >= MIN_SPEECH_PROBABILITY:
                break
        return surest
