"""Whisper, the transcriber on the clip owner (`hands.voice.clipowner`): it transcribes each clip the gate sent, whole, as it
ends (hands.voice.transcription), and those are the words a turn sends, none of them hands' own. A clip still open is
heard by the streaming recognizer (`hands.voice.streaming`), whose words only barge in.

What Whisper hears is sent whole: hands' own voice is taken out of the microphone's sound by the echo canceller
(`hands.voice.echo`) before anything hears it, so every word Whisper writes is a person's, hands' own words said at the same
moment included, and nothing here decides whose a word is by its text or its time. A segment is dropped only for being
noise (`_heard`), and no silence longer than half a second is heard (`_without_long_silence`).
"""

import re
import threading
from collections.abc import Awaitable, Callable

from hands.clock import Clock
from hands.sessions.audit import ClipHeard, DroppedSegment, Record
from hands.sessions.wide import annotate
from hands.threads import SerialThread
from hands.voice import loads, mlxthread, transcription
from hands.voice.clips import RATE, SECOND, Clip, Sound, decoded
from hands.voice.speechframes import MIN_SPEECH_PROBABILITY, SpeechFrames

# Whisper's own compression_ratio_threshold: above it, the decoder was repeating itself, as it does over noise prompted
# with a vocabulary, sure of every word ("and turnstop, and turnstop, ..." read 17.1 to 23.8; speech no more than 0.92,
# hands-dictation-2bs.1xq). Prompted, it loops over speech too: "the build is green", 1.2 s of it through the desk's
# canceller, read "the build is green" three times over 4.5 s at 20.8, and unprompted, "The build is green." at 0.7.
_REPEATING = 2.4

# The average log probability below which a segment is Whisper guessing. Prompted noise came back as "and slow-talking."
# at -2.8, which the compression ratio (0.68) does not catch; "okay" said quietly at -25 dBFS read
# -0.89 to -1.11 (hands-dictation-d7i).
_GUESSED = -1.5

# A word, as Whisper writes one: letters and digits, with an apostrophe inside ("won't"); an underscore is no letter, so
# "auth_middleware" is two words and "_" none.
_WORD = re.compile(r"[^\W_]+(?:'[^\W_]+)*")

# Silence after a clip's last sample: a segment that ends right where the speech stopped has its last word dropped or
# garbled, so Whisper hears half a second of it past the end, as Pipecat padded every segment it gave a transcriber.
_TRAILING_SILENCE = bytes(SECOND // 2)


class Whisper:
    """Whisper large-v3-turbo on MLX: the clip owner's transcriber."""

    def __init__(self, *, clock: Clock, prompt: Callable[[], Awaitable[str | None]], record: Record) -> None:
        # [LAW:nothing-unseen] the load is a unit of work of its own: how long the start waited on it, and on what model.
        with loads.loading(clock, "whisper.loaded", record):
            # Fetched here, off the MLX thread, then loaded and run once on it.
            weights = transcription.weights()
            mlxthread.call(lambda on: transcription.load(on, weights))
            # Silero, which says how sure it is that anyone spoke in a segment.
            self._speech = SpeechFrames()
            annotate(model=transcription.MODEL, revision=transcription.REVISION)
        self._weights = weights
        # The vocabulary each clip is transcribed with, read as it is: see hands.voice.vocabulary.
        self._prompt = prompt
        self._record = record
        # [LAW:single-enforcer] the one line a clip is heard on: Silero's passes run here, and each decode is handed from
        # here to the MLX thread. A transcription given up on is still running, and the next must not run beside it.
        self._line = SerialThread("Whisper")

    async def transcribed(self, clip: Clip, sound: Sound) -> str | None:
        """The words a person said in a clip the gate opened, prompted with the vocabulary as it is now; recorded, so "I spoke
        and nothing happened" can be looked into."""
        heard = await self._heard(clip.number, sound, await self._prompt())
        self._record(heard)
        return heard.said

    async def _heard(self, clip: int, sound: Sound, prompt: str | None) -> ClipHeard:
        """What a person said in a clip's sound, heard with `_TRAILING_SILENCE` after it, prompted with `prompt`, the
        vocabulary.

        A segment with no word in it is dropped, as are one the decoder repeated itself in, one Whisper only guessed at,
        and one heard where Silero heard nobody speak: those are Whisper's hallucinations, what it makes of silence and noise. The rest are said,
        every word of them. A clip with nothing said in it comes back with no segment.
        """
        # [LAW:carrying-cost] The line takes ownership only when it starts decoding. A waiter that gives up first can
        # release the clip even while an earlier decode holds up the line.
        ownership = threading.Lock()
        waiting: tuple[Sound, str | None] | None = (sound, prompt)

        def score() -> list[tuple[transcription.Segment, float]]:
            nonlocal waiting
            with ownership:
                claimed, waiting = waiting, None
            return [] if claimed is None else self._scored(*claimed)

        try:
            # Keep decoding off the loop so the speaker and the gate can go on meanwhile.
            scored = await self._line.settles(score)
        finally:
            with ownership:
                waiting = None
        kept: list[transcription.Segment] = []
        dropped: list[DroppedSegment] = []
        for segment, speech_probability in scored:
            if (
                _words(segment.text)
                and speech_probability >= MIN_SPEECH_PROBABILITY
                and segment.compression_ratio <= _REPEATING
                and segment.avg_logprob >= _GUESSED
            ):
                kept.append(segment)
            else:
                dropped.append(
                    DroppedSegment(segment.text, segment.compression_ratio, segment.avg_logprob, speech_probability)
                )
        return ClipHeard(clip, " ".join(segment.text for segment in kept) or None, tuple(dropped))

    def _scored(self, sound: Sound, prompt: str | None) -> list[tuple[transcription.Segment, float]]:
        """Each segment Whisper hears in a clip, heard with `_TRAILING_SILENCE` after it, prompted with `prompt`, and how sure
        Silero is that anyone spoke in the stretch it was heard in. It blocks while the model runs."""
        samples = self._speech.without_long_silence(decoded(sound.cancelled + _TRAILING_SILENCE))

        def transcribe(prompted: str | None) -> list[transcription.Segment]:
            # [LAW:no-ambient-temporal-coupling] each decode is a piece of MLX work of its own, so what another model has
            # waiting on the MLX thread, a verdict the desk is waiting for among it, waits behind one decode at most.
            return mlxthread.call(lambda on: transcription.segments(on, self._weights, samples, prompted))

        segments = transcribe(prompt)
        # A decode prompted with the vocabulary that loops is heard again unprompted (`_REPEATING`): the looped segments still go
        # to the gates, which drop and record them, and the unprompted decode's take the clip's place. The whole clip is heard
        # again, not the looped stretch: a loop's own times are not to be trusted (one ran 0.0 to 30.0 s, promptctl-voice-i15t.65f.qem).
        looping = [segment for segment in segments if segment.compression_ratio > _REPEATING]
        heard = transcribe(None) if looping else segments
        return [
            (segment, self._speech.voiced(samples[round(segment.start * RATE) : round(segment.end * RATE)]))
            for segment in [*looping, *heard]
        ]


def _words(text: str) -> list[str]:
    """The words of `text`, in lower case."""
    return _WORD.findall(text.lower())
