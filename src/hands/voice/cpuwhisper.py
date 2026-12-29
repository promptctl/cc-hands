"""The Linux hub's CPU transcription of a browser microphone clip."""

from collections.abc import AsyncGenerator, Awaitable
from contextlib import asynccontextmanager
from functools import partial
from pathlib import Path
from typing import Protocol

from sherpa_onnx.offline_recognizer import OfflineRecognizer

from hands.clock import Clock
from hands.sessions.audit import ClipHeard, Record
from hands.sessions.wide import annotate, begun, unit
from hands.threads import SerialThread, pending_input
from hands.voice.clips import LANGUAGE, RATE, Clip, Samples, Sound, decoded
from hands.voice.pinnedfile import Kept, Pin, PinnedCache
from hands.voice.speechframes import MIN_SPEECH_PROBABILITY, SpeechFrames

_MODEL = "csukuangfj/sherpa-onnx-whisper-base.en"
_REVISION = "59eea950fc76df2453efb57e6c0fd334548e8ffe"


def _pin(name: str, sha256: str) -> Pin:
    return Pin(name, f"https://huggingface.co/{_MODEL}/resolve/{_REVISION}/{name}", sha256, _REVISION)


_ENCODER = _pin("base.en-encoder.int8.onnx", "ef6b936f4c9b1d90a3b68634b60c4ed8576b26172b33c2535ec0e933c9edb823")
_DECODER = _pin("base.en-decoder.int8.onnx", "f7162ad6db2dbef16cfaeaa7f945b9d7dd9c1b8d472f6aca82f2273d185e4d41")
_TOKENS = _pin("base.en-tokens.txt", "306cd27f03c1a714eca7108e03d66b7dc042abe8c258b44c199a7ed9838dd930")


class _Result(Protocol):
    @property
    def text(self) -> str: ...


class _Stream(Protocol):
    def accept_waveform(self, rate: int, waveform: Samples, /) -> None: ...
    @property
    def result(self) -> _Result: ...


class _Recognizer(Protocol):
    def create_stream(self) -> _Stream: ...
    def decode_stream(self, stream: _Stream, /) -> None: ...


class CpuWhisper:
    def __init__(self, encoder: Path, decoder: Path, tokens: Path, line: SerialThread, record: Record) -> None:
        self._recognizer: _Recognizer = OfflineRecognizer.from_whisper(
            encoder=str(encoder),
            decoder=str(decoder),
            tokens=str(tokens),
            language=LANGUAGE,
            num_threads=2,
            provider="cpu",
        )
        self._speech = SpeechFrames()
        self._line = line
        self._record = record

    def _decode(self, sound: Sound) -> str | None:
        samples = decoded(sound.cancelled)
        if self._speech.voiced(samples) < MIN_SPEECH_PROBABILITY:
            return None
        stream = self._recognizer.create_stream()
        stream.accept_waveform(RATE, self._speech.without_long_silence(samples))
        self._recognizer.decode_stream(stream)
        return stream.result.text.strip() or None

    async def transcribed(self, clip: Clip, sound: Sound) -> str | None:
        with pending_input(sound) as claim:
            def decode() -> str | None:
                claimed = claim()
                return None if claimed is None else self._decode(claimed)

            text = await self._line.settles(decode)
        self._record(ClipHeard(clip.number, text, ()))
        return text


class _Cache(Protocol):
    def path(self, pin: Pin) -> Awaitable[Kept]: ...


@asynccontextmanager
async def cpu_whisper(directory: Path, clock: Clock, record: Record) -> AsyncGenerator[CpuWhisper]:
    """Load once before serving calls and drain inference when the hub stops."""
    cache: _Cache = PinnedCache(directory, clock)
    async with SerialThread("CPU Whisper") as line:
        with unit("whisper.loaded", record, begun(clock)):
            annotate(model=_MODEL, revision=_REVISION, provider="cpu")
            encoder = (await cache.path(_ENCODER)).path
            decoder = (await cache.path(_DECODER)).path
            tokens = (await cache.path(_TOKENS)).path
            recognizer = await line.settles(partial(CpuWhisper, encoder, decoder, tokens, line, record))
        yield recognizer
