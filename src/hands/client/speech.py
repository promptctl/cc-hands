"""Load each local speech capability independently, away from the GUI and call loop."""

from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Protocol, cast

if TYPE_CHECKING:
    from torch import Tensor

from hands.client.controller import Audio, Recognize, Render
from hands.clock import Clock
from hands.sessions.audit import Record
from hands.threads import SerialThread
from hands.voice.clips import Clip, Sound, Transcriber


def recognizer(clock: Clock, record: Record) -> Recognize:
    from hands.voice.whisper import Whisper

    async def unprompted() -> str | None:
        return None

    prompt: Callable[[], Awaitable[str | None]] = unprompted
    whisper: Transcriber = Whisper(clock=clock, prompt=prompt, record=record)
    decode: Callable[[Clip, Sound], Awaitable[str | None]] = whisper.transcribed

    async def words(clip: int, pcm: bytes) -> str | None:
        return await decode(Clip(clip, "phone push-to-talk"), Sound(pcm, pcm, None))

    return words


class Pocket(Protocol):
    sample_rate: int

    def get_state_for_audio_prompt(self, audio: str, /) -> object: ...
    def generate_audio(self, state: object, text: str, /) -> "Tensor": ...


def synthesizer(voice: str) -> Callable[[str], Audio]:
    import torch
    from pocket_tts.models.tts_model import TTSModel

    model = cast(Pocket, TTSModel.load_model())
    state = model.get_state_for_audio_prompt(voice)

    def synthesize(text: str) -> Audio:
        samples = model.generate_audio(state, text).detach().cpu()
        pcm = samples.clamp(-1.0, 1.0).mul(32767).to(torch.int16).contiguous()
        return Audio(pcm.numpy().tobytes(), model.sample_rate)

    return synthesize


def renderer() -> Render:
    from hands.voice.voicechoice import DEFAULT

    synthesize = synthesizer(DEFAULT)
    line = SerialThread("Hands Client local speech")

    async def render(text: str) -> Audio:
        return await line.settles(lambda: synthesize(text))

    return render
