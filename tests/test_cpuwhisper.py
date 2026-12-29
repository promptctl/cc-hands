"""CPU hub transcription, through the phone router and the real serial decoder line."""

import asyncio
import threading
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import override
from weakref import ref

import pytest
from sherpa_onnx.offline_recognizer import OfflineRecognizer
from speech import spoken

from hands.sessions.audit import ClipHeard, Entry
from hands.threads import SerialThread, off_loop
from hands.virtualclock import VirtualClock
from hands.voice.clips import RATE, Clip, Samples, Sound
from hands.voice.cpuwhisper import CpuWhisper
from hands.voice.floorcontrol import FloorControl
from hands.voice.phone import Phone


async def test_abandoned_cpu_whisper_audio_is_released_behind_a_busy_decoder(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = VirtualClock()
    entered, release = threading.Event(), threading.Event()
    second_queued = asyncio.Future[None]()
    recorded: list[Entry] = []

    class Line(SerialThread):
        submitted = 0

        @override
        def settles[T](self, work: Callable[[], T]) -> asyncio.Future[T]:
            pending = super().settles(work)
            self.submitted += 1
            if self.submitted == 2:
                second_queued.set_result(None)
            return pending

    @dataclass
    class Result:
        text: str = ""

    @dataclass
    class Stream:
        result: Result

        def accept_waveform(self, rate: int, waveform: Samples, /) -> None:
            assert rate == RATE
            assert waveform.size

    class Recognizer:
        decoded = 0

        def create_stream(self) -> Stream:
            return Stream(Result())

        def decode_stream(self, stream: Stream, /) -> None:
            self.decoded += 1
            if self.decoded == 1:
                entered.set()
                _ = release.wait()
                stream.result.text = "first clip"
            else:
                stream.result.text = "next clip"

    model = Recognizer()

    def loaded(**_options: object) -> Recognizer:
        return model

    monkeypatch.setattr(OfflineRecognizer, "from_whisper", loaded)
    audio = spoken("create a ticket")

    async with Line("CPU Whisper test") as line:
        hub = line.call(partial(CpuWhisper, Path("encoder"), Path("decoder"), Path("tokens"), line, recorded.append))
        phone = Phone(clock, FloorControl(clock, recorded.append), RATE, 24_000, recorded.append, lambda: False)
        whisper = phone.recognizer(hub)
        first = asyncio.ensure_future(whisper.transcribed(Clip(1, "push-to-talk"), Sound(audio, audio, None)))
        try:
            _ = await off_loop(entered.wait, "waiting for the first CPU decode")
            long_audio = audio * 16
            sound = Sound(long_audio, bytes(bytearray(long_audio)), None)
            queued = ref(sound)
            abandoned = asyncio.ensure_future(whisper.transcribed(Clip(2, "push-to-talk"), sound))
            del sound, long_audio
            await second_queued
            assert queued() is not None

            _ = abandoned.cancel()
            with suppress(asyncio.CancelledError):
                await abandoned
            del abandoned
            # Let the router's cancellation frames unwind while the native decoder is still gated.
            delivered = asyncio.Future[None]()
            _ = asyncio.get_running_loop().call_soon(delivered.set_result, None)
            await delivered
            assert not release.is_set()
            assert queued() is None
        finally:
            release.set()
            first_words = await first

        assert first_words == "first clip"
        assert await whisper.transcribed(Clip(3, "push-to-talk"), Sound(audio, audio, None)) == "next clip"
        assert model.decoded == 2
        assert [entry.clip for entry in recorded if isinstance(entry, ClipHeard)] == [1, 3]
