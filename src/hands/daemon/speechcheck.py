"""One offline check inside the bundled interpreter. Never open an audio device or a project."""

import asyncio
import os
import re
import sys
from collections.abc import Awaitable, Coroutine
from typing import Protocol

import numpy as np

from hands.clock import Clock
from hands.daemon.speech import Component
from hands.sessions.home import Home, default_home


class SpeechDetector(Protocol):
    def detect(self, audio: bytes) -> Awaitable[object]: ...


async def check(home: Home, clock: Clock) -> int:
    # Libraries read their environment at import. This process starts with the guide's cache and hub offline.
    component = Component.TRANSCRIPTION
    try:
        from hands.voice import mlxthread, transcription
        from hands.voice.clips import RATE

        recording = transcription.example()
        weights = transcription.weights()
        heard = mlxthread.call(lambda on: transcription.segments(on, weights, recording, None))
        if re.findall("[a-z]+", " ".join(part.text for part in heard).lower()) != ["hands", "here"]:
            raise ValueError("Whisper could not recognize the packaged example")

        component = Component.STREAMING
        from hands.voice import streaming

        pair = streaming.fetched(streaming.HANGOVER_CHUNKS)
        _ = mlxthread.call(lambda on: pair(on).decoded(on, recording))

        component = Component.TURN
        from hands.voice.deskdriver import loaded

        async with loaded(clock, RATE, lambda _: None, "desk.loaded") as models:
            detector: SpeechDetector = models
            _ = await detector.detect(bytes(1024))

        component = Component.ECHO
        from hands.daemon.run import echo_cache
        from hands.voice import dtln

        _ = dtln.pretrained(echo_cache(home)).stages()

        component = Component.WAKE
        from hands.voice.wake import WakeWord
        from hands.voice.wakemodels import OPENWAKEWORD, Files
        from hands.voice.wakeword import HEY_HANDS

        local = Files(
            home.wake_word / OPENWAKEWORD.melspectrogram.name,
            home.wake_word / OPENWAKEWORD.embedding.name,
            HEY_HANDS.model,
        )
        score = WakeWord(local).score(bytes(2560))
        if not 0 <= score <= 1:
            raise ValueError("Invalid wake score")

        component = Component.SENTENCES
        from pipecat.utils.string import match_endofsentence

        from hands.voice.speechfiles import local_sentences

        local_sentences(home)
        if not match_endofsentence("Hands here. I can hear you."):
            raise ValueError("No English sentence boundary")

        component = Component.SPEAKER
        from hands.voice.render import Saying, render
        from hands.voice.voicechoice import DEFAULT
        from hands.voice.voices import hands_tts

        [reply] = await render(clock, hands_tts(clock, DEFAULT), [Saying(DEFAULT, "Hands here.")])
        if len(reply.audio) < RATE // 10 or not np.isfinite(reply.audio).all() or np.max(np.abs(reply.audio)) < 0.01:
            raise ValueError("No usable synthesized speech")
        print(f"English recognized, {len(reply.audio)} synthesized samples at {RATE} Hz, wake detector ready")
        return 0
    except Exception as error:
        # [LAW:effects-at-boundaries] Native libraries have unrelated failure types and may include local data.
        print(f"{component.name} failed ({type(error).__name__})", file=sys.stderr)
        return component.value


if __name__ == "__main__":
    from hands.daemon.cli import PROCESS_CLOCK

    work: Coroutine[object, object, int] = check(default_home(os.environ), PROCESS_CLOCK)
    raise SystemExit(asyncio.run(work))
