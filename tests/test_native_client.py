import asyncio
import threading
from collections.abc import AsyncGenerator, Awaitable, Callable, Generator
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import Protocol

import pytest

from hands.client import app, speech
from hands.client.controller import Audio, Controller, Play, Recognize, Render
from hands.client.pairing import Pairing
from hands.clock import Clock
from hands.sessions.channel import Incoming
from hands.sessions.payload import Payload
from hands.threads import SerialThread, off_loop, serial_threads, tell
from hands.virtualclock import VirtualClock
from hands.voice import transcription
from hands.voice.clientrecognition import ClientRecognition
from hands.voice.mlxthread import OnMLX
from hands.voice.phone import ClientWords, parse_said
from hands.voice.phonepage import parse_offer
from hands.voice.pushtotalk import LongPressed, OtherInput, Pressed, Released, TapInterrupted
from hands.voice.talkkey import ownership, when_available
from hands.voice.voiceturn import TurnId


class Ends(Protocol):
    def close(self) -> Awaitable[None]: ...


async def test_a_native_reconnect_uses_the_speech_workers_already_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = VirtualClock()
    loop = asyncio.get_running_loop()
    started, release = threading.Event(), threading.Event()
    finished: asyncio.Queue[None] = asyncio.Queue()
    completed: Incoming[None] = finished
    connected = asyncio.Future[Pairing]()
    notices: list[str] = []
    syntheses: list[str] = []
    baseline = set(serial_threads())

    class Device:
        def close(self) -> None:
            pass

    def devices(_clock: Clock) -> Device:
        return Device()

    def load(_on: OnMLX, _weights: Path) -> None:
        pass

    def synthesizer(voice: str) -> Callable[[str], Audio]:
        syntheses.append(voice)
        if len(syntheses) == 1:
            started.set()
            _ = release.wait()
        return lambda _text: Audio(b"", 24000)

    original_renderer = speech.renderer

    def renderer() -> Render:
        render = original_renderer()
        _ = tell(loop, finished.put_nowait, None)
        return render

    def call(pairing: Pairing, *arguments: object) -> Awaitable[None]:
        assert callable(arguments[-3])
        assert callable(arguments[-2])
        connected.set_result(pairing)
        done = asyncio.Future[None]()
        done.set_result(None)
        return done

    def workers() -> set[SerialThread]:
        return {
            worker for worker in serial_threads() if worker not in baseline
            and worker.name in ("Whisper", "Hands Client local speech")
        }

    monkeypatch.setattr(app.talkkey, "directory", lambda: tmp_path)
    monkeypatch.setattr(app, "Devices", devices)
    monkeypatch.setattr(app, "call", call)
    monkeypatch.setattr(transcription, "weights", lambda: tmp_path)
    monkeypatch.setattr(transcription, "load", load)
    monkeypatch.setattr(speech, "synthesizer", synthesizer)
    monkeypatch.setattr(speech, "renderer", renderer)
    client: app.CallTasks = app.Calls(notices.append, "client", clock)
    first = Pairing("https://first.invalid", "fixture")
    replacement = Pairing("https://replacement.invalid", "fixture")
    try:
        await client.change(first, "take")
        _ = await off_loop(started.wait, "waiting for native speech loading")
        await client.change(None, "take")
        assert notices[-1] == "Disconnected."
        await client.change(replacement, "take")
        release.set()
        assert await connected == replacement
        for _ in syntheses:
            await completed.get()
        assert (len(syntheses), sorted(worker.name for worker in workers())) == (
            1, ["Hands Client local speech", "Whisper"]
        )
    finally:
        release.set()
        await client.change(None, "take")
        for worker in workers():
            ending: Ends = worker
            await ending.close()


def test_pairing_keeps_the_bearer_out_of_the_origin_and_representation() -> None:
    pairing = Pairing.read("https://[::1]:8443/#private")
    assert pairing.origin == "https://[::1]:8443"
    assert pairing.token == "private"
    assert "private" not in repr(pairing)
    for wrong in ("http://hub/#private", "https://hub/", "https://user:pass@hub/#private", "https://hub/x#secret"):
        with pytest.raises(ValueError, match="HTTPS talk-page link"):
            _ = Pairing.read(wrong)


def test_global_key_has_one_owner_and_can_be_reclaimed_after_the_owner_quits(tmp_path: Path) -> None:
    with ownership(tmp_path) as desk, ownership(tmp_path) as client:
        assert desk
        assert not client
    with ownership(tmp_path) as client, ownership(tmp_path) as desk:
        assert client
        assert not desk


async def test_desk_claims_its_key_after_permission_and_client_release() -> None:
    clock = VirtualClock()
    granted = False
    owned = False
    claims = 0
    notices: list[str] = []
    listening: asyncio.Future[None] = asyncio.get_running_loop().create_future()
    stopped = asyncio.Event()

    @contextmanager
    def claim() -> Generator[bool]:
        nonlocal claims
        claims += 1
        yield owned

    @asynccontextmanager
    async def listen() -> AsyncGenerator[None]:
        listening.set_result(None)
        try:
            yield
        finally:
            stopped.set()

    class Sleeps(Protocol):
        def sleeping(self, until: float) -> Awaitable[None]: ...

    sleeps: Sleeps = clock
    async with when_available(clock, lambda: granted, claim, listen, notices.append):
        await sleeps.sleeping(1)
        assert claims == 0
        granted = True
        clock.advance(1)
        await sleeps.sleeping(2)
        assert claims == 1
        assert not listening.done()
        owned = True
        clock.advance(1)
        await listening
    assert stopped.is_set()
    assert claims == 2
    assert notices == ["Input Monitoring is unavailable", "Hands Client owns Right Shift"]


async def test_physical_input_and_drained_output_choose_their_engines_independently() -> None:
    for local_recognition in (False, True):
        for local_speech in (False, True):
            await exercise_engines(local_recognition, local_speech)


async def exercise_engines(local_recognition: bool, local_speech: bool) -> None:
    loop = asyncio.get_running_loop()
    opened = loop.create_future()
    played = loop.create_future()
    audio = Audio(b"\x01\x00" * 320, 16000)
    sent: list[str | bytes] = []
    drained: asyncio.Future[float] = loop.create_future()
    decoding: asyncio.Future[None] = loop.create_future()
    playing: asyncio.Future[None] = loop.create_future()

    def send(frame: str | bytes) -> None:
        sent.append(frame)
        if isinstance(frame, str) and frame.startswith("{"):
            kind = Payload.parse(frame.encode()).text("kind")
            if kind == "words":
                opened.set_result(None)
            if kind == "played":
                played.set_result(None)

    async def recognize(number: int, samples: bytes) -> str:
        assert number == 31
        assert samples == audio.pcm * 2
        decoding.set_result(None)
        return "send it"

    async def render(text: str) -> Audio:
        assert text == "Reply here"
        return audio

    async def play(samples: Audio) -> float:
        assert samples == audio
        playing.set_result(None)
        return await drained

    decoder: Recognize = recognize
    synthesizer: Render = render
    speaker: Play = play
    desk = Controller(
        VirtualClock(),
        send, decoder if local_recognition else None, synthesizer if local_speech else None, speaker, lambda _: None, arms=True
    )
    end: Ends = desk
    try:
        desk.key_event(Pressed(0))
        desk.microphone(audio.pcm)
        desk.key_event(OtherInput())
        desk.key_event(Released())
        assert sent == ["arm", "disarm"]
        sent.clear()
        desk.key_event(Pressed(1))
        desk.microphone(audio.pcm)
        desk.key_event(LongPressed(1))
        desk.microphone(audio.pcm)
        desk.key_event(Released())
        if local_recognition:
            assert sent == ["arm", "press", "release"]
            assert not decoding.done()
            desk.message({"kind": "opened", "press": 1, "clip": 31})
            await opened
            assert parse_said(sent[-1], 16000) == ClientWords(1, 31, "send it")
        else:
            assert sent == ["arm", "press", audio.pcm, audio.pcm, "release"]
        sent.clear()
        desk.key_event(Pressed(2))
        desk.key_event(LongPressed(2))
        desk.microphone(audio.pcm)
        desk.key_event(TapInterrupted())
        desk.key_event(Released())
        desk.message({"kind": "opened", "press": 2, "clip": 32})
        assert sent == ["arm", "press", *([] if local_recognition else [audio.pcm]), "cancel"]
        assert desk.live
        desk.message({"kind": "speak", "utterance": "u", "text": "Reply here"})
        if local_speech:
            await playing
            assert not played.done()
            drained.set_result(0.02)
            await played
            assert isinstance(sent[-1], str)
        else:
            assert not playing.done()
    finally:
        await end.close()


async def test_a_hub_without_cancel_only_receives_completed_holds() -> None:
    await legacy_hold(local=True)
    await legacy_hold(local=False)


async def legacy_hold(*, local: bool) -> None:
    sent: list[str | bytes] = []
    finished: asyncio.Future[None] = asyncio.get_running_loop().create_future()
    sample = b"\x01\x00" * 320

    async def play(_audio: Audio) -> float:
        raise AssertionError("no reply was requested")

    async def recognize(number: int, samples: bytes) -> str:
        assert number == 31
        assert samples == sample * 2
        return "finished"

    def send(frame: str | bytes) -> None:
        sent.append(frame)
        if isinstance(frame, str) and frame.startswith("{"):
            finished.set_result(None)

    decoder: Recognize | None = recognize if local else None
    speaker: Play = play
    desk = Controller(VirtualClock(), send, decoder, None, speaker, lambda _: None, arms=False)
    end: Ends = desk
    try:
        desk.key_event(Pressed(1))
        desk.key_event(LongPressed(1))
        desk.microphone(b"interrupted")
        desk.key_event(TapInterrupted())
        desk.key_event(Released())
        desk.key_event(Pressed(2))
        desk.microphone(sample)
        desk.key_event(LongPressed(2))
        desk.microphone(sample)
        assert not sent
        desk.key_event(Released())
        if local:
            assert sent == ["press", "release"]
            desk.message({"kind": "opened", "press": 1, "clip": 31})
            await finished
            assert parse_said(sent[-1], 16000) == ClientWords(1, 31, "finished")
        else:
            assert sent == ["press", sample, sample, "release"]
    finally:
        await end.close()


async def test_a_late_decode_cannot_complete_a_different_press_or_a_desk_takeover() -> None:
    class Reads(Protocol):
        def words(self, clip: int) -> Awaitable[str | None]: ...

    words = ClientRecognition()
    reader: Reads = words
    words.pressed(TurnId(10), 1)
    words.opened(10, 7)
    words.completed(1, 7, "before release")
    words.released(TurnId(10))
    words.completed(1, 8, "wrong clip")
    words.completed(2, 7, "wrong press")
    words.completed(1, 7, "original")
    words.completed(1, 7, "duplicate")
    assert await reader.words(7) == "original"
    words.pressed(TurnId(11), 2)
    words.opened(11, 8)
    words.ended(TurnId(11))
    words.released(TurnId(11))
    words.completed(2, 8, "after desk takeover")
    assert await reader.words(8) is None


def test_an_old_hub_will_render_speech_for_a_client_that_requires_retirement() -> None:
    offer = {
        "sdp": "sdp",
        "type": "offer",
        "page": "mac",
        "rate": 16000,
        "claim": "take",
        "playback": "retirable",
        "recognition": "client",
    }
    assert offer.get("synthesis", "hub") == "hub"
    asked = parse_offer(offer).asked
    assert asked.synthesizes
    assert asked.retires
    assert asked.recognizes
