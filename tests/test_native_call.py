"""A real authenticated hub and Mac client on loopback with controlled keys and speaker."""

import asyncio
import ssl
from collections.abc import AsyncGenerator, Awaitable, Callable, Coroutine, Generator
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import Protocol

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from hands.client.call import call
from hands.client.controller import Audio, Recognize, Render
from hands.client.pairing import Pairing
from hands.clock import SYSTEM, Clock
from hands.core.place import ClientCall
from hands.sessions.home import Home
from hands.tasks import cancel_and_wait
from hands.voice.clips import Clip, Sound
from hands.voice.floorcontrol import FloorControl, GateWritten, GatedAudio
from hands.voice.milestone import ClipOpened
from hands.voice.phone import Phone, ReadbackPlayer
from hands.voice.phoneaddress import own_certificate, server_context
from hands.voice.phonepage import phone_routes

from hands.voice.pushtotalk import KeyEvent, LongPressed, Pressed, Released
from hands.voice.voices import ClientVoice


pytestmark = pytest.mark.outside

class Endpoint(Protocol):
    def start_server(self, *, ssl: ssl.SSLContext) -> Awaitable[None]: ...
    def close(self) -> Awaitable[None]: ...

class AudioDevices:
    def __init__(self) -> None:
        self.capture: Callable[[bytes], None] | None = None
        self.heard: asyncio.Future[Audio] = asyncio.get_running_loop().create_future()
        self.cue: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        self.drained: asyncio.Future[float] = asyncio.get_running_loop().create_future()

    @contextmanager
    def microphone(self, capture: Callable[[bytes], None]) -> Generator[Callable[[], None]]:
        self.capture = capture
        try:
            yield lambda: None
        finally:
            self.capture = None

    @contextmanager
    def downlink(self, rate: int) -> Generator[Callable[[bytes], None]]:
        assert rate == 16000
        def hear(pcm: bytes) -> None:
            if not self.cue.done() and any(pcm):
                self.cue.set_result(None)
        yield hear

    def play(self, audio: Audio) -> Awaitable[float]:
        self.heard.set_result(audio)
        return self.drained


class UnexpectedHubDecoder:
    async def transcribed(self, clip: Clip, sound: Sound) -> str | None:
        raise AssertionError(f"the native client promised to recognize clip {clip.number} ({sound.seconds} s)")


async def test_the_native_client_sends_one_physical_turn_and_receipts_private_output(tmp_path: Path) -> None:
    home = Home(tmp_path)
    cert, key = own_certificate(SYSTEM, home)
    trusted = ssl.create_default_context(cafile=cert)
    floor = FloorControl(SYSTEM, lambda _: None)
    phone = Phone(SYSTEM, floor, 16000, 24000, lambda _: None, lambda: False)
    arm: asyncio.Future[None] = asyncio.get_running_loop().create_future()
    readback_complete = False
    at_press: list[bool] = []

    def physical_press(_call: ClientCall) -> Callable[[int], None]:
        delivered = readback_complete
        arm.set_result(None)
        return lambda _turn: at_press.append(delivered)

    phone.on_physical_press(physical_press)
    app = web.Application()
    _ = app.add_routes(phone_routes(SYSTEM, phone, "test-bearer", lambda _: None))
    server = TestServer(app, host="127.0.0.1", scheme="https")
    class Stops(Protocol):
        def stop(self) -> Awaitable[None]: ...

    endpoint: Endpoint = server
    hub: Stops = phone
    await endpoint.start_server(ssl=server_context(cert, key))
    hardware = AudioDevices()
    loop = asyncio.get_running_loop()
    keys: asyncio.Future[Callable[[KeyEvent], None]] = loop.create_future()
    recognized: asyncio.Future[None] = loop.create_future()
    clip_open: asyncio.Future[Clip] = loop.create_future()
    raw = b"\x05\x00" * 320

    @asynccontextmanager
    async def keyboard(_clock: Clock, into: Callable[[KeyEvent], None]) -> AsyncGenerator[None]:
        keys.set_result(into)
        yield

    async def observe() -> None:
        gate = floor.gate
        async for captured in floor.frames():
            if isinstance(captured, GateWritten):
                gate = captured.gate
            elif isinstance(captured, GatedAudio) and gate.state == "down" and not clip_open.done():
                assert not any(captured.audio)
                opened = Clip(71, gate.opened, gate.phone_call)
                phone.tell(ClipOpened(opened, gate.turn), opened.reply_to)
                clip_open.set_result(opened)

    async def recognize(number: int, pcm: bytes) -> str:
        assert number == 71 and pcm == raw
        recognized.set_result(None)
        return "read my session"

    async def render(text: str) -> Audio:
        assert text == "Your session is waiting."
        return Audio(raw, 16000)

    decoder: Recognize = recognize
    renderer: Render = render
    where = Pairing.read(str(server.make_url("/")) + "#test-bearer")
    running: Coroutine[object, object, None] = call(
        where, "mac", "page", "take", trusted, SYSTEM, hardware, keyboard, decoder, renderer, lambda _: None
    )
    watching: Coroutine[object, object, None] = observe()
    tasks = [asyncio.create_task(running), asyncio.create_task(watching)]
    try:
        async with asyncio.timeout(10):
            into = await keys
            into(Pressed(0))
            await arm
            readback_complete = True
            into(LongPressed(0))
            clip = await clip_open
            assert at_press == [False]
            assert hardware.capture is not None
            hardware.capture(raw)
            into(Released())
            await recognized
            decode = phone.recognizer(UnexpectedHubDecoder())
            assert await decode.transcribed(clip, Sound(b"", b"", None)) == "read my session"
            assert clip.call is not None
            output: ClientVoice = phone
            reply = asyncio.ensure_future(output.speak_on_client(clip.call, "Your session is waiting.", None))
            assert (await hardware.heard).pcm == raw
            assert not reply.done()
            hardware.drained.set_result(0.02)
            assert await reply == "played"
            hardware.heard = loop.create_future()
            hardware.drained = loop.create_future()
            pcm = raw * 18
            player: ReadbackPlayer = phone
            readback = asyncio.ensure_future(player.play_readback(clip.call, pcm, 24000))
            assert await hardware.heard == Audio(pcm, 24000)
            assert not readback.done()
            hardware.drained.set_result(len(pcm) / 48000)
            assert await readback
            assert await phone.play_for(clip.call, b"\x00\x20" * 2400)
            await hardware.cue
    finally:
        for task in tasks:
            await cancel_and_wait(task)
            if task.done() and not task.cancelled():
                task.result()
        await hub.stop()
        await endpoint.close()
    assert hardware.capture is None


async def test_mac_settings_selects_the_live_speaker_over_the_existing_gallery(tmp_path: Path) -> None:
    from test_gallerypage import TOKEN, Desk, Listening, Own, Speaker, Voicing

    from hands.daemon.soundsettings import live_choice
    from hands.virtualclock import VirtualClock
    from hands.voice.gallerypage import Gallery, gallery_routes
    from hands.voice.modelswitch import Switches
    from hands.voice.voicechoice import Voice
    from hands.voice.wakeword import HEY_HANDS

    home = Home(tmp_path, application=True)
    clock = VirtualClock()
    voices = Voicing()
    gallery = Gallery(voices, Listening(), Desk(), Own(), Switches(Speaker(clock)), HEY_HANDS)
    app = web.Application()
    _ = app.add_routes(gallery_routes(clock, gallery, TOKEN, lambda _: None))
    server = TestServer(app, host="127.0.0.1", scheme="https")
    endpoint: Endpoint = server
    await endpoint.start_server(ssl=server_context(*own_certificate(SYSTEM, home)))
    try:
        assert server.port
        await live_choice(home, TOKEN, Voice("alba"), server.port)
        assert voices.speaking_in() == "alba" and voices.used_asked == ["alba"]
    finally:
        await endpoint.close()
