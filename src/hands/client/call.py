"""A native client uses the hub's authenticated, ordered WebRTC call."""

import asyncio
import ssl
from collections.abc import Awaitable, Callable, Coroutine
from contextlib import AbstractAsyncContextManager, AbstractContextManager, AsyncExitStack
from typing import Literal, Protocol, cast, overload

import aiohttp
from aiortc import RTCConfiguration, RTCPeerConnection, RTCSessionDescription
from av import AudioFrame, AudioResampler

from hands.client.controller import Audio, Controller, Play, Recognize, Render
from hands.client.pairing import Pairing
from hands.clock import Clock
from hands.core.bearer import bearer
from hands.sessions.payload import Payload
from hands.tasks import cancel_and_wait
from hands.voice.clips import RATE
from hands.voice.callprotocol import FRAME_SECS, Claim, silence_message
from hands.voice.pushtotalk import KeyEvent


class DataChannel(Protocol):
    @overload
    def on(self, event: Literal["open", "close"], callback: Callable[[], None], /) -> object: ...
    @overload
    def on(self, event: Literal["message"], callback: Callable[[object], None], /) -> object: ...
    def send(self, data: str | bytes, /) -> None: ...


class Track(Protocol):
    def recv(self) -> Awaitable[AudioFrame]: ...


class Peer(Protocol):
    @property
    def localDescription(self) -> RTCSessionDescription: ...
    @property
    def connectionState(self) -> str: ...
    @overload
    def on(self, event: Literal["track"], callback: Callable[[Track], None], /) -> object: ...
    @overload
    def on(self, event: Literal["connectionstatechange"], callback: Callable[[], None], /) -> object: ...
    def createDataChannel(self, label: str, *, ordered: bool) -> DataChannel: ...
    def addTransceiver(self, kind: str, /, *, direction: str) -> object: ...
    def createOffer(self) -> Awaitable[RTCSessionDescription]: ...
    def setLocalDescription(self, description: RTCSessionDescription, /) -> Awaitable[None]: ...
    def setRemoteDescription(self, description: RTCSessionDescription, /) -> Awaitable[None]: ...
    def close(self) -> Awaitable[None]: ...


class Devices(Protocol):
    def play(self, audio: Audio) -> Awaitable[float]: ...
    def microphone(self, capture: Callable[[bytes], None]) -> AbstractContextManager[Callable[[], None]]: ...
    def downlink(self, rate: int) -> AbstractContextManager[Callable[[bytes], None]]: ...


class Closes(Protocol):
    def close(self) -> Awaitable[None]: ...


class Body(Protocol):
    def read(self) -> Awaitable[bytes]: ...


async def receive(track: Track, output: Callable[[bytes], None]) -> None:
    converter = AudioResampler(format="s16", layout="mono", rate=RATE)
    while True:
        frame = await track.recv()
        for chunk in converter.resample(frame):
            output(chunk.to_ndarray().tobytes())


def settle(future: asyncio.Future[None]) -> None:
    if not future.done():
        future.set_result(None)


async def call(
    pairing: Pairing,
    device: str,
    page: str,
    claim: Claim,
    trusted: ssl.SSLContext,
    clock: Clock,
    devices: Devices | None,
    keys: Callable[[Clock, Callable[[KeyEvent], None]], AbstractAsyncContextManager[None]],
    recognize: Recognize | None,
    render: Render | None,
    status: Callable[[str], None],
) -> None:
    loop = asyncio.get_running_loop()
    opened: asyncio.Future[None] = loop.create_future()
    ended: asyncio.Future[None] = loop.create_future()
    track: asyncio.Future[Track] = loop.create_future()
    peer = cast(Peer, RTCPeerConnection(RTCConfiguration(iceServers=[])))
    channel = peer.createDataChannel("talk", ordered=True)
    _ = channel.on("open", lambda: settle(opened))
    _ = channel.on("close", lambda: settle(ended))
    _ = peer.on("track", lambda incoming: track.set_result(incoming))

    def changed() -> None:
        if peer.connectionState in ("failed", "closed", "disconnected"):
            settle(ended)

    _ = peer.on("connectionstatechange", changed)
    async with AsyncExitStack() as stack:
        _ = stack.push_async_callback(peer.close)
        _ = peer.addTransceiver("audio", direction="recvonly")
        async with clock.timeout(25):
            await peer.setLocalDescription(await peer.createOffer())
            offer = {
                "gesture": "arm",
                "readback": "pcm",
                "type": "offer",
                "sdp": peer.localDescription.sdp,
                "device": device,
                "page": page,
                "claim": claim,
                "rate": RATE,
                "recognition": "client" if recognize else "hub",
                "playback": "retirable" if render else "hub",
            }
            async with aiohttp.ClientSession(headers={"Authorization": bearer(pairing.token)}) as client:
                async with client.post(
                    pairing.origin + "/offer", json=offer, ssl=trusted, allow_redirects=False
                ) as response:
                    if response.status == 409:
                        raise RuntimeError("Another device has the call. Choose Connect to take it.")
                    if response.status == 401 and (recovery := pairing.recovery) is not None:
                        raise RuntimeError(recovery)
                    if response.status != 200:
                        raise RuntimeError(f"The hub refused the call (HTTP {response.status}).")
                    body: Body = response
                    answer = Payload.parse(await body.read())
            async def unavailable(_audio: Audio) -> float:
                return 0.0

            play: Play = devices.play if devices else unavailable
            controller = Controller(
                clock,
                channel.send,
                recognize if answer.optional_text("recognition") == "client" else None,
                render if answer.optional_text("playback") == "retirable" else None,
                play,
                status,
                answer.optional_text("gesture") == "arm",
            )
            closer: Closes = controller
            _ = stack.push_async_callback(closer.close)

            def message(frame: object) -> None:
                if isinstance(frame, str):
                    controller.message(Payload.parse(frame.encode()).fields)

            _ = channel.on("message", message)
            await peer.setRemoteDescription(RTCSessionDescription(answer.text("sdp"), answer.text("type")))
            await opened
            incoming = await track
        if devices is None:
            # The installed app can verify its connection without requesting device permissions.
            return
        output = stack.enter_context(devices.downlink(RATE))
        hearing: Coroutine[object, object, None] = receive(incoming, output)
        listening = asyncio.create_task(hearing)

        async def stop_listening() -> None:
            await cancel_and_wait(listening)

        stopping: Callable[[], Awaitable[None]] = stop_listening
        _ = stack.push_async_callback(stopping)
        healthy = stack.enter_context(devices.microphone(controller.microphone))

        def check_input() -> bool:
            try:
                healthy()
            except RuntimeError as error:
                controller.input_lost()
                status(str(error))
                settle(ended)
                return False
            return True

        def key_event(event: KeyEvent) -> None:
            if check_input():
                controller.key_event(event)

        async with keys(clock, key_event):
            status(
                f"Connected to {pairing.origin} · hold Right Shift to talk. "
                f"Recognition on {'Mac' if controller.recognize else 'hub'}, speech on {'Mac' if controller.render else 'hub'}."
            )
            silence = silence_message(RATE // 50)
            while not ended.done() and check_input():
                if listening.done():
                    listening.result()
                    break
                if controller.recognize or controller.current is None:
                    channel.send(silence)
                await clock.sleep(FRAME_SECS)
        if controller.live:
            status("Call ended.")
