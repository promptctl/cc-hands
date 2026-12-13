"""Speak locally for a call-scoped reply from an installed Linux hub in verify-linux-hub.sh."""

import asyncio
from asyncio import run, sleep
from collections.abc import Awaitable, Callable, Coroutine
from typing import Literal, Protocol, overload
import json
import os
import ssl
from pathlib import Path

import aiohttp
from aiortc import RTCConfiguration, RTCPeerConnection, RTCSessionDescription

from hands.clock import SYSTEM
from hands.core.bearer import bearer
from hands.sessions.home import Home
from hands.sessions.payload import Payload
from hands.voice.callprotocol import silence_message
from hands.voice.phoneaddress import PHONE_PORT, phone_token


class DataChannel(Protocol):
    @overload
    def on(self, event: Literal["open"], callback: Callable[[], None], /) -> object: ...
    @overload
    def on(self, event: Literal["message"], callback: Callable[[object], None], /) -> object: ...
    def send(self, data: str, /) -> None: ...


class Peer(Protocol):
    @property
    def localDescription(self) -> RTCSessionDescription: ...
    def createDataChannel(self, label: str, *, ordered: bool) -> DataChannel: ...
    def addTransceiver(self, kind: str, /, *, direction: str) -> object: ...
    def createOffer(self) -> Awaitable[RTCSessionDescription]: ...
    def setLocalDescription(self, description: RTCSessionDescription, /) -> Awaitable[None]: ...
    def setRemoteDescription(self, description: RTCSessionDescription, /) -> Awaitable[None]: ...
    def close(self) -> Awaitable[None]: ...


class Body(Protocol):
    def read(self) -> Awaitable[bytes]: ...


async def check(home: Home, peer: Peer) -> None:
    address = f"https://127.0.0.1:{PHONE_PORT}"
    trusted = ssl.create_default_context(cafile=home.phone / "own.crt")
    channel = peer.createDataChannel("talk", ordered=True)
    opened: asyncio.Future[None] = asyncio.get_running_loop().create_future()
    answered: asyncio.Future[None] = asyncio.get_running_loop().create_future()
    _ = channel.on("open", lambda: opened.set_result(None))

    def received(message: object) -> None:
        if isinstance(message, str) and message.startswith("{"):
            fields = Payload.parse(message.encode())
            if fields.fields.get("kind") == "speak":
                channel.send(json.dumps({"kind": "played", "utterance": fields.text("utterance"), "seconds": 1.0}))
                if fields.text("text").strip() == "The lighthouse is ready." and not answered.done():
                    answered.set_result(None)

    _ = channel.on("message", received)

    async def keep_alive() -> None:
        while True:
            channel.send(silence_message(320))
            await sleep(0.02)

    try:
        _ = peer.addTransceiver("audio", direction="recvonly")
        await peer.setLocalDescription(await peer.createOffer())
        offer = {
            "type": "offer",
            "sdp": peer.localDescription.sdp,
            "device": "integration-browser",
            "page": "Linux hub integration",
            "rate": 16000,
            "claim": "take",
            "synthesis": "client",
        }
        async with aiohttp.ClientSession(headers={"Authorization": bearer(phone_token(SYSTEM, home))}) as client:
            async with client.post(address + "/offer", json=offer, ssl=trusted) as response:
                response.raise_for_status()
                answer = await parse(response)
            await peer.setRemoteDescription(RTCSessionDescription(answer.text("sdp"), answer.text("type")))
            await opened
            async with asyncio.TaskGroup() as group:
                sending: Coroutine[object, object, None] = keep_alive()
                heartbeat = group.create_task(sending)
                try:
                    async with client.post(
                        address + "/conversation/typed",
                        ssl=trusted,
                        json={"text": "Please report on the lighthouse.", "call": answer.text("call")},
                    ) as response:
                        response.raise_for_status()
                    await answered
                    print("The installed hub returned the expected answer to the originating call.")
                finally:
                    _ = heartbeat.cancel()
    finally:
        await peer.close()


async def parse(body: Body) -> Payload:
    return Payload.parse(await body.read())


async def main() -> None:
    async with asyncio.timeout(45):
        await check(Home(Path(os.environ["HANDS_HOME"])), RTCPeerConnection(RTCConfiguration(iceServers=[])))


if __name__ == "__main__":
    checking: Coroutine[object, object, None] = main()
    run(checking)
