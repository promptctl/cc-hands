"""The listen contract (listencontract.py) held to listen_on_loopback, posted to over HTTP as the brain's Claude Code
posts its hooks: outside, since it binds a socket."""

import asyncio
import json
from collections.abc import Mapping
from typing import cast
from urllib.parse import urlsplit

import pytest
from listencontract import ListenContract

from hands.brain.hooklistener import HookListener, Listen, listen_on_loopback

pytestmark = pytest.mark.outside


class Loopback:
    """The real listener, each hook posted to its URL at the event's path."""

    @property
    def listen(self) -> Listen:
        return listen_on_loopback

    async def post(self, listener: HookListener, event: str, body: bytes) -> Mapping[str, object]:
        # On a stream of the loop's own: an HTTP client keeps bounds of its own on the machine's clock, as aiohttp's
        # does (tests/clockwatch.py), and a post waits on none. Answered whole as the listener closes the connection,
        # which the request asks it to.
        at = urlsplit(listener.url)
        reader, writer = await asyncio.open_connection(at.hostname, at.port)
        try:
            writer.write(f"POST /{event} HTTP/1.1\r\nHost: {at.netloc}\r\nContent-Type: application/json\r\nContent-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode() + body)
            answered = await reader.read()
        finally:
            writer.close()
            await writer.wait_closed()
        head, _, answer = answered.partition(b"\r\n\r\n")
        assert head.startswith(b"HTTP/1.1 200 "), head
        return cast(Mapping[str, object], json.loads(answer))


@pytest.fixture
def world() -> Loopback:
    return Loopback()


class TestListenOnLoopback(ListenContract):
    pass
