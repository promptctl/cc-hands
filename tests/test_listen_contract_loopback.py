"""The listen contract (listencontract.py) held to listen_on_loopback, posted to over HTTP as the brain's Claude Code
posts its hooks: outside, since it binds a socket."""

from collections.abc import Mapping
from typing import cast

import aiohttp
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
        async with aiohttp.ClientSession() as client, client.post(f"{listener.url}/{event}", data=body) as response:
            return cast(Mapping[str, object], await response.json())


@pytest.fixture
def world() -> Loopback:
    return Loopback()


class TestListenOnLoopback(ListenContract):
    pass
