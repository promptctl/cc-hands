"""The listen contract (listencontract.py) held to listen_on_loopback, posted to over HTTP as the brain's Claude Code
posts its hooks: outside, since it binds a socket."""

from collections.abc import Mapping

import pytest
from listencontract import ListenContract
from posts import hook_posted

from hands.brain.hooklistener import HookListener, Listen, listen_on_loopback

pytestmark = pytest.mark.outside


class Loopback:
    """The real listener, each hook posted to its URL at the event's path."""

    @property
    def listen(self) -> Listen:
        return listen_on_loopback

    async def post(self, listener: HookListener, event: str, body: bytes) -> Mapping[str, object]:
        return await hook_posted(listener.url, event, body)


@pytest.fixture
def world() -> Loopback:
    return Loopback()


class TestListenOnLoopback(ListenContract):
    pass
