"""The listen contract (listencontract.py) held to listen_on_loopback, posted to over HTTP as the brain's Claude Code
posts its hooks: outside, since it binds a socket."""

import json
from collections.abc import Mapping

import aiohttp
import pytest
from listencontract import ListenContract
from posts import client_without_timeouts

from hands.brain.hooklistener import HookListener, Listen, listen_on_loopback
from hands.sessions.hookconfig import hook_url

pytestmark = pytest.mark.outside


class Loopback:
    """The real listener, each hook posted to its URL at the event's path."""

    @property
    def listen(self) -> Listen:
        return listen_on_loopback

    async def post(self, listener: HookListener, event: str, body: bytes) -> Mapping[str, object]:
        try:
            async with (
                client_without_timeouts() as client,
                client.post(
                    hook_url(listener.url, event), data=body, headers={"Content-Type": "application/json"}
                ) as answer,
            ):
                read = await answer.read()
        except aiohttp.ClientConnectorError as unreached:
            # Why the listener could not be reached, which aiohttp wraps: raised as itself, so a closed listener's
            # refusal is a ConnectionRefusedError.
            raise unreached.os_error from unreached
        assert answer.status == 200, read
        # [LAW:parse-dont-validate] a hook is answered with a JSON object, which the brain's Claude Code reads its
        # decision from: any other answer fails here, naming what was answered.
        match json.loads(read):
            case dict() as answered:
                return answered
            case other:
                raise AssertionError(f"the listener answered {other!r}, which is no JSON object")


@pytest.fixture
def world() -> Loopback:
    return Loopback()


class TestListenOnLoopback(ListenContract):
    pass
