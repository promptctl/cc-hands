"""The listen contract (listencontract.py) held to the fake (fakelistener.py): in `make check`."""

from collections.abc import Mapping

import pytest

from fakelistener import FakeListener
from hands.brain.hooklistener import HookListener, Listen
from listencontract import ListenContract


class Fake:
    """A listener that binds nothing, posted to through its own `post`."""

    def __init__(self) -> None:
        self.fake = FakeListener()

    @property
    def listen(self) -> Listen:
        return self.fake.listen

    async def post(self, listener: HookListener, event: str, body: bytes) -> Mapping[str, object]:
        return await self.fake.post(event, body)


@pytest.fixture
def world() -> Fake:
    return Fake()


class TestFakeListener(ListenContract):
    pass
