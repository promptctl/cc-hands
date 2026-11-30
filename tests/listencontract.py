"""The contract every Listen keeps, run against the fake (test_listen_contract.py) and listen_on_loopback, posted to over
loopback (test_listen_contract_loopback.py): a hook posted to the listener is answered with what the posting it was
handed answers it with, handed the hook's event and body; and a listener let go of hears no more hooks."""

import asyncio
from collections.abc import Mapping
from typing import Protocol

import pytest

from hands.brain.hooklistener import HookListener, Listen, Posting

# A hook, as the brain's Claude Code posts one, and the answer the brain gives it.
EVENT, BODY, ANSWER = "pre_tool_use", b'{"tool_name": "Edit"}', {"hookSpecificOutput": {"permissionDecision": "allow"}}


class World(Protocol):
    """A Listen, and the way a hook is posted to a listener it started."""

    @property
    def listen(self) -> Listen: ...

    async def post(self, listener: HookListener, event: str, body: bytes) -> Mapping[str, object]:
        """Post a hook of `event` with `body` to `listener`, as the brain's Claude Code posts one: what it is answered
        with. Raises OSError where no listener is up to hear it."""
        ...


class ListenContract:
    """Subclassed with a `world` fixture of the World under test."""

    async def test_a_hook_posted_is_answered_with_what_the_posting_answers_it_with_handed_its_event_and_body(
        self, world: World
    ) -> None:
        heard: list[tuple[str, bytes]] = []

        async def posted(event: str, body: bytes) -> Mapping[str, object]:
            heard.append((event, body))
            return ANSWER

        posting: asyncio.Future[Posting] = asyncio.get_running_loop().create_future()
        listener = await world.listen(posting)
        try:
            posting.set_result(posted)
            assert (await world.post(listener, EVENT, BODY), heard) == (ANSWER, [(EVENT, BODY)])
        finally:
            await listener.close()

    async def test_a_listener_let_go_of_hears_no_more_hooks(self, world: World) -> None:
        posting: asyncio.Future[Posting] = asyncio.get_running_loop().create_future()
        listener = await world.listen(posting)
        await listener.close()
        with pytest.raises(OSError, match=r"no listener is up|Cannot connect to host"):
            await world.post(listener, EVENT, BODY)
