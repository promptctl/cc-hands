"""The listener the brain posts its hooks to, as a value (hands.brain.hooklistener.Listen): it binds no socket, so a hook
reaches it only through `post`, and it keeps the posting each listen was handed and whether it was let go of.
tests/listencontract.py holds it to listen_on_loopback."""

import asyncio
from collections.abc import Mapping

from hands.brain.hooklistener import HookListener, Posting

# No listener's: nothing is posted to it but through `post`.
URL = "http://127.0.0.1:9"


class FakeListener:
    """A Listen that binds nothing: each posting it was handed kept in `postings`, oldest first, and whether it was let
    go of in `let_go`."""

    def __init__(self) -> None:
        self.postings: list[asyncio.Future[Posting]] = []
        self.let_go = False

    async def listen(self, posting: asyncio.Future[Posting]) -> HookListener:
        self.postings.append(posting)
        return HookListener(URL, self.close)

    async def close(self) -> None:
        self.let_go = True

    async def post(self, event: str, body: bytes) -> Mapping[str, object]:
        """A hook of `event` posted with `body`, as the brain's Claude Code posts one: answered with what the posting the
        listener was handed answers it with, once there is one. ConnectionRefusedError where no listener is up."""
        if not self.postings or self.let_go:
            raise ConnectionRefusedError(f"no listener is up at {URL}")
        posted = await asyncio.shield(self.postings[-1])
        return await posted(event, body)
