"""The listener the brain posts its hooks to, as a value (hands.brain.hooklistener.Listen): it binds no socket, so no hook
reaches it, and it keeps the posting each listen was handed and whether it was let go of."""

import asyncio

from hands.brain.hooklistener import HookListener, Posting

# No listener's: nothing is posted to it.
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
