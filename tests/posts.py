"""HTTP posts a test makes to hands' own servers on an aiohttp client with no timeout and no connection kept alive: it
schedules each of those on the loop's clock, which a test that waits on no time must not reach (tests/clockwatch.py).
The suite's own timeout bounds a post (pyproject.toml)."""

from collections.abc import Mapping
from typing import cast

import aiohttp

from hands.sessions.hookconfig import hook_url


def client_without_timeouts() -> aiohttp.ClientSession:
    """A client that schedules nothing on the loop's clock: no timeout, and no keep-alive, each connection closed once it
    is answered."""
    return aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(), connector=aiohttp.TCPConnector(force_close=True))


async def hook_posted(listener: str, event: str, body: bytes) -> Mapping[str, object]:
    """A hook of `event` with `body` posted to the brain's hook listener at `listener`, at its URL and as JSON, as the
    brain's hooks post: what the listener answers. Raises OSError where no listener is up to hear it."""
    async with (
        client_without_timeouts() as client,
        client.post(hook_url(listener, event), data=body, headers={"Content-Type": "application/json"}) as answer,
    ):
        assert answer.status == 200, await answer.text()
        return cast(Mapping[str, object], await answer.json())
