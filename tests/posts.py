"""HTTP posts a test makes to hands' own servers on an aiohttp client with no timeout and no connection kept alive: it
schedules each of those on the loop's clock, which a test that waits on no time must not reach (tests/clockwatch.py).
The suite's own timeout bounds a post (pyproject.toml)."""

import aiohttp


def client_without_timeouts() -> aiohttp.ClientSession:
    """A client that schedules nothing on the loop's clock: no timeout, and no keep-alive, each connection closed once it
    is answered."""
    return aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(), connector=aiohttp.TCPConnector(force_close=True))
