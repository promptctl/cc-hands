"""A server of hands' own on loopback (hands.core.loopback), on a port of its own or one the OS picks for it."""

from aiohttp import web

from hands.core import loopback
from hands.sessions.bound import bound


async def on_loopback(runner: web.BaseRunner, port: int = 0) -> tuple[str, int]:
    """[LAW:single-enforcer] the one way hands serves on loopback: `runner` set up and listening on loopback's `port`, a
    free one where it is 0, and the host and port it is reached at. A runner that could not listen is let go of before
    what refused it is raised."""
    try:
        await runner.setup()
        await web.TCPSite(runner, loopback.HOST, port).start()
    except BaseException:
        await runner.cleanup()
        raise
    return bound(runner)[0]
