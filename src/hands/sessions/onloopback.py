"""A server of hands' own on loopback (hands.core.loopback), on a port the OS picks for it."""

from aiohttp import web

from hands.core import loopback


async def on_loopback(runner: web.BaseRunner) -> tuple[str, int]:
    """[LAW:single-enforcer] the one way hands serves on loopback: `runner` set up and listening on a free port of
    loopback's, and the host and port it is reached at. A runner that could not listen is let go of before what refused
    it is raised."""
    try:
        await runner.setup()
        await web.TCPSite(runner, loopback.HOST, 0).start()
    except BaseException:
        await runner.cleanup()
        raise
    host, port = runner.addresses[0][:2]
    return host, port
