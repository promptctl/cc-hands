"""The listener the brain posts its hooks to: a party of the brain's start (hands.brain.process.start), bound by the
composition root (hands.daemon.cli.entry). [LAW:one-way-deps] apart from the brain's process, so the root binds the real
one without loading Pipecat."""

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass

from hands.sessions.hookconfig import HOOK_EVENT, HOOK_PATH


@dataclass(frozen=True)
class HookListener:
    """Where the brain's hooks are posted: the URL the brain is told to post each to, and what lets go of it as the
    brain stops."""

    url: str
    close: Callable[[], Awaitable[None]]


# What answers a hook the brain posted, by its event and body, with the body its post is answered with: the brain's
# `posted`, once there is a brain.
type Posting = Callable[[str, bytes], Awaitable[Mapping[str, object]]]
# What starts the listener the brain posts its hooks to, each answered by the Posting it is handed once there is one.
# `listen_on_loopback` is the real one.
type Listen = Callable[[asyncio.Future[Posting]], Awaitable[HookListener]]


async def listen_on_loopback(posting: asyncio.Future[Posting]) -> HookListener:
    """The listener the brain posts its hooks to, on loopback, each answered with what the brain's `posted` settles for
    it, once there is a brain: the real Listen."""
    # Imported here, so the root binds it without loading aiohttp's server: `hands tmux-status` answers on every
    # refresh of tmux's status line.
    from aiohttp import web

    from hands.sessions.onloopback import on_loopback

    async def hook(request: web.Request) -> web.Response:
        # The event read off the path, so a body hands cannot read is still answered as its hook asks, by the brain,
        # whose record of the hook says it could not be read.
        event, body = request.match_info[HOOK_EVENT], await request.read()
        posted = await asyncio.shield(posting)
        # Shielded: a handler aiohttp cancels leaves the hook to be applied and answered by the brain, which is never
        # refused a hook.
        return web.json_response(await asyncio.shield(asyncio.ensure_future(posted(event, body))))

    app = web.Application()
    _ = app.router.add_post(HOOK_PATH, hook)
    runner = web.AppRunner(app, access_log=None)
    host, port = await on_loopback(runner)
    return HookListener(f"http://{host}:{port}", runner.cleanup)
