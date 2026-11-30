"""The default tmux server's own word on what changes, for a test that waits on its sessions and clients: a control-mode client
(tmux's interface for a program that follows a server) of a session of its own, whose notifications ring a doorbell.

[LAW:no-ambient-temporal-coupling] a session made or ended and a client attached or gone are tmux's to say, so a wait on one is
woken by tmux saying it and looks again at what it asks tmux; it does not look on a clock (tests/doorbell.py)."""

import asyncio
import os
import uuid
from collections.abc import AsyncGenerator, Mapping
from contextlib import asynccontextmanager
from subprocess import PIPE

from doorbell import Doorbell

# The notifications that move what a test asks tmux for: sessions made or ended, and clients attached to a session or detached
# from one. Pane output and layout, which a control client is sent as well, move none of it.
_RINGING = (b"%sessions-changed", b"%client-session-changed", b"%client-detached")


def users_server() -> dict[str, str]:
    """The environment tmux answers from the server `tmux attach` reaches: a TMUX of the test's own would name another."""
    return {name: value for name, value in os.environ.items() if name != "TMUX"}


@asynccontextmanager
async def tmux_events(bell: Doorbell, environment: Mapping[str, str]) -> AsyncGenerator[None]:
    """`bell` rung as the tmux server `environment` reaches makes or ends a session, or attaches or detaches a client, while
    the block runs. Entered once the control client is attached, so nothing the block does is missed."""
    session = f"hands-test-watch-{uuid.uuid4().hex[:8]}"
    control = await asyncio.create_subprocess_exec(
        "tmux", "-C", "new-session", "-s", session, "sleep 3600", stdin=PIPE, stdout=PIPE, env=dict(environment)
    )
    stdin, stdout = control.stdin, control.stdout
    assert stdin is not None
    assert stdout is not None
    attached = asyncio.Event()

    async def following() -> None:
        async for line in stdout:
            if line.startswith(b"%session-changed"):
                attached.set()
            if line.startswith(_RINGING):
                bell.ring()

    reading = asyncio.create_task(following())
    try:
        await attached.wait()
        yield
    finally:
        # A control client ends as its input does, and leaves the session it made: ended here, and said if it will not end.
        stdin.close()
        await control.wait()
        await reading
        ended = await asyncio.create_subprocess_exec("tmux", "kill-session", "-t", f"={session}", env=dict(environment))
        assert await ended.wait() == 0, f"the watcher's tmux session {session} would not end"
