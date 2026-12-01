"""The default tmux server's own word on what changes, for a test that waits on its sessions and clients: a control-mode client
(tmux's interface for a program that follows a server) of a session of its own, whose notifications ring a doorbell.

[LAW:no-ambient-temporal-coupling] a session made or ended and a client attached or gone are tmux's to say, so a wait on one is
woken by tmux saying it and looks again at what it asks tmux; it does not look on a clock (tests/doorbell.py)."""

import asyncio
import os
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
async def tmux_events(bell: Doorbell, environment: Mapping[str, str]) -> AsyncGenerator[str]:
    """`bell` rung as the tmux server `environment` reaches makes or ends a session, or attaches or detaches a client, while
    the block runs. Entered once the control client is attached, so nothing the block does is missed, with the id of the
    session it watches from."""
    # [LAW:one-source-of-truth] tmux names the session, and its id is unique on its server whoever else watches it: no
    # name is made up here.
    control = await asyncio.create_subprocess_exec(
        "tmux", "-C", "new-session", "sleep 3600", stdin=PIPE, stdout=PIPE, env=dict(environment)
    )
    stdin, stdout = control.stdin, control.stdout
    assert stdin is not None
    assert stdout is not None
    attached: asyncio.Future[str] = asyncio.get_running_loop().create_future()

    async def following() -> None:
        async for line in stdout:
            # Its own session, as tmux says it as the client attaches: `%session-changed $<id> <name>`.
            if line.startswith(b"%session-changed") and not attached.done():
                attached.set_result(line.split()[1].decode())
            if line.startswith(_RINGING):
                bell.ring()
        if not attached.done():
            # [LAW:no-silent-failure] a client that ends unattached ends the wait for it, saying so, and never hangs it.
            attached.set_exception(AssertionError("the watcher's tmux control client ended before it attached"))

    reading = asyncio.create_task(following())
    try:
        session = await attached
        try:
            yield session
        finally:
            # A control client leaves the session it made: ended here, which ends the client, and said if it will not end.
            ended = await asyncio.create_subprocess_exec("tmux", "kill-session", "-t", session, env=dict(environment))
            assert await ended.wait() == 0, f"the watcher's tmux session {session} would not end"
    finally:
        stdin.close()
        await control.wait()
        await reading
