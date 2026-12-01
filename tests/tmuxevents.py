"""A tmux server's own word on what changes, for a test that waits on its sessions and clients: a control-mode client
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
    session it watches from, which is ended as the block ends."""
    session = await _made(environment)
    try:
        async with _following(session, bell, environment):
            yield session
    except BaseException as failed:
        # The block's own failure is the one raised, with its session's noted on it.
        if (unended := await _ended(session, environment)) is not None:
            failed.add_note(unended)
        raise
    if (unended := await _ended(session, environment)) is not None:
        raise AssertionError(unended)


async def _made(environment: Mapping[str, str]) -> str:
    """The id of the session tmux makes for the watcher, as tmux prints it.

    [LAW:one-source-of-truth] tmux names it, by an id unique on its server whoever else asks for a session: no name is
    made up here, and the session is known, so ended, from the moment it exists."""
    made = await asyncio.create_subprocess_exec(
        "tmux",
        "new-session",
        "-d",
        "-P",
        "-F",
        "#{session_id}",
        "sleep 3600",
        stdout=PIPE,
        stderr=PIPE,
        env=dict(environment),
    )
    printed, refused = await made.communicate()
    assert made.returncode == 0, f"tmux would not make the watcher's session: {refused.decode()}"
    return printed.decode().strip()


async def _ended(session: str, environment: Mapping[str, str]) -> str | None:
    """End the watcher's session: None once tmux has, or why it would not."""
    ended = await asyncio.create_subprocess_exec(
        "tmux", "kill-session", "-t", session, stderr=PIPE, env=dict(environment)
    )
    _, refused = await ended.communicate()
    return None if ended.returncode == 0 else f"the watcher's tmux session {session} would not end: {refused.decode()}"


@asynccontextmanager
async def _following(session: str, bell: Doorbell, environment: Mapping[str, str]) -> AsyncGenerator[None]:
    """`bell` rung by a control client of `session` while the block runs, which is entered once the client is attached."""
    control = await asyncio.create_subprocess_exec(
        "tmux", "-C", "attach-session", "-t", session, stdin=PIPE, stdout=PIPE, stderr=PIPE, env=dict(environment)
    )
    stdin, stdout, stderr = control.stdin, control.stdout, control.stderr
    assert stdin is not None
    assert stdout is not None
    assert stderr is not None
    try:
        await _attached(stdout, stderr)
    except BaseException:
        # A control client ends as its input does: one that never attached as well, before the failure goes up.
        stdin.close()
        await control.wait()
        raise
    reading = asyncio.create_task(_rung(stdout, bell))
    try:
        yield
    finally:
        stdin.close()
        await control.wait()
        await reading


async def _attached(stdout: asyncio.StreamReader, stderr: asyncio.StreamReader) -> None:
    """Returns once the control client says the session it attached to, read before the block so that a client that ends
    first, or a line that cannot be read, fails the entry itself, in tmux's words."""
    async for line in stdout:
        if line.startswith(b"%session-changed"):
            return
    raise AssertionError(f"the watcher's tmux control client ended unattached: {(await stderr.read()).decode()}")


async def _rung(stdout: asyncio.StreamReader, bell: Doorbell) -> None:
    async for line in stdout:
        if line.startswith(_RINGING):
            bell.ring()
