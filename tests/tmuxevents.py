"""A tmux server's own word on what changes, for a test that waits on its sessions and clients: a control-mode client
(tmux's interface for a program that follows a server) of a session of its own, whose notifications ring a doorbell.

[LAW:no-ambient-temporal-coupling] a session made or ended and a client attached or gone are tmux's to say, so a wait on one is
woken by tmux saying it and looks again at what it asks tmux; it does not look on a clock (tests/doorbell.py)."""

import asyncio
import subprocess
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from subprocess import PIPE

from doorbell import Doorbell

from hands.sessions.tmux import says_no_server, says_no_session

# What tmux's client says when the server it asks exits before it answers, as a server does once its last session has
# ended (tmux 3.8): "server exited", or "server exited unexpectedly" where the server goes without a word.
_SERVER_EXITED = "server exited"

# The notifications that move what a test asks tmux for: sessions made or ended, and clients attached to a session or detached
# from one. Pane output and layout, which a control client is sent as well, move none of it.
_RINGING = (b"%sessions-changed", b"%client-session-changed", b"%client-detached")


def tmux_at(*arguments: str) -> subprocess.CompletedProcess[str]:
    """What the test's tmux server answers `arguments` with: the default server of the environment conftest gives the test,
    the one `tmux attach` reaches."""
    return subprocess.run(["tmux", *arguments], capture_output=True, text=True)


def server_gone(err: str) -> bool:
    """Whether tmux's answer says the server it asked holds nothing any more: none listens there, or it exited as it was
    asked. Where a test made the server, a session of its own being the last to end is what ends it."""
    return says_no_server(err.encode()) or err.startswith(_SERVER_EXITED)


def session_gone(session: str) -> bool:
    """Whether the test's tmux server holds no session named `session`, by tmux's own word for it: none by that name, or
    no server, which no session outlives. Any other answer fails the test, saying it, so a session is never taken for
    gone when tmux could not be asked."""
    asked = tmux_at("has-session", "-t", f"={session}")
    if asked.returncode == 0:
        return False
    if says_no_session(asked.stderr.encode()) or server_gone(asked.stderr):
        return True
    raise AssertionError(f"tmux could not say whether {session} is gone: {asked.stderr!r}")


@asynccontextmanager
async def tmux_events(bell: Doorbell) -> AsyncGenerator[str]:
    """`bell` rung as the test's tmux server makes or ends a session, or attaches or detaches a client, while the block runs.
    Entered once the control client is attached, so nothing the block does is missed, with the id of the session it watches
    from.

    [LAW:one-source-of-truth] tmux names that session, by an id unique on its server whoever else asks for one, and tmux
    ends it as its control client goes (destroy-unattached), however the block ends: its end waits on no id reaching the
    test. tmux ends it once the client has gone, after the block, so a test that asks for the end waits on a bell for it."""
    control = await asyncio.create_subprocess_exec(
        *("tmux", "-C", "new-session", "-P", "-F", "#{session_id}", "sleep 3600"),
        *(";", "set-option", "destroy-unattached", "on"),
        stdin=PIPE,
        stdout=PIPE,
        # stderr is the test's own: what tmux says before control mode starts, a socket it cannot reach, is in its report.
    )
    stdin, stdout = control.stdin, control.stdout
    assert stdin is not None
    assert stdout is not None
    replied = asyncio.create_task(_replied(stdout))
    reading = asyncio.create_task(_rung(replied, stdout, bell))
    try:
        yield await replied
    finally:
        # A control client ends as its input does.
        stdin.close()
        await control.wait()
        await reading


async def _replied(stdout: asyncio.StreamReader) -> str:
    """The id `new-session` replies with, once `set-option` has replied as well, so that the block runs on a session tmux
    ends as its client goes."""
    session = await _reply(stdout)
    _ = await _reply(stdout)
    return session.strip()


async def _reply(stdout: asyncio.StreamReader) -> str:
    """What the control client's next command printed, which tmux writes between `%begin` and `%end`; a refusal, which it
    writes between `%begin` and `%error`, fails the entry in tmux's words."""
    async for line in stdout:
        if line.startswith(b"%begin"):
            break
    printed = b""
    async for line in stdout:
        if line.startswith(b"%end"):
            return printed.decode()
        if line.startswith(b"%error"):
            raise AssertionError(f"tmux refused the watcher's control client: {printed.decode()}")
        printed += line
    raise AssertionError("the watcher's tmux control client ended before it replied")


async def _rung(replied: asyncio.Task[str], stdout: asyncio.StreamReader, bell: Doorbell) -> None:
    """`bell` rung on each notification that moves what a test asks tmux for, read once the replies have been."""
    _ = await replied
    async for line in stdout:
        if line.startswith(_RINGING):
            bell.ring()
