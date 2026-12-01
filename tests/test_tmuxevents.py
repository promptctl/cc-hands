"""The doorbell a tmux server rings (tests/tmuxevents.py): it is rung as a session is made or ends, and a wait on it asks tmux."""

import asyncio
import os
import shutil
import subprocess
import tempfile
from collections.abc import AsyncGenerator, Mapping
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
from doorbell import Doorbell
from tmuxevents import tmux_events

pytestmark = pytest.mark.outside


@asynccontextmanager
async def own_server() -> AsyncGenerator[dict[str, str]]:
    """The environment that reaches a tmux server of the test's own, its socket under a directory of the test's own:
    short, as a unix socket's path is capped. The server is ended whatever the block did."""
    root = Path(tempfile.mkdtemp(prefix="hc-", dir="/tmp"))
    environment = {"PATH": os.environ["PATH"], "TMUX_TMPDIR": str(root), "HOME": str(root), "TERM": "xterm-256color"}
    try:
        yield environment
    finally:
        # A server ends with its last session: each the block left is ended.
        for session in listed(environment, "session_id"):
            ended = await asyncio.create_subprocess_exec("tmux", "kill-session", "-t", session, env=environment)
            _ = await ended.wait()
        shutil.rmtree(root, ignore_errors=True)


def listed(environment: Mapping[str, str], field: str) -> list[str]:
    """Each session of the server `environment` reaches, as its `field` names it; none once the server has ended."""
    ran = subprocess.run(
        ["tmux", "list-sessions", "-F", f"#{{{field}}}"], env=environment, capture_output=True, text=True
    )
    return ran.stdout.split()


async def test_a_wait_on_a_session_is_woken_as_the_server_makes_it_and_as_it_ends() -> None:
    async def tmux(*arguments: str) -> None:
        ran = await asyncio.create_subprocess_exec("tmux", *arguments, env=environment)
        assert await ran.wait() == 0

    bell = Doorbell()
    async with own_server() as environment, tmux_events(bell, environment):
        await tmux("new-session", "-d", "-s", "made", "sleep 60")
        await bell.until(lambda: "made" in listed(environment, "session_name"))
        await tmux("kill-session", "-t", "=made")
        await bell.until(lambda: "made" not in listed(environment, "session_name"))


async def test_two_watchers_at_once_watch_from_sessions_of_their_own_each_ended_as_its_block_ends() -> None:
    async with own_server() as environment, tmux_events(Doorbell(), environment) as first:
        async with tmux_events(Doorbell(), environment) as second:
            both = listed(environment, "session_id")
        assert (first != second, first in both, second in both, listed(environment, "session_id")) == (
            True,
            True,
            True,
            [first],
        )
