"""The doorbell a tmux server rings (tests/tmuxevents.py): it is rung as a session is made or ends, and a wait on it asks tmux."""

import asyncio
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest
from doorbell import Doorbell
from tmuxevents import tmux_events

pytestmark = pytest.mark.outside


async def test_a_wait_on_a_session_is_woken_as_the_server_makes_it_and_as_it_ends() -> None:
    # A server of the test's own, its socket under a directory of the test's own: short, as a unix socket's path is capped.
    root = Path(tempfile.mkdtemp(prefix="hc-", dir="/tmp"))
    environment = {"PATH": os.environ["PATH"], "TMUX_TMPDIR": str(root), "HOME": str(root), "TERM": "xterm-256color"}

    def listed() -> list[str]:
        ran = subprocess.run(
            ["tmux", "list-sessions", "-F", "#{session_name}"], env=environment, capture_output=True, text=True
        )
        return ran.stdout.split()

    async def tmux(*arguments: str) -> None:
        ran = await asyncio.create_subprocess_exec("tmux", *arguments, env=environment)
        assert await ran.wait() == 0

    bell = Doorbell()
    try:
        async with tmux_events(bell, environment):
            await tmux("new-session", "-d", "-s", "made", "sleep 60")
            await bell.until(lambda: "made" in listed())
            await tmux("kill-session", "-t", "=made")
            await bell.until(lambda: "made" not in listed())
    finally:
        # The server the control client's own session kept: ended whatever the block did.
        await (await asyncio.create_subprocess_exec("tmux", "kill-server", env=environment)).wait()
        shutil.rmtree(root, ignore_errors=True)
