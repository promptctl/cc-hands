"""The doorbell a tmux server rings (tests/tmuxevents.py): it is rung as a session is made or ends, and a wait on it asks tmux."""

import asyncio
import os
import subprocess
from collections.abc import AsyncGenerator, Mapping
from pathlib import Path
from subprocess import PIPE
from typing import Literal

import pytest
from doorbell import Doorbell
from tmuxevents import tmux_events

pytestmark = pytest.mark.outside


@pytest.fixture
async def server(environment: dict[str, str]) -> AsyncGenerator[dict[str, str]]:
    """The environment that reaches the test's own tmux server, under the socket directory conftest gives each test. The
    server is ended whatever the test left in it, by its socket, named outright."""
    yield environment
    socket = Path(environment["TMUX_TMPDIR"]) / f"tmux-{os.getuid()}" / "default"
    # Its status is not read: a server whose last session ended has ended already, and is not there to end.
    await (await asyncio.create_subprocess_exec("tmux", "-S", str(socket), "kill-server", env=environment)).wait()


async def tmux(environment: Mapping[str, str], *arguments: str) -> str:
    """What tmux printed for `arguments`, on the server `environment` reaches; a failure in tmux's words where it refused."""
    ran = await asyncio.create_subprocess_exec("tmux", *arguments, stdout=PIPE, stderr=PIPE, env=environment)
    printed, refused = await ran.communicate()
    assert ran.returncode == 0, refused.decode()
    return printed.decode().strip()


def listed(environment: Mapping[str, str], field: Literal["session_id", "session_name"]) -> list[str]:
    """Each session of the server `environment` reaches, as its `field` says it."""
    ran = subprocess.run(
        ["tmux", "list-sessions", "-F", f"#{{{field}}}"], env=environment, capture_output=True, text=True
    )
    assert ran.returncode == 0, ran.stderr
    return ran.stdout.splitlines()


async def test_a_wait_on_a_session_is_woken_as_the_server_makes_it_and_as_it_ends(server: dict[str, str]) -> None:
    bell = Doorbell()
    async with tmux_events(bell, server):
        _ = await tmux(server, "new-session", "-d", "-s", "made", "sleep 60")
        await bell.until(lambda: "made" in listed(server, "session_name"))
        _ = await tmux(server, "kill-session", "-t", "=made")
        await bell.until(lambda: "made" not in listed(server, "session_name"))


async def test_two_watchers_at_once_watch_from_sessions_of_their_own_each_ended_as_its_block_ends(
    server: dict[str, str],
) -> None:
    # A session of the test's own holds the server up, so each watcher's end is seen as its own session's.
    kept = await tmux(server, "new-session", "-d", "-P", "-F", "#{session_id}", "sleep 60")
    async with tmux_events(Doorbell(), server) as first:
        async with tmux_events(Doorbell(), server) as second:
            during = listed(server, "session_id")
        after_second = listed(server, "session_id")
    # tmux lists each session once: two watchers on one session would list as two, not three.
    assert (sorted(during), sorted(after_second), listed(server, "session_id")) == (
        sorted([kept, first, second]),
        sorted([kept, first]),
        [kept],
    )
