"""The doorbell a tmux server rings (tests/tmuxevents.py): it is rung as a session is made or ends, and a wait on it asks tmux."""

import os
from pathlib import Path

import pytest
from conftest import executable
from doorbell import Doorbell
from tmuxevents import tmux_at, tmux_events

pytestmark = pytest.mark.outside


class Raised(Exception):
    """A block's own failure."""


def answered(*arguments: str) -> str:
    """What the test's tmux server printed for `arguments`; a failure in tmux's words where it refused."""
    asked = tmux_at(*arguments)
    assert asked.returncode == 0, asked.stderr
    return asked.stdout.strip()


def listed() -> list[str]:
    """The id of each session on the test's tmux server."""
    return answered("list-sessions", "-F", "#{session_id}").splitlines()


async def test_a_wait_on_a_session_is_woken_as_the_server_makes_it_and_as_it_ends() -> None:
    bell = Doorbell()
    async with tmux_events(bell):
        made = answered("new-session", "-d", "-P", "-F", "#{session_id}", "sleep 60")
        await bell.until(lambda: made in listed())
        _ = answered("kill-session", "-t", made)
        await bell.until(lambda: made not in listed())


async def test_two_watchers_at_once_watch_from_sessions_of_their_own_each_ended_as_its_block_ends() -> None:
    bell = Doorbell()
    # A watcher of the test's own holds the server up, and is rung as tmux ends each other watcher's session.
    async with tmux_events(bell) as held:
        async with tmux_events(Doorbell()) as first:
            async with tmux_events(Doorbell()) as second:
                during = listed()
            await bell.until(lambda: second not in listed())
            after_second = listed()
        await bell.until(lambda: listed() == [held])
    # tmux lists each session once: two watchers on one session would list as two, not three.
    assert (sorted(during), sorted(after_second)) == (sorted([held, first, second]), sorted([held, first]))


async def test_a_block_that_fails_fails_with_its_own_failure_and_its_watchers_session_ends() -> None:
    bell = Doorbell()
    async with tmux_events(bell) as held:
        with pytest.raises(Raised):
            async with tmux_events(Doorbell()):
                raise Raised
        await bell.until(lambda: listed() == [held])


async def test_a_watcher_tmux_refuses_fails_its_entry_in_tmuxs_own_words(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A tmux that makes the session and refuses its option, written as tmux's control mode writes each reply, and a
    # notification between them.
    tmux = executable(
        tmp_path / "tmux",
        "#!/bin/sh\n"
        "printf '%%begin 1 1 0\\n$0\\n%%end 1 1 0\\n%%sessions-changed\\n'\n"
        "printf '%%begin 1 2 0\\ninvalid option: destroy-unattached\\n%%error 1 2 0\\n%%exit\\n'\n",
    )
    monkeypatch.setenv("PATH", f"{tmux.parent}{os.pathsep}{os.environ['PATH']}")
    with pytest.raises(
        AssertionError, match="refused the watcher's control client: invalid option: destroy-unattached"
    ):
        async with tmux_events(Doorbell()):
            pass
