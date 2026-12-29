"""The work a registry's sessions are kept current by, as `hands run` and `hands host` each run it: the progress ticker,
the liveness sweep, and the reader of Claude Code's statuses and transcripts.

[LAW:one-source-of-truth] the one list of it, so a hub's sessions and a host's are kept by the same work.
"""

import asyncio

from hands.sessions.home import Home
from hands.sessions.liveness import SWEEP_SECONDS, Discover, keep_sweeping
from hands.sessions.processes import Processes
from hands.sessions.reader import READ_SECONDS, Reader
from hands.sessions.registry import TICK_SECONDS, Sessions


def keeping(
    processes: Processes, home: Home, sessions: Sessions, reader: Reader, discover: Discover | None = None
) -> list[asyncio.Task[None]]:
    """The work begun, each a task that ends only by being cancelled."""
    return [
        asyncio.create_task(sessions.keep_time(TICK_SECONDS), name="the progress ticker"),
        asyncio.create_task(keep_sweeping(processes, home, sessions, SWEEP_SECONDS, discover), name="session sweep"),
        asyncio.create_task(reader.keep_reading(READ_SECONDS), name="the status and transcript reader"),
    ]
