"""A daemon with no voice: hands' own launch, restart, session sweep, and heartbeat, around a run that only lists sessions.

    python standin_daemon.py <home> [--restarted]

It stands in for `hands run`, which needs a microphone, the event tap's grant, and the speech models, so that a test
can restart a running daemon through the plugin, or by editing its settings, and see what the run after it knows. Its
brain's pin is pins.LAID_OUT, whose build is the script in a laid-out home's pinned claude's place, so the start's
preflight, which weighs each edit, passes the home with no Claude Code installed.
"""

import asyncio
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

import pins
from fakemachine import UNMANAGED

from hands.clock import SYSTEM
from hands.daemon.cli import launch
from hands.daemon.config import edited, load
from hands.daemon.starting import Ended, Start, Stop, execv, keep_beating
from hands.sessions import heartbeat
from hands.sessions.audit import AuditLog
from hands.sessions.home import Home
from hands.sessions.kernel import KERNEL
from hands.sessions.liveness import sweep
from hands.sessions.registry import Sessions, unread, untyped
from hands.voice.listening import ListeningModes


def main() -> None:
    home = Home(Path(sys.argv[1]))
    run_start = Start(restarted="--restarted" in sys.argv[2:], clock=SYSTEM)
    heart = heartbeat.Heart(
        home.status, os.getpid(), datetime.now(UTC), heartbeat.HEARTBEAT, kick_watchdog=lambda: None, clock=SYSTEM
    )
    heart.beat("starting", None, 0, listening=False, degraded=())
    audit = AuditLog(home.audit, clock=lambda: datetime.now(UTC))
    settings = load(home)

    async def run(stop: Stop) -> Ended:
        sessions = Sessions(clock=SYSTEM, record=audit.record, typist=untyped, keyboards=unread)
        # As hands' run does before its models load: the sessions already running are listed from the home.
        await sweep(KERNEL, home, sessions, frozenset())
        beating = asyncio.create_task(
            keep_beating(
                lambda: heart.beat("running", None, sessions.live_count(), listening=False, degraded=()),
                heart.period.total_seconds(),
                SYSTEM,
            )
        )
        # As hands' run is once its pipeline has started.
        run_start.ended(audit.record, None)
        await stop.wait()
        beating.cancel()
        return Ended(None, sessions.live_count())

    match asyncio.run(
        launch(
            lambda: run,
            ListeningModes("off"),
            heart,
            lambda: (),
            lambda: edited(home, pins.LAID_OUT, UNMANAGED, {}, audit.record, settings, SYSTEM, period=0.05),
            audit.record,
            run_start,
            SYSTEM,
        )
    ):
        case "quit":
            return
        case "restart":
            execv([sys.executable, __file__, sys.argv[1], "--restarted"])


if __name__ == "__main__":
    main()
