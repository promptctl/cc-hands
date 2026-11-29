"""A hands that starts its brain and dies without stopping it: no stop, no cleanup, only the kernel's hangup of the
terminal it held. test_brain.py runs it with the launch pickled on its stdin, in a TMPDIR of the test's own, so what a
dead hands leaves there, the brain's socket dir, goes with the test.

    python brain_dies.py < launch

It prints the pids of the brain's pane shell, its fritter, and the claude that fritter started, then exits at once.
"""

import asyncio
import os
import pickle
import sys

from hands.brain.process import Launch, _child_of  # pyright: ignore[reportPrivateUsage]
from hands.brain.session import BrainSession
from hands.clock import SYSTEM
from hands.daemon import cli
from hands.sessions.audit import Entry
from hands.sessions.child import SpawnedChildren


def unrecorded(_entry: Entry) -> None:
    pass


async def main() -> None:
    launch: Launch = pickle.load(sys.stdin.buffer)
    started = cli.brain_start(SpawnedChildren(SYSTEM, unrecorded), cli.spawned_pseudoterminals, unrecorded)
    brain = (await started(launch, BrainSession(launch.session))).brain
    print(brain.shell, brain.pid, _child_of(brain.pid), flush=True)
    os._exit(0)


asyncio.run(main())
