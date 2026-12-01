"""A hands that starts its brain and dies without stopping it: no stop, no cleanup, only the kernel's hangup of the
terminal it held. test_brain.py runs it with the launch pickled on its stdin, in a TMPDIR of the test's own, so what a
dead hands leaves there, the brain's socket dir, goes with the test.

    python brain_dies.py < launch

It prints the pids of the brain's pane's process, its fritter, and the claude that fritter started, then dies once the
test writes a line after the launch, as it does once it has attached a person to the brain where it means to.
"""

import asyncio
import os
import pickle
import sys

from fakemachine import UNMANAGED

from hands.brain.process import Launch, _child_of
from hands.brain.session import BrainSession
from hands.clock import SYSTEM
from hands.daemon import cli
from hands.sessions.audit import Entry


def unrecorded(_entry: Entry) -> None:
    pass


async def main() -> None:
    launch: Launch = pickle.load(sys.stdin.buffer)
    parties = cli.parties_on(UNMANAGED)
    brain = (await cli.brain_start(parties)(launch, BrainSession(launch.session), SYSTEM, unrecorded)).brain
    # Its claude as the processes the brain was started on say, which the test waits to see gone.
    print(brain.pane_pid, brain.pid, _child_of(parties.processes.table(), brain.pid), flush=True)
    _ = sys.stdin.buffer.readline()
    os._exit(0)


asyncio.run(main())
