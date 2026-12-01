"""A hands that arms the lifeline of its brain's session and dies before it asks tmux for the session: no stop, no
cleanup, only the kernel's hangup of the terminal it held. test_brain.py runs it on the brain's workspace, with where the
lifeline writes its stderr and the command it ends the session with.

    python lifeline_dies.py <workspace> <err> <ends>...

It prints a line once the lifeline has said its trap is set, then dies once the test writes one.
"""

import asyncio
import os
import sys
from pathlib import Path

from hands.brain import lifeline
from hands.clock import SYSTEM
from hands.sessions.child import SpawnedChildren
from hands.sessions.pseudoterminal import SpawnedPseudoterminals
from hands.sessions.tmux import OPEN_SECONDS


async def main(workspace: Path, err: Path, ends: list[str]) -> None:
    terminals = SpawnedPseudoterminals(SpawnedChildren(SYSTEM, lambda _: None))
    _ = await lifeline.started(SYSTEM, terminals, workspace, err, ends, OPEN_SECONDS, workspace, dict(os.environ))
    print("armed", flush=True)
    _ = sys.stdin.buffer.readline()
    os._exit(0)


asyncio.run(main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]))
