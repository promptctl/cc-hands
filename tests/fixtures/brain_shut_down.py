"""Loops that end as the brain starts, as the daemon's shutdown ends its loop wherever the brain's launch is: asyncio.run
cancels every task at once, the launch's included. test_brain.py runs it with the launch pickled on its stdin.

    python brain_shut_down.py < launch

Each loop is ended a tick later than the one before, so one ends in the tick the brain is spawned in, which no step in
time is sure to hit; then a tenth of a second later each time, so others end past the spawn: in the launch's own stop of
what it spawned, or in the stop of the brain it started, as the daemon stops the brain it holds. Each loop that closed
with nothing it started left prints a line: the ticks and seconds it ended at, and whether the brain had been spawned.
A loop that did not close is a hang, which the test's bound on each line catches; any other failure exits saying what.
"""

import asyncio
import contextlib
import os
import pickle
import sys
from typing import Any

from hands.brain.process import Launch
from hands.brain.session import BrainSession
from hands.clock import SYSTEM
from hands.daemon import cli
from hands.sessions.audit import Entry, Record
from hands.sessions.child import SpawnedChildren
from hands.sessions.wide import WideEvent

# Ended at each tick from the first, then at each tenth of a second to this many.
TICKS, TENTHS = 40, 15


class Ended(Exception):
    """The loop's end, raised out of it as the daemon's shutdown ends its loop."""


async def run(launch: Launch, record: Record) -> None:
    started = cli.brain_start(SpawnedChildren(SYSTEM, record), cli.spawned_pseudoterminals, record)
    brain = (await started(launch, BrainSession(launch.session))).brain
    await brain.stop()


async def ends(launch: Launch, record: Record, ticks: int, seconds: float, unhandled: list[dict[str, Any]]) -> None:
    # [LAW:no-silent-failure] what asyncio would only log, a close that raised as the loop's end cancelled it among them,
    # is the loop's failure.
    asyncio.get_running_loop().set_exception_handler(lambda _loop, context: unhandled.append(context))
    launched = asyncio.create_task(run(launch, record))
    for _ in range(ticks):
        await asyncio.sleep(0)
    await asyncio.sleep(seconds)
    # A launch that failed before the loop ended is the loop's failure, never a loop that closed with nothing started.
    if launched.done() and not launched.cancelled() and (error := launched.exception()) is not None:
        raise error
    raise Ended


def fallen_back(event: WideEvent) -> str | None:
    """How a close went that only a fallback ended, as hands recorded it: a unit that failed, a child hands killed among
    them, or a terminal whose read never reached its end, which a process left holding it keeps open; else None."""
    if event.outcome == "failed":
        return f"{event.event} failed: {event.error}"
    if event.facts.get("drained") is False:
        return f"{event.event} never read its terminal to its end: {event.facts.get('argv')}"
    return None


def main() -> None:
    launch: Launch = pickle.load(sys.stdin.buffer)
    for ticks, seconds in [*((ticks, 0.0) for ticks in range(TICKS)), *((0, tenths / 10) for tenths in range(1, TENTHS + 1))]:
        at = f"the loop ended {ticks} ticks and {seconds}s into the launch"
        recorded: list[Entry] = []
        unhandled: list[dict[str, Any]] = []
        with contextlib.suppress(Ended):
            asyncio.run(ends(launch, recorded.append, ticks, seconds, unhandled))
        if unhandled:
            sys.exit(f"{at} left what asyncio only logs: {unhandled}")
        events = [entry for entry in recorded if isinstance(entry, WideEvent)]
        if fell := [said for event in events if (said := fallen_back(event)) is not None]:
            sys.exit(f"{at} closed only through a fallback: {fell}")
        # hands' own children alone, its tmux commands and the client of the brain's pane: what the pane runs is the
        # tmux server's, and the test looks for the claude in it.
        try:
            os.waitpid(-1, os.WNOHANG)
            sys.exit(f"{at} left a process it started running or unreaped")
        except ChildProcessError:
            pass
        spawned = any(event.event == "brain.launch" and "tmux_session" in event.facts for event in events)
        print(ticks, seconds, spawned, flush=True)


main()
