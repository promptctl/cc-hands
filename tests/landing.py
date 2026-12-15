"""Where a signal lands on the main thread's event loop, the one thread a signal's Python handler runs on: with no loop
running, in the step of the main task the loop's run waits on, anywhere else on the loop, where asyncio catches what is
raised, or on a loop whose run's main task cannot be read. tests/timeouts.py ends a test's work from there."""

import asyncio
from dataclasses import dataclass
from types import FrameType


@dataclass(frozen=True)
class NoLoop:
    """No loop runs on the main thread, as in a sync test."""


@dataclass(frozen=True)
class InMainTask:
    """The loop was stepping its run's main task (`main`), the coroutine the run was given: under pytest-asyncio a test's
    or an async fixture's own. What is raised there unwinds that task whole, `finally` and `async with` awaits included,
    and the task's ending ends the run."""

    main: asyncio.Future[object]


@dataclass(frozen=True)
class OffMainTask:
    """The loop was running anything but its run's main task (`main`): a callback or the loop's own code, its select among
    it (`stepping` None), or another task's step. asyncio catches what is raised there and runs on, and what runs there
    may be work the main task does not own, a task a shared fixture runs among it."""

    loop: asyncio.AbstractEventLoop
    main: asyncio.Future[object]
    stepping: asyncio.Task[object] | None


@dataclass(frozen=True)
class NoMainTask:
    """The loop was stepping `stepping` (None: a callback or its own code) in a run whose main task cannot be read: one
    not run through run_until_complete, as run_forever runs a loop."""

    loop: asyncio.AbstractEventLoop
    stepping: asyncio.Task[object] | None


type Landing = NoLoop | InMainTask | OffMainTask | NoMainTask


def landing(loop: asyncio.AbstractEventLoop | None, frame: FrameType | None) -> Landing:
    """Where a signal landed at `frame`, by what `loop`, the loop running on the main thread, was stepping."""
    match loop:
        case None:
            return NoLoop()
        case asyncio.AbstractEventLoop():
            stepping = asyncio.current_task(loop)
            match main_task(frame):
                case None:
                    return NoMainTask(loop, stepping)
                case main if main is stepping:
                    return InMainTask(main)
                case main:
                    return OffMainTask(loop, main, stepping)


# [LAW:locality-or-seam] exception (pyproject.toml): asyncio keeps the future a run waits on only as a local of
# run_until_complete, through which asyncio.run, a Runner, and pytest-asyncio's tests and async fixtures each run a loop.
RUN_UNTIL_COMPLETE = asyncio.BaseEventLoop.run_until_complete.__code__


def main_task(frame: FrameType | None) -> asyncio.Future[object] | None:
    """The main task of the loop's run that `frame` lies inside, as asyncio.Runner names what a run waits on: the future of
    the run_until_complete frame outward of `frame`, none where no frame outward is one, or where its run has yet to
    wrap what it was given in one."""
    while True:
        match frame:
            case FrameType(f_code=code) if code is RUN_UNTIL_COMPLETE:
                match frame.f_locals["future"]:
                    case asyncio.Future() as main:
                        return main
                    case _:
                        return None
            case FrameType(f_back=outer):
                frame = outer
            case None:
                return None
