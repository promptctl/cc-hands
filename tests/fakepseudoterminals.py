"""Pseudoterminals as values: each program a test stands in for ends as it says, with no terminal opened and no
process started (hands.sessions.pseudoterminal.Pseudoterminals). tests/pseudoterminalcontract.py holds it to
SpawnedPseudoterminals."""

import asyncio
import errno
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from fakechildren import Refused, never_started

from hands.sessions.child import Command, Ending, Kill, Lost, NeverStarted, Stop, Stopped, Unreaped
from hands.sessions.pseudoterminal import STOP_SECONDS, TERM, ClaudeCode
from hands.sessions.waitstatus import Exited

# The pid the first start is given, the next the one after, and so on: no process of the machine's.
FIRST_PID = 90001


@dataclass(frozen=True)
class Asked:
    """A start, as its program is handed it: its argv, the directory it runs in, and its environment, the terminal's
    TERM in it. [LAW:single-enforcer] refused as SpawnedChildren refuses a start, by the same Command."""

    argv: tuple[str, ...]
    cwd: Path
    environment: Mapping[str, str]

    def __post_init__(self) -> None:
        Command(self.argv, self.cwd, self.environment)


@dataclass(frozen=True)
class Exits:
    """A program a test stands in for on a terminal that exits at once, with the code `code` gives for how it was
    started."""

    code: Callable[[Asked], int]


@dataclass(frozen=True)
class Hangs:
    """A program a test stands in for on a terminal that runs until it is stopped."""


@dataclass(frozen=True)
class Outlives:
    """A program a test stands in for on a terminal that runs on after its stop has killed it, still not reaped."""


# [LAW:types-are-the-program] How a program a test stands in for runs: it exits, hangs until it is stopped, or outlives
# its stop.
type Runs = Exits | Hangs | Outlives

# A program that is not there, and one that is there and cannot be run, as the terminal's shell ends for each.
NOT_FOUND = Exits(lambda _asked: 127)
NOT_RUNNABLE = Exits(lambda _asked: 126)


class _Running:
    """A program a test stands in for, on a terminal, and how it ended once it has."""

    def __init__(self, pid: int, runs: Runs, asked: Asked) -> None:
        self._pid = pid
        self._runs = runs
        self._ended: asyncio.Future[Ending | Lost] = asyncio.get_running_loop().create_future()
        match runs:
            case Exits(code=code):
                self._ended.set_result(Exited(code(asked)))
            case Hangs() | Outlives():
                pass

    @property
    def pid(self) -> int:
        return self._pid

    @property
    def exit(self) -> asyncio.Future[Ending | Lost]:
        # Shielded, as SpawnedChildren's is: a waiter cancelled leaves the end to the others.
        return asyncio.shield(self._ended)

    async def stop(self) -> Ending | Lost | Unreaped:
        if isinstance(self._runs, Outlives):
            # Killed once its stop ran out, and still not reaped.
            return Unreaped((Kill(Stop(STOP_SECONDS)),), self._pid)
        if not self._ended.done():
            # It ends when asked, within its grace.
            self._ended.set_result(Stopped(Stop(STOP_SECONDS)))
        return self._ended.result()


class FakePseudoterminals:
    """Pseudoterminals that open no terminal and start no process: a start of a program `programs` holds, by its argv[0],
    ends as that program says, and a start in a directory that is not there is refused, as the OS refuses the
    terminal's shell one. A start of any other program is the test's mistake, raised as one: a program the test means to
    be missing is given as NOT_FOUND. Every start is kept in `asked`, oldest first."""

    def __init__(self, programs: Mapping[str, Runs] | None = None) -> None:
        self.programs = dict(programs or {})
        self.asked: list[Asked] = []

    async def start(self, argv: Sequence[str], cwd: Path, environment: Mapping[str, str]) -> ClaudeCode | NeverStarted:
        asked = Asked(tuple(argv), cwd, {**environment, "TERM": TERM})
        self.asked.append(asked)
        if not await asyncio.to_thread(cwd.is_dir):
            exists = await asyncio.to_thread(cwd.exists)
            return never_started(Refused(errno.ENOTDIR if exists else errno.ENOENT), str(cwd))
        if (program := self.programs.get(asked.argv[0])) is None:
            raise AssertionError(
                f"the test stands in for no program {asked.argv[0]!r} on a terminal: give it in `programs`, as NOT_FOUND where the test means it to be missing"
            )
        return _Running(FIRST_PID + len(self.asked) - 1, program, asked)
