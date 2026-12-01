"""The contract every Pseudoterminals keeps, run against the fake (test_pseudoterminals_contract.py) and
SpawnedPseudoterminals, on real terminals (test_pseudoterminals_contract_spawned.py): a program ends as it exited,
whatever it draws, run in the directory and the environment it was given, on a terminal's TERM; one that runs on is
stopped when asked; a terminal whose program is not there, or cannot be run, ends as a shell does; and a terminal in a
directory that is not there never starts."""

from collections.abc import Mapping
from pathlib import Path
from typing import Protocol

import pytest

from hands.sessions.child import NeverStarted, Stop, Stopped
from hands.sessions.pseudoterminal import STOP_SECONDS, ClaudeCode, Pseudoterminals
from hands.sessions.waitstatus import Exited

# The variable a program is handed, and what it is set to.
VARIABLE, VALUE = "HANDS_CONTRACT_TERMINAL", "the terminal's own"


class World(Protocol):
    """Pseudoterminals, and programs for them to run, each named by the argv[0] a start of it is asked with."""

    @property
    def pseudoterminals(self) -> Pseudoterminals: ...

    @property
    def folder(self) -> Path:
        """A directory a program can be run in, named by its real path."""
        ...

    @property
    def environment(self) -> Mapping[str, str]:
        """The environment a start is handed, on whose PATH the world's programs are found."""
        ...

    def program(self, name: str, code: int) -> str:
        """A program that draws more than its terminal holds unread, and exits `code`: it ends only once what it drew
        is read."""
        ...

    def checking(self, name: str) -> str:
        """A program that exits 0 when it runs in `folder`, VARIABLE set to VALUE, on a terminal whose TERM is
        pseudoterminal.TERM, and nonzero otherwise."""
        ...

    def hung(self, name: str) -> str:
        """A program that never ends of itself."""
        ...

    def unfound(self) -> str:
        """A program that is not there."""
        ...

    def unrunnable(self, name: str) -> str:
        """A program that is there and that the OS cannot run: a file no one may execute."""
        ...


async def started(world: World, program: str, environment: Mapping[str, str] | None = None) -> ClaudeCode:
    match await world.pseudoterminals.start(
        [program], world.folder, world.environment if environment is None else environment
    ):
        case NeverStarted(error=error):
            pytest.fail(f"{program} never started: {error}")
        case session:
            return session


class PseudoterminalsContract:
    """Subclassed with a `world` fixture of the World under test."""

    @pytest.mark.parametrize("code", [0, 3])
    async def test_a_program_ends_as_it_exited_whatever_it_drew(self, world: World, code: int) -> None:
        session = await started(world, world.program("draws", code))
        assert await session.exit == Exited(code)

    async def test_a_program_runs_in_its_directory_and_environment_on_a_terminal(self, world: World) -> None:
        session = await started(world, world.checking("checks"), {**world.environment, VARIABLE: VALUE})
        assert await session.exit == Exited(0)

    async def test_a_program_that_runs_on_is_stopped_when_asked(self, world: World) -> None:
        session = await started(world, world.hung("runs"))
        assert await session.stop() == Stopped(Stop(STOP_SECONDS))
        assert await session.exit == Stopped(Stop(STOP_SECONDS))

    async def test_a_terminal_whose_program_is_not_there_ends_127(self, world: World) -> None:
        session = await started(world, world.unfound())
        assert await session.exit == Exited(127)

    async def test_a_terminal_whose_program_cannot_be_run_ends_126(self, world: World) -> None:
        session = await started(world, world.unrunnable("unrunnable"))
        assert await session.exit == Exited(126)

    async def test_a_terminal_in_a_directory_that_is_not_there_never_starts(self, world: World) -> None:
        match await world.pseudoterminals.start([world.program("draws", 0)], world.folder / "gone", world.environment):
            case NeverStarted(error=FileNotFoundError()):
                pass
            case other:
                pytest.fail(f"started as {other}")
