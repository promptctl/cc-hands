"""The pseudoterminals contract (pseudoterminalcontract.py), kept by FakePseudoterminals."""

from collections.abc import Mapping
from pathlib import Path

import pytest
from fakepseudoterminals import NOT_FOUND, NOT_RUNNABLE, Asked, Exits, FakePseudoterminals, Hangs
from pseudoterminalcontract import VALUE, VARIABLE, PseudoterminalsContract

from hands.sessions.pseudoterminal import TERM


class FakeWorld:
    def __init__(self, folder: Path) -> None:
        self.fake = FakePseudoterminals()
        self.folder = folder

    @property
    def pseudoterminals(self) -> FakePseudoterminals:
        return self.fake

    @property
    def environment(self) -> Mapping[str, str]:
        return {}

    def program(self, name: str, code: int) -> str:
        self.fake.programs[name] = Exits(lambda _asked: code)
        return name

    def checking(self, name: str) -> str:
        def checked(asked: Asked) -> int:
            return (
                0
                if (asked.cwd, asked.environment.get(VARIABLE), asked.environment["TERM"]) == (self.folder, VALUE, TERM)
                else 1
            )

        self.fake.programs[name] = Exits(checked)
        return name

    def hung(self, name: str) -> str:
        self.fake.programs[name] = Hangs()
        return name

    def unfound(self) -> str:
        self.fake.programs["absent"] = NOT_FOUND
        return "absent"

    def unrunnable(self, name: str) -> str:
        self.fake.programs[name] = NOT_RUNNABLE
        return name


@pytest.fixture
def world(tmp_path: Path) -> FakeWorld:
    return FakeWorld(tmp_path.resolve())


class TestFakePseudoterminals(PseudoterminalsContract):
    pass


async def test_a_start_of_a_program_the_test_stands_in_for_none_of_is_the_tests_mistake(tmp_path: Path) -> None:
    with pytest.raises(AssertionError, match="no program 'claude' on a terminal"):
        await FakePseudoterminals().start(["claude"], tmp_path, {})


async def test_each_start_is_kept_as_its_program_is_handed_it(tmp_path: Path) -> None:
    fake = FakePseudoterminals({"claude": NOT_FOUND, "sh": Hangs()})
    await fake.start(["claude", "--print"], tmp_path, {"HOME": "/h"})
    await fake.start(["sh"], tmp_path, {})
    assert fake.asked == [
        Asked(("claude", "--print"), tmp_path, {"HOME": "/h", "TERM": "xterm-256color"}),
        Asked(("sh",), tmp_path, {"TERM": "xterm-256color"}),
    ]
