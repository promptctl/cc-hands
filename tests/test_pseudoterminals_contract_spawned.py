"""The pseudoterminals contract (pseudoterminalcontract.py), kept by SpawnedPseudoterminals on real terminals: outside,
since it opens terminals and starts processes."""

import shlex
from collections.abc import Mapping
from pathlib import Path

import pytest
from pseudoterminalcontract import VALUE, VARIABLE, PseudoterminalsContract

from hands.clock import SystemClock
from hands.sessions.child import SpawnedChildren
from hands.sessions.pseudoterminal import TERM, SpawnedPseudoterminals

pytestmark = pytest.mark.outside


class SpawnedWorld:
    def __init__(self, root: Path) -> None:
        self.folder = root / "folder"
        self.folder.mkdir()
        self.bin = root / "bin"
        self.bin.mkdir()
        self.pseudoterminals = SpawnedPseudoterminals(SpawnedChildren(SystemClock(), lambda _: None))

    @property
    def environment(self) -> Mapping[str, str]:
        return {"PATH": str(self.bin)}

    def _script(self, name: str, body: str) -> str:
        script = self.bin / name
        script.write_text(f"#!/bin/sh\n{body}")
        script.chmod(0o755)
        return name

    def program(self, name: str, code: int) -> str:
        # Some 200KB, past what a terminal holds unread.
        return self._script(name, f"/usr/bin/yes | /usr/bin/head -n 100000\nexit {code}\n")

    def checking(self, name: str) -> str:
        # A code of its own for each that is not as given, for the contract's failure to say which.
        return self._script(
            name,
            f"""[ "$(/bin/pwd -P)" = {shlex.quote(str(self.folder))} ] || exit 3
[ "${VARIABLE}" = {shlex.quote(VALUE)} ] || exit 4
[ "$TERM" = {shlex.quote(TERM)} ] || exit 5
""",
        )

    def hung(self, name: str) -> str:
        return self._script(name, "exec /bin/sleep 60\n")

    def unfound(self) -> str:
        return "absent"

    def unrunnable(self, name: str) -> str:
        script = self.bin / name
        script.write_text("#!/bin/sh\nexit 0\n")
        script.chmod(0o644)
        return name


@pytest.fixture
def world(tmp_path: Path) -> SpawnedWorld:
    return SpawnedWorld(tmp_path.resolve())


class TestSpawnedPseudoterminals(PseudoterminalsContract):
    pass
