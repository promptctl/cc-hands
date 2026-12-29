"""hands starts its children through SpawnedChildren, and the programs it runs on terminals of its own through
SpawnedPseudoterminals, and only a composition root names either, binding it as what makes every command's: so every
other module, and every test of one, runs on whatever children and terminals it is given (tests/fakechildren.py,
tests/fakepseudoterminals.py)."""

from pathlib import Path

import pytest
from effectscan import EXCEPTION, PSEUDOTERMINALS, SPAWNED, hands_effects, scan


@pytest.mark.parametrize("adapter", [SPAWNED, PSEUDOTERMINALS])
def test_only_the_root_names_an_adapter_that_starts_processes(adapter: str) -> None:
    assert hands_effects().uses[adapter].keys() <= {"daemon/cli.py"}


def test_the_check_finds_each_unmarked_naming_that_makes_children(tmp_path: Path) -> None:
    root = tmp_path / "hands"
    (root / "sessions").mkdir(parents=True)
    for name, source in {
        "bare.py": "from hands.sessions.child import SpawnedChildren\nSpawnedChildren(clock, emit)\n",
        "aliased.py": "from hands.sessions import child as c\nif c.SpawnedChildren(clock, emit):\n    pass\n",
        "relative.py": "from .child import SpawnedChildren as S\nasync def f():\n    return await g(S(clock, emit))\n",
        "handed.py": "from hands.sessions.child import SpawnedChildren\nmain(children_on=SpawnedChildren)\n",
        "marked.py": f"from hands.sessions.child import SpawnedChildren\n# {EXCEPTION}: why.\nSpawnedChildren(clock, emit)\n",
        "typed.py": "from hands.sessions.child import SpawnedChildren\ndef f(spawned: SpawnedChildren) -> SpawnedChildren: ...\nkept: SpawnedChildren\n",
    }.items():
        (root / "sessions" / name).write_text(source)
    assert scan(root).uses[SPAWNED] == {
        "sessions/aliased.py": [2],
        "sessions/bare.py": [2],
        "sessions/handed.py": [2],
        "sessions/relative.py": [3],
    }
