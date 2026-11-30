"""Only `hands.threads.tell` hops onto the event loop from another thread, so a callback that lands after its loop closed
is let go of wherever it comes from."""

import ast
from pathlib import Path

import pytest

import hands

# The calls that put work on a loop from a thread that is not its own, by the name they are called or imported by.
HOPS = frozenset({"call_soon_threadsafe", "run_coroutine_threadsafe"})


def hopped(source: str) -> set[str]:
    """Each hop `source` makes onto a loop, by name, however it reached it."""
    found: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        match node:
            case ast.Attribute(attr=name) | ast.Name(id=name) | ast.alias(name=name) if name in HOPS:
                found.add(name)
            case _:
                pass
    return found


@pytest.mark.parametrize(
    ("source", "found"),
    [
        ("loop.call_soon_threadsafe(callback)", {"call_soon_threadsafe"}),
        ("asyncio.run_coroutine_threadsafe(work(), loop)", {"run_coroutine_threadsafe"}),
        ("from asyncio import run_coroutine_threadsafe as later", {"run_coroutine_threadsafe"}),
        ("tell(loop, callback)", set[str]()),
    ],
)
def test_a_hop_onto_the_loop_is_found_however_it_is_spelled(source: str, found: set[str]) -> None:
    assert hopped(source) == found


def test_only_tell_hops_onto_the_loop_from_another_thread() -> None:
    root = Path(hands.__file__).parent
    assert {
        str(path.relative_to(root)): found for path in sorted(root.rglob("*.py")) if (found := hopped(path.read_text()))
    } == {"threads.py": {"call_soon_threadsafe"}}
