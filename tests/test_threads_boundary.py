"""Only `hands.threads.tell` hops onto the event loop from another thread, so a callback that lands after its loop closed
is let go of, and said, wherever it comes from."""

import ast
from pathlib import Path

import pytest

import hands

# The calls that put work on a loop from a thread that is not its own, by the name they are called or imported by.
HOPS = frozenset({"call_soon_threadsafe", "run_coroutine_threadsafe"})


def hopped(source: str) -> list[str]:
    """Each hop `source` makes onto a loop, by name, read as an attribute, a name or an import."""
    return [name for node in ast.walk(ast.parse(source)) for name in hop_named(node)]


def hop_named(node: ast.AST) -> list[str]:
    match node:
        case ast.Attribute(attr=name) | ast.Name(id=name) | ast.alias(name=name) if name in HOPS:
            return [name]
        case _:
            return []


@pytest.mark.parametrize(
    ("source", "found"),
    [
        ("loop.call_soon_threadsafe(callback)", ["call_soon_threadsafe"]),
        ("asyncio.run_coroutine_threadsafe(work(), loop)", ["run_coroutine_threadsafe"]),
        ("from asyncio import run_coroutine_threadsafe as later", ["run_coroutine_threadsafe"]),
        ("loop.call_soon_threadsafe(one)\nloop.call_soon_threadsafe(another)", ["call_soon_threadsafe"] * 2),
        ("tell(loop, callback)", list[str]()),
    ],
)
def test_each_hop_onto_the_loop_is_found_as_an_attribute_a_name_or_an_import(source: str, found: list[str]) -> None:
    assert hopped(source) == found


def test_only_tell_hops_onto_the_loop_from_another_thread() -> None:
    root = Path(hands.__file__).parent
    assert {
        str(path.relative_to(root)): found for path in sorted(root.rglob("*.py")) if (found := hopped(path.read_text()))
    } == {"threads.py": ["call_soon_threadsafe"]}
