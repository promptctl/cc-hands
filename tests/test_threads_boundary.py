"""Only `hands.threads` hops onto the event loop from another thread, in one place, so a loop that has closed is met there,
wherever the hop comes from, and the hop says whether it was made."""

import ast
from pathlib import Path

import pytest
from imports import imported, package, qualified

import hands

# The loop's own hop, a method of whichever loop it is called on: a loop is a value, never imported, so it is found by
# its name.
METHOD = "call_soon_threadsafe"
# asyncio's hop, found by the name it was imported as, however that was spelled.
FUNCTION = "asyncio.run_coroutine_threadsafe"


def hopped(source: str, package: str = "hands") -> list[str]:
    """Each hop `source`, a module of `package`, makes onto a loop from another thread: the loop's method, and asyncio's
    function, wherever either is read."""
    tree = ast.parse(source)
    named = imported(tree, package)
    return [hop for node in ast.walk(tree) for hop in hop_read(node, named)]


def hop_read(node: ast.AST, named: dict[str, str]) -> list[str]:
    match node:
        case ast.Attribute(attr=attr) if attr == METHOD:
            return [METHOD]
        case ast.Name() | ast.Attribute() if qualified(node, named) == FUNCTION:
            return [FUNCTION]
        case _:
            return []


@pytest.mark.parametrize(
    ("source", "found"),
    [
        ("loop.call_soon_threadsafe(callback)", [METHOD]),
        ("loop.call_soon_threadsafe(one)\nloop.call_soon_threadsafe(another)", [METHOD] * 2),
        ("import asyncio\nasyncio.run_coroutine_threadsafe(work(), loop)", [FUNCTION]),
        ("import asyncio as aio\naio.run_coroutine_threadsafe(work(), loop)", [FUNCTION]),
        ("from asyncio import run_coroutine_threadsafe as later\nlater(work(), loop)", [FUNCTION]),
        ("from elsewhere import run_coroutine_threadsafe\nrun_coroutine_threadsafe(work(), loop)", list[str]()),
        ("tell(loop, callback)", list[str]()),
    ],
)
def test_each_hop_onto_the_loop_is_found_however_it_is_read(source: str, found: list[str]) -> None:
    assert hopped(source) == found


def test_only_threads_hops_onto_the_loop_from_another_thread() -> None:
    root = Path(hands.__file__).parent
    hops = {
        path.relative_to(root).as_posix(): found
        for path in sorted(root.rglob("*.py"))
        if (found := hopped(path.read_text(), package(root, path)))
    }
    assert hops.keys() <= {"threads.py"}
    assert all(found == [METHOD] for found in hops.values())
