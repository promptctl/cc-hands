"""Find the imports and uses checked by the process and terminal boundary tests."""

import ast
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from imports import imported, package, qualified, typed

import hands

KERNEL = "hands.sessions.kernel"
INDICATOR = "hands.daemon.indicatorprocess"
TMUX = "hands.sessions.tmux"
FRITTER = "hands.sessions.typing"
SCREEN = "hands.sessions.launchservices"
APPLESCRIPT = "hands.sessions.nsapplescript"
_IMPORTS = (KERNEL, INDICATOR, TMUX, FRITTER, SCREEN, APPLESCRIPT)

SPAWNED = "hands.sessions.child.SpawnedChildren"
PSEUDOTERMINALS = "hands.sessions.pseudoterminal.SpawnedPseudoterminals"
WATCHDOG = "hands.daemon.watchdog.Faulthandler"
COUNTDOWN = ("faulthandler.dump_traceback_later", "faulthandler.cancel_dump_traceback_later")
_NAMES = (SPAWNED, PSEUDOTERMINALS, WATCHDOG, *COUNTDOWN)

# Calls that reach another process past Processes and the adapters where they belong.
_PROCESS_CALLS = frozenset({"os.kill", "os.killpg", "os.getuid", "os.geteuid"})
_BINDINGS = ("hands.darwin.libc", "hands.darwin.libproc")
_BINDING_MEMBERS = tuple(f"{name}." for name in _BINDINGS)
_PROCESS_ADAPTERS = frozenset(
    {"darwin.py", "sessions/kernel.py", "sessions/procfs.py", "sessions/child.py", "daemon/indicatorprocess.py"}
)
EXCEPTION = "[LAW:effects-at-boundaries] exception"


@dataclass(frozen=True)
class Effects:
    importers: dict[str, set[str]]
    uses: dict[str, dict[str, list[int]]]
    unmarked_process_reaches: list[str]


@cache
def hands_effects() -> Effects:
    """Share the checkout's findings in this test process without retaining parsed trees."""
    return scan(Path(hands.__file__).parent)


def scan(root: Path) -> Effects:
    """Read the current source. A caller editing a fixture gets a fresh scan each time."""
    importers: dict[str, set[str]] = {name: set() for name in _IMPORTS}
    uses: dict[str, dict[str, list[int]]] = {name: {} for name in _NAMES}
    unmarked: set[str] = set()
    for path in root.rglob("*.py"):
        relative = path.relative_to(root).as_posix()
        module_package = package(root, path)
        source = path.read_text()
        tree = ast.parse(source)
        named = imported(tree, module_package)
        references = [
            (node, qualified(node, named)) for node in ast.walk(tree) if isinstance(node, ast.Name | ast.Attribute)
        ]

        imported_names = set(named.values())
        imported_names.update(name for node, name in references if isinstance(node, ast.Attribute))
        for adapter in _IMPORTS:
            if adapter in imported_names or any(name.startswith(f"{adapter}.") for name in imported_names):
                importers[adapter].add(f"{module_package}.{path.stem}")

        adapters = [(node, name) for node, name in references if name in uses]
        processes = (
            [node for node, name in references if _reaches_process(name)] if relative not in _PROCESS_ADAPTERS else []
        )
        if not adapters and not processes:
            continue
        parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
        lines = source.splitlines()
        unmarked.update(f"{relative}:{node.lineno}" for node in processes if not _marked(node, parents, lines))
        if adapters:
            types = typed(tree)
            for node, name in sorted(adapters, key=lambda entry: entry[0].lineno):
                if id(node) not in types and not _marked(node, parents, lines):
                    uses[name].setdefault(relative, []).append(node.lineno)

    return Effects(importers, uses, sorted(unmarked))


def _reaches_process(name: str) -> bool:
    return name in _PROCESS_CALLS or name in _BINDINGS or name.startswith(_BINDING_MEMBERS)


def _marked(node: ast.AST, parents: dict[ast.AST, ast.AST], lines: list[str]) -> bool:
    """Whether this node or an enclosing statement has a preceding exception comment."""
    while True:
        if isinstance(node, ast.stmt) and EXCEPTION in _comment_above(node.lineno, lines):
            return True
        if node not in parents:
            return False
        node = parents[node]


def _comment_above(line: int, lines: list[str]) -> str:
    end = line - 1
    start = end
    while start and lines[start - 1].strip().startswith("#"):
        start -= 1
    return "\n".join(lines[start:end])
