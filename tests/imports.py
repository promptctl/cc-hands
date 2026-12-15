"""[LAW:one-source-of-truth] the names a module's code reads, with the imports that bound them written out, and the code it
writes out for another interpreter: the one reading every source scan of hands shares, so an alias, a relative import or
a pytester module is read the same way by each."""

import ast
import textwrap
from collections.abc import Callable, Iterable, Iterator
from functools import cache
from pathlib import Path

import hands

# What an f-string's hole is read as: a name, which parses wherever a hole is a module, a name or a number, and one a module
# times its waits by, as a test fills a hole where seconds go.
HOLE = "HOLE_SECONDS"

# The package whose modules a name is read through: one of them that binds a name to another is read as that other.
HANDS = Path(hands.__file__).parent


def package(root: Path, module: Path) -> str:
    """The dotted name of the package `module` is in, `root` being the directory of the package it is under."""
    return ".".join([root.name, *module.relative_to(root).parent.parts])


def imported(tree: ast.Module, package: str) -> dict[str, str]:
    """Each name the module binds by an import, anywhere in it, to the dotted name it was imported as."""
    return _imports(ast.walk(tree), package)


def _imports(nodes: Iterable[ast.AST], package: str) -> dict[str, str]:
    named: dict[str, str] = {}
    for node in nodes:
        match node:
            case ast.Import(names=aliases):
                named.update({alias.asname: alias.name for alias in aliases if alias.asname})
                named.update(
                    {alias.name.split(".")[0]: alias.name.split(".")[0] for alias in aliases if not alias.asname}
                )
            case ast.ImportFrom(module=str(module), names=aliases, level=0):
                named.update({alias.asname or alias.name: f"{module}.{alias.name}" for alias in aliases})
            # A relative import climbs from the package the module is in, one package per dot after the first.
            case ast.ImportFrom(module=module, names=aliases, level=int(level)) if level > 0:
                base = ".".join(
                    [*package.split(".")[: len(package.split(".")) - (level - 1)], *([module] if module else [])]
                )
                named.update({alias.asname or alias.name: f"{base}.{alias.name}" for alias in aliases})
            case _:
                pass
    return named


def qualified(node: ast.expr, named: dict[str, str]) -> str:
    """The dotted name `node` reads, with the import its first part was bound by written out, as what it names."""
    return canonical(_written(node, named))


def _written(node: ast.expr, named: dict[str, str]) -> str:
    """The dotted name `node` reads, with the import its first part was bound by written out."""
    match node:
        case ast.Name(id=name):
            return named.get(name, name)
        case ast.Attribute(value=value, attr=attr):
            return f"{_written(value, named)}.{attr}"
        case _:
            return ""


@cache
def canonical(dotted: str, root: Path = HANDS) -> str:
    """[LAW:one-source-of-truth] `dotted` as what it names: where a module of the package at `root` binds a name to another
    name, by an import or by assigning it, the other. A name is read the same by whatever module it is reached through, so
    `from hands.daemon.cli import SYSTEM` reads as hands.clock.SYSTEM."""
    parts = dotted.split(".")
    # The longest leading part that is a module of the package is the one whose name is read next.
    for at in range(len(parts) - 1, 0, -1):
        if (path := _module(parts[:at], root)) is not None:
            # A name bound to nothing else, or to itself (a package's `from . import cli`), is read as written.
            read = ".".join([_exports(path, root).get(parts[at], ".".join(parts[: at + 1])), *parts[at + 1 :]])
            return dotted if read == dotted else canonical(read, root)
    return dotted


def _module(parts: list[str], root: Path) -> Path | None:
    """The source of the module of the package at `root` that `parts` name, or None for one that is not such a module."""
    if parts[0] != root.name:
        return None
    named = root.joinpath(*parts[1:])
    return next((path for path in (named.with_suffix(".py"), named / "__init__.py") if path.is_file()), None)


@cache
def _exports(path: Path, root: Path) -> dict[str, str]:
    """Each name the module at `path` binds where its importers see it, outside every function and class, to another name:
    by an import, or by assigning it one."""
    tree = ast.parse(path.read_text())
    within = package(root, path)
    module = ".".join([within, path.stem]) if path.stem != "__init__" else within
    top = list(_module_level(tree))
    named = _imports(top, within)
    for node in top:
        match node:
            case (
                ast.Assign(targets=[ast.Name(id=name)], value=ast.Name() | ast.Attribute() as value)
                | ast.AnnAssign(target=ast.Name(id=name), value=ast.Name() | ast.Attribute() as value)
            ):
                # A name the module did not import is its own.
                head = _written(value, {}).split(".")[0]
                named[name] = _written(value, named) if head in named else f"{module}.{_written(value, named)}"
            case _:
                pass
    return named


def _module_level(node: ast.AST) -> Iterator[ast.AST]:
    """Every node of `node` outside each function, class and lambda it holds."""
    for child in ast.iter_child_nodes(node):
        if not isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef | ast.Lambda):
            yield child
            yield from _module_level(child)


def written[T](node: ast.AST, read: Callable[[str], set[T]]) -> set[T]:
    """What `read` finds in the code a string literal holds, for a pytester module or a `python -c`: an f-string, or a
    string that spans lines or imports. One that does not parse is not code, and holds nothing."""
    match node:
        case ast.JoinedStr(values=values):
            text = "".join(str(value.value) if isinstance(value, ast.Constant) else HOLE for value in values)
        case ast.Constant(value=str(text)) if "\n" in text or "import" in text:
            pass
        case _:
            return set()
    try:
        return read(textwrap.dedent(text))
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return set()
