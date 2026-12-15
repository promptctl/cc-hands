"""[LAW:one-source-of-truth] the names a module's code reads, with the imports that bound them written out, and the code it
writes out for another interpreter: the one reading every source scan of hands shares, so an alias, a relative import or
a pytester module is read the same way by each."""

import ast
import textwrap
from collections.abc import Callable
from pathlib import Path

# What an f-string's hole is read as: a name, which parses wherever a hole is a module, a name or a number, and one a module
# times its waits by, as a test fills a hole where seconds go.
HOLE = "HOLE_SECONDS"


def package(root: Path, module: Path) -> str:
    """The dotted name of the package `module` is in, `root` being the directory of the package it is under."""
    return ".".join([root.name, *module.relative_to(root).parent.parts])


def imported(tree: ast.Module, package: str) -> dict[str, str]:
    """Each name the module binds by an import, to the dotted name it was imported as."""
    named: dict[str, str] = {}
    for node in ast.walk(tree):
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


def typed(tree: ast.Module) -> set[int]:
    """The id of every node of `tree` in a type, which names what a value is and makes nothing: an annotation, of a
    parameter, a return or a variable, a type alias's value, and the class an `isinstance` or `issubclass` tests against."""
    types: list[ast.expr] = []
    for node in ast.walk(tree):
        match node:
            case (
                ast.arg(annotation=ast.expr() as named)
                | ast.AnnAssign(annotation=ast.expr() as named)
                | ast.FunctionDef(returns=ast.expr() as named)
                | ast.AsyncFunctionDef(returns=ast.expr() as named)
                | ast.TypeAlias(value=ast.expr() as named)
                | ast.Call(func=ast.Name(id="isinstance" | "issubclass"), args=[_, ast.expr() as named])
            ):
                types.append(named)
            case _:
                pass
    return {id(inner) for named in types for inner in ast.walk(named)}


def qualified(node: ast.expr, named: dict[str, str]) -> str:
    """The dotted name `node` reads, with the import its first part was bound by written out."""
    match node:
        case ast.Name(id=name):
            return named.get(name, name)
        case ast.Attribute(value=value, attr=attr):
            return f"{qualified(value, named)}.{attr}"
        case _:
            return ""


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
