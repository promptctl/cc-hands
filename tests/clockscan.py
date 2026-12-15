"""The code scan: what a module's source reaches of the machine's time, ids and randomness, read without running it.

tests/test_clock_boundary.py holds src and its composition roots to it, and tests/clockwatch.py charges each module under
tests/ with what it finds there. A reach is named as the module makes it: a wait of `WAITS` by its row, as the watch names
the wait it sees made, and a method called on something whose type the scan cannot read by its name after a dot."""

import ast
import inspect
import numbers
import pkgutil
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path
from typing import override

from imports import imported, package, qualified, written

import hands

# The real clock and the virtual one: a seeded `random.Random`, and a `uuid.UUID` built from its bits, are no reach.
ADAPTERS = ("clock.py", "virtualclock.py")

# Modules whose facilities are all the machine's time or randomness, so importing one is reaching for it.
MODULES = ("time", "uuid", "secrets", "random")

# Functions that read real time or randomness, by the name they were imported as, however that was spelled.
CALLS = frozenset({"datetime.datetime.now", "datetime.datetime.utcnow", "datetime.datetime.today", "datetime.date.today", "os.urandom"})  # fmt: skip


@dataclass(frozen=True)
class Place:
    """Where a wait is handed its seconds: at an index among the arguments its caller hands it, the instance it is called
    on not counted, or by name."""

    at: int | None
    name: str

    def handed[T](self, args: Sequence[T], kwargs: Mapping[str, T]) -> T | None:
        """What a call handed for its seconds; None when it handed nothing for them."""
        return args[self.at] if self.at is not None and len(args) > self.at else kwargs.get(self.name)

    def waits(self, handed: object) -> bool:
        """[LAW:one-source-of-truth] whether a wait handed `handed` here waits on the machine's seconds, read alike by the
        scan and the watch: none, or a number of no seconds, is a poll, as a sleep of none is a yield, and anything else may
        wait."""
        return not (handed is None or (isinstance(handed, numbers.Real) and handed <= 0))


@dataclass(frozen=True)
class Deadline(Place):
    """Where a wait is handed its deadline, a point on the machine's clock: any point is a reach of the clock, as
    `call_at`'s is, and none is no deadline."""

    @override
    def waits(self, handed: object) -> bool:
        return handed is not None


# [LAW:one-source-of-truth] the waits on the machine's seconds, each a public function, class or method by the name it is
# called by, with where it is handed them: the scan charges a call of one, and the watch each call of one a test's own work
# makes, by that name. A class waits as it is made. SystemClock's are hands' own, and each of its methods not here is a
# reach whatever it is handed.
WAITS = {
    "time.sleep": Place(0, "secs"),
    "asyncio.sleep": Place(0, "delay"),
    "asyncio.timeout": Place(0, "delay"),
    "asyncio.timeout_at": Deadline(0, "when"),
    "asyncio.wait_for": Place(1, "timeout"),
    "asyncio.wait": Place(None, "timeout"),
    "threading.Timer": Place(0, "interval"),
    "threading.Event.wait": Place(0, "timeout"),
    "threading.Condition.wait": Place(0, "timeout"),
    "threading.Semaphore.acquire": Place(1, "timeout"),
    "threading.Thread.join": Place(0, "timeout"),
    "queue.Queue.get": Place(1, "timeout"),
    "concurrent.futures.Future.result": Place(0, "timeout"),
    "concurrent.futures.wait": Place(1, "timeout"),
    "hands.clock.SystemClock.sleep": Place(0, "seconds"),
    "hands.clock.SystemClock.sleep_blocking": Place(0, "seconds"),
    "hands.clock.SystemClock.take": Place(1, "seconds"),
    "hands.clock.SystemClock.timeout": Place(0, "seconds"),
}  # fmt: skip


def resolved(dotted: str) -> object:
    """[LAW:parse-dont-validate] What the dotted name `dotted` names, as `pkgutil` resolves it: anything at all, until its
    caller narrows it."""
    named: object = pkgutil.resolve_name(dotted)
    return named


def method(facility: str) -> bool:
    """Whether `facility` is a method, called on an instance of the class it is named by: a call of it through the class
    hands it the instance first."""
    return inspect.isclass(resolved(facility.rpartition(".")[0]))


# The waits that are methods.
METHODS = frozenset(filter(method, WAITS))

# [LAW:one-source-of-truth] each wait of the standard library's that is a method, by its name alone: how the scan reads a
# call of it on something whose type it cannot read. hands' clock's are every Clock's names, and the scan sees the
# machine's clock itself by its name (`SYSTEM`).
UNTYPED = {
    facility.rpartition(".")[2]: WAITS[facility] for facility in sorted(METHODS) if not facility.startswith("hands.")
}

# Names another common method shares, taking something else where these take seconds, so the scan reads seconds there
# only as seconds evidently: a `str.join` takes its parts.
SHARED = ("join",)

# A `dict.get` takes its default where a queue's get takes whether to block, as often a number as not: the scan reads a
# get's seconds only by name.
BY_NAME = ("get",)

# What the scan reads an argument it cannot read the value of as: one not written out as a literal, or one a `*` or `**`
# may hand. A wait handed it may wait.
UNREAD = object()

# The machine's clock itself, which only a composition root hands on.
SYSTEM = frozenset({"hands.clock.SYSTEM", "hands.clock.SystemClock"})

# The names every mention of is a reach, called or handed on: the machine's clock, and the calls that read real time or
# randomness, which a call hands no seconds to read.
MENTIONED = SYSTEM | CALLS

# The composition roots, each binding the machine's clock for its process: the daemon commands, the standalone native
# client, the desktop app, and the speech check it runs in a process of its own.
ROOTS = ("daemon/cli.py", "client/app.py", "daemon/desktop.py", "daemon/speechcheck.py")

# The modules of hands that may bind the machine's clock to a name their importers see, as tests/test_clock_boundary.py
# holds every other to reaching none of the machine's time: the adapters and the roots.
BINDERS = tuple(f"{hands.__name__}.{path.removesuffix('.py').replace('/', '.')}." for path in (*ADAPTERS, *ROOTS))

# The machine's clock and its class, each with its own name.
MACHINE = tuple((resolved(name), name) for name in sorted(SYSTEM))


def _named(dotted: str) -> str:
    """[LAW:one-source-of-truth] the machine's clock, or its class, by its own name, whatever name a module that may bind it
    binds it to, as the interpreter binds it: `from hands.daemon.cli import CLOCK` is a reach of the clock wherever cli
    binds CLOCK to it. Any other name, as written."""
    if not dotted.startswith(BINDERS):
        return dotted
    try:
        target = resolved(dotted)
    # A name no module of hands binds where its importers see it, as a function's own or an instance's, is not the clock.
    except (ImportError, AttributeError):
        return dotted
    return next((name for clock, name in MACHINE if target is clock), dotted)


# The event loop's timers, on whatever loop they are called on: anything not a clock is the loop the machine's time runs.
LOOP = ("call_later", "call_at", "time")

# Names a module times a wait by.
TIMING = re.compile(r"(SECONDS|SECS|TIMEOUT|DEADLINE|PATIENCE|INTERVAL|DELAY|HUNG)$")


def defined_in(facility: str) -> str:
    """The module `facility` is a name in."""
    prefixes = (facility.rsplit(".", parts)[0] for parts in range(1, facility.count(".") + 1))
    return next(prefix for prefix in prefixes if inspect.ismodule(resolved(prefix)))


# [LAW:one-source-of-truth] the modules the scan's waits, its calls and the machine's clock are names in: a star import of
# one brings each in by a bare name, so each of its waits is reached unnamed.
STARRED = frozenset(map(defined_in, [*WAITS, *CALLS, *SYSTEM]))

# The names a module is handed its clock by.
CLOCKS = ("clock", "_clock")


def reached(source: str, package: str = "hands") -> set[str]:
    """What `source` reaches of the machine's time and randomness, by the name it reaches it with, in code it runs
    and in code it writes out for another interpreter to run."""
    tree = ast.parse(source)
    named = imported(tree, package)
    # A wait is read for its seconds where it is called, and anywhere else it is handed on as a value, which may wait.
    called = {id(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)}
    found: set[str] = set()
    for node in ast.walk(tree):
        match node:
            # Code written as a string, for pytester or `python -c`, reaches whatever it would reach run.
            case ast.JoinedStr() | ast.Constant(value=str()):
                found.update(written(node, reached))
            case ast.Import(names=aliases):
                found.update(alias.name for alias in aliases if alias.name.split(".")[0] in MODULES)
            case ast.ImportFrom(module=str(module), level=0) if module.split(".")[0] in MODULES:
                found.add(module)
            # Every name a star brings in is the module's, so each of its waits is reached unnamed.
            case ast.ImportFrom(module=str(module), names=[ast.alias(name="*")], level=0) if module in STARRED:
                found.add(f"{module}.*")
            # A name read, not one bound: `asyncio.sleep = fake` reaches nothing.
            case ast.Name(ctx=ast.Load()) | ast.Attribute(ctx=ast.Load()) if (
                name := _named(qualified(node, named))
            ) in MENTIONED or (name in WAITS and id(node) not in called):
                found.add(name)
            case ast.Call(func=func, args=args, keywords=keywords) if (
                place := WAITS.get(name := qualified(func, named))
            ) is not None:
                if place.waits(_handed(place, args[1:] if name in METHODS else args, keywords)):
                    found.add(name)
            case ast.Call(func=ast.Attribute(attr=attr), args=args, keywords=keywords) if (
                place := UNTYPED.get(attr)
            ) is not None:
                if (read := _read(attr, place, args)).waits(_handed(read, args, keywords)):
                    found.add(f".{attr}")
            case ast.Call(func=ast.Attribute(value=receiver, attr=attr)) if (
                attr in LOOP and _last(receiver) not in CLOCKS
            ):
                found.add(f".{attr}")
            case _:
                pass
    return found


def _value(node: ast.expr) -> object:
    """The value `node` writes out, or `UNREAD`."""
    try:
        return ast.literal_eval(node)
    except (ValueError, TypeError):
        return UNREAD


def _handed(place: Place, args: Sequence[ast.expr], keywords: Sequence[ast.keyword]) -> object:
    """What a call hands a wait at `place`, as a value: what it writes out there, `UNREAD`, or None for nothing."""
    if (
        handed := place.handed(args, {keyword.arg: keyword.value for keyword in keywords if keyword.arg is not None})
    ) is not None:
        return _value(handed)
    return (
        UNREAD
        if any(isinstance(arg, ast.Starred) for arg in args) or any(keyword.arg is None for keyword in keywords)
        else None
    )


def _read(method: str, place: Place, args: Sequence[ast.expr]) -> Place:
    """Where the scan reads the seconds a call of `method` hands on something whose type it cannot read: at `place`, or by
    name alone where a method sharing the name takes something else at it."""
    if method in BY_NAME or (
        method in SHARED and place.at is not None and len(args) > place.at and not _evident(args[place.at])
    ):
        return replace(place, at=None)
    return place


def _evident(node: ast.expr) -> bool:
    """Whether an argument is seconds evidently: a number written out, or a name a module times a wait by."""
    match node:
        case ast.Name(id=name) | ast.Attribute(attr=name):
            return name.isupper() and bool(TIMING.search(name))
        case _:
            value = _value(node)
            return isinstance(value, int | float) and not isinstance(value, bool)


def _last(node: ast.expr) -> str:
    match node:
        case ast.Name(id=name) | ast.Attribute(attr=name):
            return name
        case _:
            return ""


@cache
def offenders(root: Path = Path(hands.__file__).parent, exempt: tuple[str, ...] = ADAPTERS) -> dict[str, set[str]]:
    """Each module under `root` but the `exempt` with what its source reaches."""
    modules = sorted(path for path in root.rglob("*.py") if path.relative_to(root).as_posix() not in exempt)
    assert modules
    reaching = {path.relative_to(root).as_posix(): reached(path.read_text(), package(root, path)) for path in modules}
    return {name: found for name, found in reaching.items() if found}
