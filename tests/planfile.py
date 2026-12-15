"""The outside plan as it is written: the jobs CI's outside run is cut into (tests/outsideplan.py), which the plan job
writes and each outside job and the run's verdict (tests/agreement.py) read. [LAW:one-source-of-truth] the one form of a
plan, written by `Plan.written` and read by `read`.

It reads only the standard library, since the verdict job runs on a runner with no environment built."""

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import cast

from costs import module


@dataclass(frozen=True)
class Restore:
    """A model's cache a job restores: the model's name, the key it is kept under, and its directories, one a line, as
    actions/cache takes a path."""

    model: str
    key: str
    path: str


@dataclass(frozen=True)
class Planned:
    """One job of the plan: its name, the models it restores, its tests, their typical seconds with their modules' setups
    (`packed`), the most it was to be packed to (`capacity`), half its typical test window, and whether it is a test that
    with its module's setup is more than that, alone (`over_half`): nothing joins one, and the run's verdict fails for it."""

    name: str
    restores: tuple[Restore, ...]
    tests: tuple[str, ...]
    packed: float
    capacity: float
    over_half: bool

    @property
    def modules(self) -> frozenset[str]:
        return frozenset(module(test) for test in self.tests)


@dataclass(frozen=True)
class Plan:
    """The outside layer as CI's jobs run it: the limit each job is held to, when on its own clock each job's tests end
    (`deadline`, seconds from its start), every test collected (`collection`), the jobs, each test in exactly one, and the
    models a job restores whose restore no run has priced yet, counted as nothing (`unpriced`)."""

    limit_minutes: int
    deadline: float
    collection: tuple[str, ...]
    jobs: tuple[Planned, ...]
    unpriced: tuple[str, ...]

    def written(self) -> str:
        return json.dumps(asdict(self), indent=1)


def strings(values: Sequence[object]) -> tuple[str, ...]:
    if not all(isinstance(each, str) for each in values):
        raise ValueError(f"a plan's names are strings, not {values!r}")
    return tuple(str(each) for each in values)


def planned(job: Mapping[str, object]) -> Planned:
    match job:
        case {
            "name": str(name),
            "restores": [*restores],
            "tests": [*tests],
            "packed": float(packed),
            "capacity": float(capacity),
            "over_half": bool(over_half),
        }:
            written = cast(list[Mapping[str, object]], restores)
            return Planned(name, tuple(restore(each) for each in written), strings(tests), packed, capacity, over_half)
        case _:
            raise ValueError(
                f"a plan's job is its name, restores, tests, packing and whether it is over half, not {job!r}"
            )


def restore(written: Mapping[str, object]) -> Restore:
    match written:
        case {"model": str(model), "key": str(key), "path": str(path)}:
            return Restore(model, key, path)
        case _:
            raise ValueError(f"a job's restore is a model, its key and its path, not {written!r}")


def read(text: str) -> Plan:
    """[LAW:parse-dont-validate] the plan `text` holds, or an error naming what of it is not as `Plan.written` writes it.
    A plan of no tests is refused: a run of it would call nothing run green."""
    # Each a mapping as the plan's writer writes it, which the patterns below hold it to.
    written: dict[str, object] = json.loads(text)
    match written:
        case {
            "limit_minutes": int(limit),
            "deadline": float(deadline),
            "collection": [_, *_] as collection,
            "jobs": [*jobs],
            "unpriced": [*unpriced],
        }:
            each = cast(list[Mapping[str, object]], jobs)
            return Plan(limit, deadline, strings(collection), tuple(planned(job) for job in each), strings(unpriced))
        case _:
            raise ValueError(
                "a plan is its limit, deadline, collection of at least one test, jobs, and unpriced models"
            )
