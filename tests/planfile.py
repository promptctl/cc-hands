"""The outside plan as it is written: the jobs CI's outside run is cut into (tests/outsideplan.py), which the plan job
writes and each outside job and the run's verdict (tests/agreement.py) read. [LAW:one-source-of-truth] the one form of a
plan, written by `Plan.written` and read by `read`, and the one reader of it the workflow has:

    python tests/planfile.py PLAN KEPT...

writes to GITHUB_OUTPUT what outside.yml's jobs after the plan's read of it (`outputs`), given PLAN and the keys of the
caches runs have kept, a file of them a line, as `gh cache list --json key --jq '.[].key'` lists them.

It reads only the standard library, since the verdict job runs on a runner with no environment built."""

import json
import os
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import cast

from costs import module

# [LAW:one-source-of-truth] what a test a job collected is when no job's share holds it: the job's report of it
# (tests/outsideplan.py) and the run's verdict (tests/agreement.py) say it in these words.
UNPLANNED = "in no job's plan"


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
    (`packed`), and the most it was to be packed to (`capacity`), half its typical test window."""

    name: str
    restores: tuple[Restore, ...]
    tests: tuple[str, ...]
    packed: float
    capacity: float

    @property
    def modules(self) -> frozenset[str]:
        return frozenset(module(test) for test in self.tests)

    @property
    def over_half(self) -> bool:
        """Whether the job is a test that with its module's setup is more than half a window, alone: the packing joins
        nothing past its capacity, so only such a test is packed past it, and the run's verdict fails for it."""
        return self.packed > self.capacity


@dataclass(frozen=True)
class Plan:
    """The outside layer as CI's jobs run it: the limit each job is held to, when on the clock that limit counts each
    job's tests end (`deadline`, seconds from the job's start), the jobs, each test collected in exactly one, and the models a job restores whose
    restore no run has priced yet, counted as nothing (`unpriced`)."""

    limit_minutes: int
    deadline: float
    jobs: tuple[Planned, ...]
    unpriced: tuple[str, ...]

    def __post_init__(self) -> None:
        """[LAW:types-are-the-program] a plan is of at least one job, each of at least one test, and each test in exactly
        one job's share, however it is made: so its collection is every test it was made from, each run by one job, and a
        run of it cannot call nothing run green."""
        empty = [job.name for job in self.jobs if not job.tests]
        twice = sorted(
            test for test, jobs in Counter(test for job in self.jobs for test in job.tests).items() if jobs > 1
        )
        if not self.jobs or empty or twice:
            raise ValueError(
                f"a plan is at least one job, each of at least one test, each test in one job's share: not"
                f" {len(self.jobs)} jobs, these of no test {empty}, and these tests in two shares {twice}"
            )

    @property
    def collection(self) -> frozenset[str]:
        """[LAW:one-source-of-truth] every test the plan was made from: each is in exactly one job's share."""
        return frozenset(test for job in self.jobs for test in job.tests)

    @property
    def numbered(self) -> dict[int, Planned]:
        """[LAW:one-source-of-truth] each job by its number, from 1, as `--job=PLAN:K` and its `report-K` artifact name it."""
        return dict(enumerate(self.jobs, start=1))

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
        }:
            written = cast(list[Mapping[str, object]], restores)
            return Planned(name, tuple(restore(each) for each in written), strings(tests), packed, capacity)
        case _:
            raise ValueError(f"a plan's job is its name, restores, tests, what it was packed at and to, not {job!r}")


def restore(written: Mapping[str, object]) -> Restore:
    match written:
        case {"model": str(model), "key": str(key), "path": str(path)}:
            return Restore(model, key, path)
        case _:
            raise ValueError(f"a job's restore is a model, its key and its path, not {written!r}")


def read(text: str) -> Plan:
    """[LAW:parse-dont-validate] the plan `text` holds, or an error naming what of it is not as `Plan.written` writes it,
    or not a plan (`Plan`)."""
    # Each a mapping as the plan's writer writes it, which the patterns below hold it to.
    written: dict[str, object] = json.loads(text)
    match written:
        case {"limit_minutes": int(limit), "deadline": float(deadline), "jobs": [*jobs], "unpriced": [*unpriced]}:
            each = cast(list[Mapping[str, object]], jobs)
            return Plan(limit, deadline, tuple(planned(job) for job in each), strings(unpriced))
        case _:
            raise ValueError("a plan is its limit, deadline, jobs, and unpriced models")


def outputs(plan: Plan, kept: frozenset[str]) -> str:
    """`plan` as outside.yml's jobs after the plan's read it, in GITHUB_OUTPUT's form: `matrix`, each job by its number
    from 1, as `--job` takes it, its name and its restores; `limit`, the minutes each is held to; and `missing`, each model
    a job restores whose key is not among `kept`, the keys of the caches runs have kept, for the fill job to fetch and
    keep. Each a line of JSON."""
    matrix = {
        "include": [
            {"job": index, "name": job.name, "restores": [asdict(each) for each in job.restores]}
            for index, job in plan.numbered.items()
        ]
    }
    restored = {each.model: each for job in plan.jobs for each in job.restores}
    missing = [asdict(each) for _, each in sorted(restored.items()) if each.key not in kept]
    return f"matrix={json.dumps(matrix)}\nlimit={plan.limit_minutes}\nmissing={json.dumps(missing)}\n"


if __name__ == "__main__":
    match sys.argv[1:]:
        case [plan, *listings]:
            kept = frozenset(key for listing in listings for key in Path(listing).read_text().split())
            # Written by Python itself, so whatever an import prints on stdout cannot become part of an output.
            with open(os.environ["GITHUB_OUTPUT"], "a") as output:
                _ = output.write(outputs(read(Path(plan).read_text()), kept))
        case other:
            sys.exit(f"usage: planfile.py PLAN KEPT..., not {other!r}")
