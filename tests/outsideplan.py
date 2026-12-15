"""The outside layer cut into CI's jobs (outside.yml), planned from the tree as each run starts, so the workflow holds no list
of them:

    uv run pytest -m outside --collect-only -q --plan-to=PLAN    # `make outside-plan`: the plan of the tests collected
    uv run pytest -m outside --job=PLAN:K --job-started=SECONDS  # the Kth job's tests: `make outside-job`

How the tests are packed: grouped by the speech models their module's outside tests load (tests/marks.py), since a job
restores only its tests' models; then each group, whole modules first, first-fit by what each typically costs on CI
(tests/prices.py), into jobs whose typical load, setups included, is at most half the group's typical test window. A
job's tests end at its deadline, on the job's own clock, which starts at its first step: the limit, less the reserve
outside that clock and its tests, twice what a job typically spends in GitHub's set-up before its first step and after its
last test, and the release a test the deadline stops is given. A window is the deadline less what a job typically spends
from its first step to its first test, its models' restores among it. So a runner whose tests and steps run up to twice as
slow as typical fits, and a slower one is stopped at the deadline, not cancelled at the limit. A module more than half a
window is cut by test, each job that holds any of it
paying its setup again. A test that alone with its module's setup is more than half is to be made cheaper: it is planned
into a job of its own, named, and the run's verdict fails for it (tests/agreement.py). It still runs, so the run that
follows a change that makes it cheaper measures it, and the next recomputation of the prices packs it with the rest.
"""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import planfile
import pytest
import timeouts
from caches import Cache, Model
from costs import module
from marks import models
from planfile import UNPLANNED, Plan, Planned, Restore
from prices import Phases, PriceList, Prices

# [LAW:one-source-of-truth] the limit of the plan's jobs, which the plan gives their `timeout-minutes` and reckons their
# deadline from. It is the 5 minutes CI holds every job to, as outside.yml's other jobs and test.yml's are, so a hung or
# slowed job is heard in minutes and holds a runner no longer; a job that does not fit it is a slow job to make faster,
# never a limit to raise.
LIMIT_MINUTES = 5
# What a test still running at a job's deadline is given to tear down before the job's own steps after its tests.
RELEASE = 20.0
# Why a job skips a test it collected that is in no job's share.
REASON = "the plan was made from a collection without it"


@dataclass(frozen=True)
class Packing:
    """A job as it is packed: its tests, the models they load, and its typical load, each module's setup paid once
    (`Prices.load`)."""

    tests: tuple[str, ...]
    models: frozenset[Model]
    load: float


@dataclass(frozen=True)
class Windows:
    """What a job's tests typically get of its window, priced by `prices` and `phases`: the time from what a job spends
    from its first step to its first test, its models' restores among it, to the deadline its tests end at."""

    prices: Prices
    phases: Phases
    deadline: float

    def restored(self, models: frozenset[Model]) -> float:
        return sum(self.phases.restores.get(each.name, 0.0) for each in models)

    def before(self, models: frozenset[Model]) -> float:
        """What a job that restores `models` typically spends from its first step to its first test."""
        return self.phases.before + self.restored(models)

    def capacity(self, models: frozenset[Model]) -> float:
        """Half the window a job that restores `models` typically leaves its tests: what it is packed to. A job that
        typically reaches its deadline before its first test has none, and holds nothing."""
        return (self.deadline - self.before(models)) / 2

    def holds(self, job: Packing) -> bool:
        return job.load <= self.capacity(job.models)

    def joined(self, job: Packing, other: Packing) -> Packing:
        """`job` holding `other`'s tests too, each module's setup paid once."""
        tests = job.tests + other.tests
        return Packing(tests, job.models | other.models, self.prices.load(tests))


def plan(tests: Mapping[str, frozenset[Model]], prices: PriceList, hub: str) -> Plan:
    """The plan of `tests`, each with the models it loads, from `prices`, its restores in the hub cache `hub`.
    [LAW:dataflow-not-control-flow] what a job restores is the models its tests load, and its window what those restores
    leave: so a job whose tests load no model restores none."""
    phases = prices.phases
    windows = Windows(prices.outside, phases, LIMIT_MINUTES * 60 - 2 * (phases.set_up + phases.after) - RELEASE)
    by_module: dict[str, list[str]] = defaultdict(list)
    for test in sorted(tests):
        by_module[module(test)].append(test)
    units: list[Packing] = []
    for held in by_module.values():
        whole = packing(held, frozenset[Model]().union(*(tests[test] for test in held)), prices.outside)
        units += [whole] if windows.holds(whole) else [packing([test], tests[test], prices.outside) for test in held]
    # A unit more than half a window, a test alone with its module's setup, holds nothing more, and nothing holds it: it is
    # packed into a job of its own, packed past its capacity, which is how the verdict names it.
    groups: dict[frozenset[Model], list[Packing]] = defaultdict(list)
    for unit in units:
        groups[unit.models].append(unit)
    jobs = merged([job for models in sorted(groups, key=label) for job in first_fit(groups[models], windows)], windows)
    # [LAW:no-silent-failure] a job the plan makes that typically reaches its deadline before its first test has no
    # window, and the plan stops naming it: every test alone in a job past it would read as a test to make cheaper. A job
    # merely tried in the packing that would have none holds nothing (`Windows.capacity`).
    if windowless := sorted({job.models for job in jobs if windows.capacity(job.models) <= 0}, key=label):
        raise pytest.UsageError(
            *(
                f"a job that restores {label(models)} typically spends {windows.before(models):.1f} s before its first"
                f" test, past its tests' deadline {windows.deadline:.1f} s after its first step: it has no window"
                for models in windowless
            )
        )
    named: dict[str, list[Packing]] = defaultdict(list)
    for job in jobs:
        named[label(job.models)].append(job)
    planned = [
        Planned(
            f"{name} {index} of {len(held)}",
            tuple(Restore(each.name, cache.key, cache.path) for each, cache in caches(job.models, hub)),
            tuple(sorted(job.tests)),
            job.load,
            windows.capacity(job.models),
        )
        for name, held in sorted(named.items())
        for index, job in enumerate(held, start=1)
    ]
    unpriced = sorted({each.name for loaded in tests.values() for each in loaded} - set(prices.phases.restores))
    return Plan(LIMIT_MINUTES, windows.deadline, tuple(planned), tuple(unpriced))


def packing(held: list[str], models: frozenset[Model], prices: Prices) -> Packing:
    """A job of `held`, tests of one module, alone: its setup and its tests."""
    return Packing(tuple(held), models, prices.load(held))


def first_fit(units: list[Packing], windows: Windows) -> list[Packing]:
    """`units` packed first-fit, the costliest first: each into the first job that still holds it, else a job of its own."""
    jobs: list[Packing] = []
    for unit in sorted(units, key=lambda unit: (-unit.load, unit.tests[0])):
        fits = [index for index, job in enumerate(jobs) if windows.holds(windows.joined(job, unit))]
        if fits:
            jobs[fits[0]] = windows.joined(jobs[fits[0]], unit)
        else:
            jobs.append(unit)
    return jobs


def merged(jobs: list[Packing], windows: Windows) -> list[Packing]:
    """`jobs`, a job that fits into another, with the restores of both, merged into it, one merge at a time until none
    fits: the merge that grows the restores least, of the lightest job: a job's steps saved for the restores added."""
    merges = [
        (windows.restored(light.models - job.models), light.load, light.tests[0], into, out)
        for out, light in enumerate(jobs)
        for into, job in enumerate(jobs)
        if into != out and windows.holds(windows.joined(job, light))
    ]
    if not merges:
        return jobs
    *_, into, out = min(merges)
    return merged(
        [windows.joined(job, jobs[out]) if index == into else job for index, job in enumerate(jobs) if index != out],
        windows,
    )


def caches(models: frozenset[Model], hub: str) -> list[tuple[Model, Cache]]:
    return [(each, each.cache(hub)) for each in sorted(models, key=lambda model: model.name)]


def label(loaded: frozenset[Model]) -> str:
    return " and ".join(sorted(each.name for each in loaded)) or "no model"


@dataclass
class Planning:
    """The plugin of a run that plans the outside layer (`--plan-to`): what it collected, planned and written to `to`.
    It runs after every other hook that drops tests, so the plan is of the tests a run would have run whole."""

    to: Path
    prices: PriceList
    hub: str
    planned: Plan | None = None

    @pytest.hookimpl(trylast=True)
    def pytest_collection_modifyitems(self, items: list[pytest.Item]) -> None:
        self.planned = plan({item.nodeid: models(item) for item in items}, self.prices, self.hub)
        _ = self.to.write_text(self.planned.written())

    def pytest_terminal_summary(self, terminalreporter: pytest.TerminalReporter) -> None:
        """[LAW:nothing-unseen] each job the plan made, what it holds and what it was packed at, and every restore no run
        has priced."""
        terminalreporter.section(f"the outside plan, at {self.to}")
        if self.planned is None:
            terminalreporter.line("not planned: the collection stopped before its tests were chosen")
            return
        terminalreporter.line(
            f"{len(self.planned.collection)} tests in {len(self.planned.jobs)} jobs, each held to "
            f"{self.planned.limit_minutes} minutes, its tests ending {self.planned.deadline:.1f} s after its first step"
        )
        for job in self.planned.jobs:
            terminalreporter.line(
                f"{job.name}: {len(job.tests)} tests of {len(job.modules)} modules, packed at {job.packed:.1f} s of {job.capacity:.1f} s"
            )
        for job in [job for job in self.planned.jobs if job.over_half]:
            for test in job.tests:
                terminalreporter.line(
                    f"{test} is {job.packed:.1f} s with its module's setup, more than half a window: alone in {job.name},"
                    " it fails the run's verdict until it is made cheaper",
                    red=True,
                )
        for model in self.planned.unpriced:
            terminalreporter.line(f"no run has priced restoring {model}: counted as nothing until one does")


@dataclass
class Job:
    """The plugin of a run that is the Kth job of `plan` (`--job=PLAN:K`): it collects only the modules of the job's tests,
    runs only those tests, and ends them at the plan's deadline after the job `started`, in seconds since the epoch, as
    tests/timeouts.py ends them. A test it collected that is in no job's share it reports first, skipped before its setup
    as in no job's plan, so the run's verdict names it (tests/agreement.py) whatever stops the job."""

    plan: Plan
    index: int
    started: float

    @property
    def planned(self) -> Planned:
        return self.plan.numbered[self.index]

    def pytest_configure(self, config: pytest.Config) -> None:
        """[LAW:one-source-of-truth] the run's deadline, on the job's own clock: the job's start, which a step before any of
        its own work read, and the plan's deadline after it."""
        config.stash[timeouts.DEADLINE] = timeouts.Deadline(self.started + self.plan.deadline, RELEASE)

    def pytest_ignore_collect(self, collection_path: Path, config: pytest.Config) -> bool | None:
        if collection_path.suffix != ".py" or not collection_path.name.startswith("test_"):
            return None
        return collection_path.relative_to(config.rootpath).as_posix() not in self.planned.modules

    @pytest.hookimpl(trylast=True)
    def pytest_collection_modifyitems(self, config: pytest.Config, items: list[pytest.Item]) -> None:
        # Each test collected is the job's own, another job's, or in no job's share: the plan's collection lacked it.
        # Deselected, a test of no job's share would run in no job and fail none: the job reports it instead, and the
        # run's verdict names it with every job that reported it (tests/agreement.py). On CI its skip is a failure, as
        # every skip there is (conftest's hold).
        tests, collection = frozenset(self.planned.tests), self.plan.collection
        own: list[pytest.Item] = []
        others: list[pytest.Item] = []
        unplanned: list[pytest.Item] = []
        for item in items:
            (own if item.nodeid in tests else others if item.nodeid in collection else unplanned).append(item)
        # pytest reads skipif marks before skip marks and skips for the first true one, so a skipif first among the
        # test's marks is the reason it reports, whatever marks of its own it carries.
        for item in unplanned:
            item.add_marker(pytest.mark.skipif(True, reason=f"{UNPLANNED}: {REASON}"), append=False)
        config.hook.pytest_deselected(items=others)
        # [LAW:nothing-unseen] first: no test starts after the deadline stops one, and a skip costs nothing, so the job
        # reports each test of no job's share whatever stops it.
        items[:] = unplanned + own

    def pytest_report_collectionfinish(self, items: Sequence[pytest.Item]) -> str:
        unplanned = sum(item.nodeid not in self.plan.collection for item in items)
        return (
            f"job {self.index}, {self.planned.name}: {len(self.planned.tests)} tests planned, packed at"
            f" {self.planned.packed:.1f} s, ending {self.plan.deadline:.1f} s after the job started; {unplanned} collected"
            f" {UNPLANNED}, reported first as skipped"
        )


def job(text: str) -> tuple[Path, int]:
    """`--job`'s PLAN:K, the plan's path and the job's number, from 1."""
    path, colon, index = text.rpartition(":")
    if not (colon and index.isdecimal() and int(index) >= 1):
        raise pytest.UsageError(f"--job is PLAN:K, a plan's path and a job's number from 1, not {text!r}")
    return Path(path), int(index)


def chosen(text: str, started: float) -> Job:
    """The plugin of the job `--job` names, which `started` at that many seconds since the epoch. [LAW:no-silent-failure] a
    plan with no Kth job is refused, naming how many it has."""
    path, index = job(text)
    planned = planfile.read(path.read_text())
    if index not in planned.numbered:
        raise pytest.UsageError(f"{path} plans {len(planned.jobs)} jobs, so it has no job {index}")
    return Job(planned, index, started)
