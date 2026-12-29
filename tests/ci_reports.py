"""Report unexpected skips without loading the desktop testbed."""

import os
from collections.abc import Generator

import pytest


def in_ci[R: pytest.TestReport | pytest.CollectReport](report: R) -> R:
    """An unexpected skip fails in CI with its original reason."""
    # [LAW:no-silent-failure] Missing runner prerequisites stay visible in the verdict.
    if os.environ.get("CI") == "true" and report.skipped and not hasattr(report, "wasxfail"):
        assert isinstance(report.longrepr, tuple), report.longrepr
        report.outcome = "failed"
        report.longrepr = f"{report.longrepr[2]}, in CI, where every test runs"
    return report


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport() -> Generator[None, pytest.TestReport, pytest.TestReport]:
    return in_ci((yield))


@pytest.hookimpl(wrapper=True)
def pytest_make_collect_report() -> Generator[None, pytest.CollectReport, pytest.CollectReport]:
    return in_ci((yield))
