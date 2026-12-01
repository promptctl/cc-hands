"""[LAW:single-enforcer] a fixture's setup and its teardown, each run inside a context a plugin names, wherever pytest runs
the teardown: the one bracket tests/timeouts.py and tests/clockwatch.py hold a fixture's work in."""

from collections.abc import Callable, Generator
from contextlib import AbstractContextManager, ExitStack
from typing import Literal

import pytest

type Phase = Literal["setup", "teardown"]


def bracketed(
    request: pytest.FixtureRequest, within: Callable[[Phase], AbstractContextManager[object]]
) -> Generator[None, object, object]:
    """The body of a `pytest_fixture_setup` wrapper running the setup of the fixture `request` sets up inside
    `within("setup")`, and its teardown inside `within("teardown")`."""
    # Finalizers run last-added first, so these two bracket the teardown the fixture's own setup adds. The second is added
    # inside the setup's context, before it ends: tests/timeouts.py re-arms the test's timer there, and a bound with next
    # to nothing left fires at once.
    teardown = ExitStack()
    request.addfinalizer(teardown.close)
    with within("setup"):
        value = yield
        request.addfinalizer(lambda: teardown.enter_context(within("teardown")))
    return value
