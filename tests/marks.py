"""What a test's marks say it needs: the outside (`outside`), and the speech models it loads (`loads`). [LAW:single-enforcer]
the one reader of both, so what a run fetches (tests/fetches.py), which layer takes a test (conftest) and how CI's jobs
group the outside tests (tests/outsideplan.py) are read off the same marks the same way."""

from typing import cast

import pytest
from caches import MODELS, Model


def needs_the_outside(item: pytest.Item) -> bool:
    """Whether a mark on `item` or on its module says it needs the outside."""
    return item.get_closest_marker("outside") is not None


def models(item: pytest.Item) -> frozenset[Model]:
    """The speech models an outside test loads, as `loads` marks on it or on its module name them: a module's mark speaks
    for its outside tests, since a unit test reads no weights (the unit layer's hold refuses it the hub's cache).
    [LAW:parse-dont-validate] a mark that names anything but one of caches.MODELS stops the run, naming the test."""
    marked = [each for mark in item.iter_markers("loads") for each in cast(tuple[object, ...], mark.args)]
    loaded = frozenset(each for each in MODELS if each in marked)
    if strays := [each for each in marked if each not in loaded]:
        raise pytest.UsageError(
            f"{item.nodeid} loads {strays!r}: a `loads` mark names models of tests/caches.py's MODELS"
        )
    return loaded if needs_the_outside(item) else frozenset()
