"""The weights hands loads from the hub (src/hands/voice/hub.py), by the groups it loads them in: a run fetches the groups its
tests load."""

from pathlib import Path
from typing import get_args

import pytest
from fetches import LOADS, Fetches

from hands.voice import hub


def test_every_group_a_name_can_give_has_its_pins_and_no_other_does() -> None:
    assert set(get_args(hub.Group)) == set(hub.GROUPS)


def test_every_group_is_fetched_by_the_module_that_loads_it_and_no_other_is() -> None:
    assert set(LOADS) == set(hub.GROUPS)


@pytest.mark.parametrize(
    "weights",
    [None, frozenset[hub.Group](), frozenset[hub.Group]({"whisper", "streaming"})],
    ids=["held", "none", "two"],
)
def test_the_groups_a_run_fetches_reach_its_fetch_process_as_they_were_given(
    weights: frozenset[hub.Group] | None,
) -> None:
    fetches = Fetches(Path("/n"), Path("/w"), Path("/c"), Path("/m"), Path("/d"), Path("/r"), {}, weights)
    assert Fetches.read(fetches.written()) == fetches
