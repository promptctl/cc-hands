"""The unit layer is what passes with the outside refused by the OS (tests/offline.py, tests/unit.sb): in a `--layer` run a
test cannot start a process, bind a socket, or read the weights the run fetched, and in any other run it can. These are
unit tests, so they run in the layer's own hold and prove it from inside it, since a held process cannot start another
held one; and they pass in the full run, where the same calls are allowed."""

import argparse
import shutil
import socket
import subprocess

import pytest
from conftest import LAYERS, REFUSED, RUN, fetched_weights, held, layer_named, layered, refused, weighed, weights_of
from fetches import EVERY, groups


def test_a_process_start_is_refused_in_a_layer_run_and_made_in_any_other(pytestconfig: pytest.Config) -> None:
    if held(pytestconfig):
        with pytest.raises(PermissionError):
            subprocess.run(["/usr/bin/true"], check=False)
    else:
        assert subprocess.run(["/usr/bin/true"], check=False).returncode == 0


def test_a_socket_bound_on_loopback_is_refused_in_a_layer_run_and_bound_in_any_other(
    pytestconfig: pytest.Config,
) -> None:
    if held(pytestconfig):
        with pytest.raises(PermissionError):
            socket.create_server(("127.0.0.1", 0))
    else:
        socket.create_server(("127.0.0.1", 0)).close()


def test_the_fetched_weights_are_unread_in_a_layer_run_and_read_in_any_other(pytestconfig: pytest.Config) -> None:
    weights = pytestconfig.stash[RUN].wake_word
    if held(pytestconfig):
        with pytest.raises(PermissionError):
            weights.stat()
    else:
        assert weights.is_dir()


def test_a_look_at_a_tool_finds_it_where_a_process_cannot_be_started() -> None:
    assert shutil.which("true") is not None


# What each outside reach does as a test, in a session of its own run in process, so it is held as this run is: the
# reach, then its verdict in a layer run and in any other.
REACHES = {
    "starts_a_process": "import subprocess\n\ndef test_it():\n    subprocess.run(['/usr/bin/true'], check=False)\n",
    "binds_a_socket": "import socket\n\ndef test_it():\n    socket.create_server(('127.0.0.1', 0)).close()\n",
    "reads_the_weights": "from pathlib import Path\n\ndef test_it():\n    Path({weights!r}).stat()\n",
}


@pytest.mark.parametrize("reach", REACHES)
def test_a_test_that_reaches_outside_fails_in_a_layer_run_and_passes_in_any_other(
    reach: str, pytester: pytest.Pytester, pytestconfig: pytest.Config
) -> None:
    pytester.makepyfile(test_inner_reach=REACHES[reach].format(weights=str(pytestconfig.stash[RUN].wake_word)))
    outcome = pytester.runpytest_inprocess("-p", "no:asyncio", "-p", "no:cacheprovider").parseoutcomes()
    assert outcome.get("failed" if held(pytestconfig) else "passed") == 1, outcome


def test_a_fixture_that_reaches_outside_fails_every_test_that_uses_it_whichever_is_first(
    pytester: pytest.Pytester, pytestconfig: pytest.Config
) -> None:
    pytester.makepyfile(
        test_inner_shared="import subprocess\nimport pytest\n\n@pytest.fixture(scope='module')\ndef party():\n    subprocess.run(['/usr/bin/true'], check=False)\n\ndef test_first(party):\n    pass\n\ndef test_second(party):\n    pass\n\ndef test_third():\n    pass\n"
    )
    outcome = pytester.runpytest_inprocess("-p", "no:asyncio", "-p", "no:cacheprovider").parseoutcomes()
    if held(pytestconfig):
        assert (outcome.get("errors"), outcome.get("passed")) == (2, 1), outcome
    else:
        assert outcome.get("passed") == 3, outcome


def test_a_layer_run_takes_the_tests_no_mark_sends_outside_or_the_ones_that_it_does(pytester: pytest.Pytester) -> None:
    items = pytester.getitems(
        "import pytest\n\ndef test_in():\n    pass\n\n@pytest.mark.outside\ndef test_out():\n    pass\n"
    )
    unit, audit = list(items), list(items)
    layered(items[0].config, unit, LAYERS["unit"])
    layered(items[0].config, audit, LAYERS["audit"])
    assert [item.name for item in unit] == ["test_in"]
    assert [item.name for item in audit] == ["test_out"]
    (strict,) = audit[0].iter_markers("xfail")
    assert strict.kwargs["strict"] is True


def test_the_outside_layer_takes_the_tests_marked_outside_and_holds_them_to_nothing(pytester: pytest.Pytester) -> None:
    items = pytester.getitems(
        "import pytest\n\ndef test_in():\n    pass\n\n@pytest.mark.outside\ndef test_out():\n    pass\n"
    )
    outside = list(items)
    layered(items[0].config, outside, LAYERS["outside"])
    assert [item.name for item in outside] == ["test_out"]
    assert not list(outside[0].iter_markers("xfail"))
    assert not held(items[0].config)


WEIGHED = """
import pytest

@pytest.mark.outside
def test_none():
    pass

@pytest.mark.outside
@pytest.mark.weights("whisper")
def test_whisper():
    pass

@pytest.mark.outside
@pytest.mark.weights("whisper", "smart_turn")
def test_both():
    pass

@pytest.mark.outside
@pytest.mark.weights("smart_turn")
@pytest.mark.weights("whisper")
def test_both_by_two_marks():
    pass
"""


@pytest.mark.parametrize(
    ("asked", "taken"),
    [
        ("none", ["test_none"]),
        ("whisper", ["test_whisper"]),
        ("smart_turn,whisper", ["test_both", "test_both_by_two_marks"]),
    ],
)
def test_a_run_told_its_weights_takes_the_tests_that_load_exactly_those(
    asked: str, taken: list[str], pytester: pytest.Pytester
) -> None:
    items = pytester.getitems(WEIGHED)
    chosen = list(items)
    weighed(items[0].config, chosen, groups(asked))
    assert [item.name for item in chosen] == taken


def test_a_test_loads_what_its_weights_marks_name_together(pytester: pytest.Pytester) -> None:
    both = {item.name: weights_of(item) for item in pytester.getitems(WEIGHED)}
    assert both["test_none"] == frozenset()
    assert both["test_both_by_two_marks"] == frozenset({"smart_turn", "whisper"})


def test_weights_are_group_names_of_the_pins_or_none_and_nothing_else() -> None:
    assert groups("none") == frozenset()
    assert groups("whisper,smart_turn") == groups("smart_turn,whisper") == frozenset({"whisper", "smart_turn"})
    for named, unknown in (("whisper,wispr", r"\['wispr'\]"), ("", r"\[''\]")):
        with pytest.raises(argparse.ArgumentTypeError, match=unknown):
            groups(named)


def test_a_weights_mark_naming_a_group_the_pins_do_not_have_stops_the_run_naming_the_test(
    pytester: pytest.Pytester,
) -> None:
    (item,) = pytester.getitems("import pytest\n\n@pytest.mark.weights('wispr')\ndef test_misnamed():\n    pass\n")
    with pytest.raises(pytest.UsageError, match=r"test_misnamed is marked to load the weights \['wispr'\]"):
        _ = weights_of(item)


def test_an_audit_reads_its_strict_expected_failure_before_a_quarantines(pytester: pytest.Pytester) -> None:
    [item] = pytester.getitems("import pytest\n\n@pytest.mark.outside\ndef test_out():\n    pass\n")
    item.add_marker(pytest.mark.xfail(reason="quarantined", strict=False))
    layered(item.config, [item], LAYERS["audit"])
    assert next(item.iter_markers("xfail")).kwargs["strict"] is True


def failed_with(text: str) -> pytest.TestReport:
    return pytest.TestReport("test_x.py::test_it", ("test_x.py", 0, "test_it"), {}, "failed", text, "call")


def test_a_failure_the_unit_layer_refused_says_what_the_layer_is_and_no_other_failure_does() -> None:
    assert refused(
        failed_with("PermissionError: [Errno 1] Operation not permitted: 'tmux'"), LAYERS["unit"]
    ).sections == [("the unit layer", REFUSED)]
    assert refused(failed_with("AssertionError: 1 == 2"), LAYERS["unit"]).sections == []
    assert (
        refused(failed_with("PermissionError: [Errno 1] Operation not permitted: 'tmux'"), LAYERS["audit"]).sections
        == []
    )
    assert refused(failed_with("PermissionError: [Errno 1] Operation not permitted: 'tmux'"), None).sections == []


def test_a_layer_is_one_of_the_layers_by_its_name_and_nothing_else() -> None:
    assert layer_named("audit") == LAYERS["audit"]
    with pytest.raises(argparse.ArgumentTypeError, match="--layer is unit, audit, outside, not 'units'"):
        _ = layer_named("units")


def test_a_held_run_fetches_no_weights_and_is_refused_any_and_another_fetches_what_it_is_told_or_every_group() -> None:
    assert fetched_weights(LAYERS["unit"], None) is None
    for name in ("unit", "audit"):
        with pytest.raises(pytest.UsageError, match=f"the {name} layer's hold reads none"):
            fetched_weights(LAYERS[name], frozenset())
    assert fetched_weights(LAYERS["outside"], None) == fetched_weights(None, None) == EVERY
    assert fetched_weights(LAYERS["outside"], frozenset({"whisper"})) == frozenset({"whisper"})
