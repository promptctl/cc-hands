"""The unit layer is what passes with the outside refused by the OS (tests/offline.py, tests/unit.sb): in a `--layer` run a
test cannot start a process, bind a socket, read the weights the run fetched, or look up a system service but Metal's
shader compiler, and in any other run it can. These are unit tests, so they run in the layer's own hold and prove it from
inside it, since a held process cannot start another held one; and they pass in the full run, where the same calls are
allowed."""

import shutil
import socket
import subprocess
import zlib
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol, cast

import mlx.core as mx
import pytest
from conftest import REFUSED, RUN, held, layered, refused

from hands.voice import mlxthread
from hands.voice.mlxthread import OnMLX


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


class _Kernel(Protocol):
    """A custom Metal kernel as MLX calls one, which mlx's stub leaves an object."""

    def __call__(
        self,
        *,
        inputs: Sequence[mx.array],
        grid: tuple[int, int, int],
        threadgroup: tuple[int, int, int],
        output_shapes: Sequence[Sequence[int]],
        output_dtypes: Sequence[mx.Dtype],
    ) -> list[mx.array]: ...


def test_a_metal_kernel_no_cache_holds_is_compiled_in_a_layer_run_and_in_any_other(tmp_path: Path) -> None:
    # Metal's shader compiler is the one system service the unit layer lets through (tests/unit.sb). The kernel is named
    # for this run's own folder, which no earlier run had, so no shader cache holds it and Metal compiles it there.
    kernel = cast(
        _Kernel,
        mx.fast.metal_kernel(
            name=f"unit_layer_{zlib.crc32(str(tmp_path).encode())}",
            input_names=["given"],
            output_names=["plus_one"],
            source="uint i = thread_position_in_grid.x; plus_one[i] = given[i] + 1.0f;",
        ),
    )

    def run(_: OnMLX) -> object:
        (plus_one,) = kernel(
            inputs=[mx.zeros(1)],
            grid=(1, 1, 1),
            threadgroup=(1, 1, 1),
            output_shapes=[(1,)],
            output_dtypes=[mx.float32],
        )
        return plus_one.tolist()

    assert mlxthread.call(run) == [1.0]


def test_a_look_at_a_tool_finds_it_where_a_process_cannot_be_started() -> None:
    assert shutil.which("true") is not None


# What each outside reach does as a test, in a session of its own run in process, so it is held as this run is: the
# reach, then its verdict in a layer run and in any other.
REACHES = {
    "starts_a_process": "import subprocess\n\ndef test_it():\n    subprocess.run(['/usr/bin/true'], check=False)\n",
    "binds_a_socket": "import socket\n\ndef test_it():\n    socket.create_server(('127.0.0.1', 0)).close()\n",
    "reads_the_weights": "from pathlib import Path\n\ndef test_it():\n    Path({weights!r}).stat()\n",
    "looks_up_a_system_service": "import offline\n\ndef test_it():\n    assert offline.looked_up(offline.COREAUDIOD) == 'KERN_SUCCESS'\n",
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
    layered(items[0].config, unit, "unit")
    layered(items[0].config, audit, "audit")
    assert [item.name for item in unit] == ["test_in"]
    assert [item.name for item in audit] == ["test_out"]
    (strict,) = audit[0].iter_markers("xfail")
    assert strict.kwargs["strict"] is True


def test_an_audit_reads_its_strict_expected_failure_before_a_quarantines(pytester: pytest.Pytester) -> None:
    [item] = pytester.getitems("import pytest\n\n@pytest.mark.outside\ndef test_out():\n    pass\n")
    item.add_marker(pytest.mark.xfail(reason="quarantined", strict=False))
    layered(item.config, [item], "audit")
    assert next(item.iter_markers("xfail")).kwargs["strict"] is True


def failed_with(text: str) -> pytest.TestReport:
    return pytest.TestReport("test_x.py::test_it", ("test_x.py", 0, "test_it"), {}, "failed", text, "call")


def test_a_failure_the_unit_layer_refused_says_what_the_layer_is_and_no_other_failure_does() -> None:
    assert refused(failed_with("PermissionError: [Errno 1] Operation not permitted: 'tmux'"), "unit").sections == [
        ("the unit layer", REFUSED)
    ]
    assert refused(failed_with("AssertionError: 1 == 2"), "unit").sections == []
    assert refused(failed_with("PermissionError: [Errno 1] Operation not permitted: 'tmux'"), None).sections == []
