"""What CI keeps of the run's fetches across runs (tests/caches.py, tests/cacheoutputs.py): each cache under its own name,
at its paths, keyed on the pins of what it holds."""

import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest
from caches import CACHES, CLAUDE_CODE, Cache, keyed, outputs


@dataclass(frozen=True)
class Pin:
    repo: str
    revision: str


@dataclass(frozen=True)
class FilePin:
    repo: str
    revision: str
    file: str


def test_a_cache_s_key_moves_with_any_field_of_any_pin_of_what_it_holds() -> None:
    held = keyed("models", (".pytest_cache/d/models",), Pin("a-repo", "a-revision"), "darwin")

    assert held.key == keyed("models", (".pytest_cache/d/models",), Pin("a-repo", "a-revision"), "darwin").key
    assert held.key != keyed("models", (".pytest_cache/d/models",), Pin("a-repo", "another-revision"), "darwin").key
    assert held.key != keyed("models", (".pytest_cache/d/models",), Pin("a-repo", "a-revision"), "linux").key
    assert (
        held.key
        != keyed("models", (".pytest_cache/d/models",), FilePin("a-repo", "a-revision", "a-file"), "darwin").key
    )
    # Each pin is held apart from the next, so two that run together are not taken for one.
    assert keyed("models", ("d",), "ab", "c").key != keyed("models", ("d",), "a", "bc").key


def test_a_cache_s_key_names_the_cache() -> None:
    assert keyed("models", ("d",), Pin("a-repo", "a-revision")).key.startswith("models-")
    assert (
        keyed("models", ("d",), Pin("a-repo", "a-revision")).key
        != keyed("weights", ("d",), Pin("a-repo", "a-revision")).key
    )


def test_a_cache_is_keyed_on_values_and_never_on_a_function() -> None:
    with pytest.raises(TypeError, match="function"):
        _ = keyed("models", ("d",), lambda: None)


def test_ci_is_given_each_cache_s_paths_and_key_under_its_name() -> None:
    models = Cache("models", (".pytest_cache/d/models",), "models-0123456789abcdef")
    pair = Cache("pair", ("/hub/models--a--recognizer", "/hub/models--a--diarizer"), "pair-fedcba9876543210")

    assert outputs((models, pair)) == (
        "models-path<<EOF\n.pytest_cache/d/models\nEOF\nmodels-key=models-0123456789abcdef\n"
        "pair-path<<EOF\n/hub/models--a--recognizer\n/hub/models--a--diarizer\nEOF\npair-key=pair-fedcba9876543210\n"
    )


def test_no_two_caches_share_a_name() -> None:
    # Two of one name would write one pair of outputs, and the second's would be taken for both.
    names = [cache.name for cache in CACHES]
    assert len(set(names)) == len(names), names


def test_ci_keeps_a_directory_of_pytest_s_cache_where_the_run_fetches_into_it(pytestconfig: pytest.Config) -> None:
    assert [pytestconfig.rootpath / path for path in CLAUDE_CODE.paths] == [pytestconfig.cache.mkdir(CLAUDE_CODE.name)]


@pytest.mark.outside
def test_every_cache_s_key_is_the_same_in_the_process_ci_writes_it_in(tmp_path: Path) -> None:
    # CI writes the keys in one process and finds them again in the next day's: a key that is not the same in every
    # process is a cache that is never found.
    step = tmp_path / "step"
    _ = subprocess.run(
        [sys.executable, Path(__file__).parent / "cacheoutputs.py"],
        env={**os.environ, "GITHUB_OUTPUT": str(step)},
        check=True,
    )

    assert step.read_text() == outputs(CACHES)
