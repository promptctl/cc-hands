"""What CI keeps of the run's fetches across runs (tests/fetches.py, outside.yml): each cache under its own name, at its
directory, keyed on the pins of what it holds."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
from fetches import CACHES, CLAUDE_CODE, Cache, outputs


def test_a_cache_s_key_moves_with_any_pin_of_what_it_holds() -> None:
    held = Cache("models", ".pytest_cache/d/models", ("a-repo", "a-revision"))

    assert held.key == Cache("models", ".pytest_cache/d/models", ("a-repo", "a-revision")).key
    assert held.key != Cache("models", ".pytest_cache/d/models", ("a-repo", "another-revision")).key
    assert held.key != Cache("models", ".pytest_cache/d/models", ("a-repo", "a-revision", "a-file")).key
    # Each pin is held apart from the next, so two that run together are not taken for one.
    assert Cache("models", "d", ("ab", "c")).key != Cache("models", "d", ("a", "bc")).key


def test_a_cache_s_key_names_the_cache() -> None:
    assert Cache("models", "d", ("a-repo",)).key.startswith("models-")
    assert Cache("models", "d", ("a-repo",)).key != Cache("weights", "d", ("a-repo",)).key


def test_ci_is_given_each_cache_s_path_and_key_under_its_name() -> None:
    models = Cache("models", ".pytest_cache/d/models", ("a-repo",))
    hub = Cache("hub", "/home/runner/.cache/huggingface/hub", ("b-repo",))

    assert outputs((models, hub)) == (
        f"models-path=.pytest_cache/d/models\nmodels-key={models.key}\n"
        f"hub-path=/home/runner/.cache/huggingface/hub\nhub-key={hub.key}\n"
    )


def test_no_two_caches_share_a_name() -> None:
    # Two of one name would write one pair of outputs, and the second's would be taken for both.
    names = [cache.name for cache in CACHES]
    assert len(set(names)) == len(names), names


def test_ci_keeps_a_directory_of_pytest_s_cache_where_the_run_fetches_into_it(pytestconfig: pytest.Config) -> None:
    assert pytestconfig.cache.mkdir(CLAUDE_CODE.name) == pytestconfig.rootpath / CLAUDE_CODE.directory


@pytest.mark.outside
def test_every_cache_s_key_is_the_same_in_another_process(tmp_path: Path) -> None:
    # CI writes the keys in one process and finds them again in the next day's: a key that is not the same in every
    # process is a cache that is never found.
    written = tmp_path / "outputs"
    _ = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, fetches; open(sys.argv[1], 'w').write(fetches.outputs(fetches.CACHES))",
            written,
        ],
        env={**os.environ, "PYTHONPATH": str(Path(__file__).parent)},
        check=True,
    )

    assert written.read_text() == outputs(CACHES)
