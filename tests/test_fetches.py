"""What a run fetches and what CI keeps of it across runs (tests/fetches.py, tests/caches.py, tests/cacheoutputs.py): each
test's needs read off its marks, each cache under its own name, at its directories, keyed on the pins of what it holds."""

import os
import subprocess
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import pytest
from caches import HUB_CLIENT, MODELS, Cache, Model, keyed, linux_hub
from fetches import CLAUDE_CODE, FETCHES, IN_PYTEST_CACHE, NLTK_DATA, SHARED_OUTSIDE, outputs

from hands.voice import cpuwhisper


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
    held = keyed("models", ("d",), Pin("a-repo", "a-revision"), "darwin")

    assert held.key == keyed("models", ("d",), Pin("a-repo", "a-revision"), "darwin").key
    assert held.key != keyed("models", ("d",), Pin("a-repo", "another-revision"), "darwin").key
    assert held.key != keyed("models", ("d",), Pin("a-repo", "a-revision"), "linux").key
    assert held.key != keyed("models", ("d",), FilePin("a-repo", "a-revision", "a-file"), "darwin").key
    # Each pin is held apart from the next, so two that run together are not taken for one.
    assert keyed("models", ("d",), "ab", "c").key != keyed("models", ("d",), "a", "bc").key


def test_a_cache_s_key_names_the_cache() -> None:
    assert keyed("models", ("d",), Pin("a-repo", "a-revision")).key.startswith("models-")
    assert keyed("models", ("d",), Pin("r", "v")).key != keyed("weights", ("d",), Pin("r", "v")).key


def test_a_cache_is_keyed_on_values_and_never_on_a_function() -> None:
    with pytest.raises(TypeError, match="function"):
        _ = keyed("models", ("d",), lambda: None)


def test_a_model_s_cache_is_its_repositories_in_the_hub_cache_keyed_on_its_pins_and_the_hub_client() -> None:
    model = Model("one", ("org/one", "org/two"), (Pin("org/one", "1" * 40), Pin("org/two", "2" * 40)), lambda: None)

    cache = model.cache("/hub")

    assert cache.directories == ("/hub/models--org--one", "/hub/models--org--two")
    # Where the hub's cache is does not move what is kept in it.
    assert cache.key == model.cache("/elsewhere").key
    assert cache.key == keyed("one", (), *model.pins, HUB_CLIENT).key
    moved = Model("one", model.repositories, (Pin("org/one", "3" * 40), Pin("org/two", "2" * 40)), lambda: None)
    assert cache.key != moved.cache("/hub").key


def test_ci_is_given_each_cache_s_path_and_key_under_its_name_its_directories_one_a_line() -> None:
    nltk = Cache("nltk-data", (".pytest_cache/d/nltk-data",), "nltk-data-0123456789abcdef")
    two = Cache("two-dirs", (".pytest_cache/d/one", ".pytest_cache/d/two"), "two-dirs-fedcba9876543210")

    assert outputs((nltk, two)) == (
        "CACHE_NLTK_DATA_PATH<<END_OF_CACHE_PATH\n.pytest_cache/d/nltk-data\nEND_OF_CACHE_PATH\n"
        "CACHE_NLTK_DATA_KEY=nltk-data-0123456789abcdef\n"
        "CACHE_TWO_DIRS_PATH<<END_OF_CACHE_PATH\n.pytest_cache/d/one\n.pytest_cache/d/two\nEND_OF_CACHE_PATH\n"
        "CACHE_TWO_DIRS_KEY=two-dirs-fedcba9876543210\n"
    )


def test_no_two_caches_share_a_name() -> None:
    # Two of one name would write one pair of variables, and the second's would be taken for both.
    names = [cache.name for cache in IN_PYTEST_CACHE] + [model.name for model in MODELS] + [linux_hub().name]
    assert len(set(names)) == len(names), names


def test_the_installed_linux_hub_s_cache_is_in_this_home_keyed_on_the_pins_of_what_its_fill_fetches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache = linux_hub()
    assert cache.directories == (str(Path.home() / ".cache/hands-linux-test"),)
    assert cache.key == linux_hub().key

    # Its encoder's pin moved to another digest: a fill that fetches another file is another cache.
    encoder, *rest = cpuwhisper.WEIGHTS
    monkeypatch.setattr(cpuwhisper, "WEIGHTS", (replace(encoder, digest="0" * 64), *rest))
    assert linux_hub().key != cache.key


def test_every_need_a_test_can_have_is_fetched_by_one_fetch() -> None:
    needs = {NLTK_DATA.name} | SHARED_OUTSIDE | {model.name for model in MODELS}

    assert sorted(fetch.name for fetch in FETCHES) == sorted(needs)


def test_ci_keeps_a_directory_of_pytest_s_cache_where_the_run_fetches_into_it(pytestconfig: pytest.Config) -> None:
    [directory] = CLAUDE_CODE.directories
    assert pytestconfig.cache.mkdir(CLAUDE_CODE.name) == pytestconfig.rootpath / directory


@pytest.mark.outside
def test_every_cache_s_key_is_the_same_in_the_process_ci_writes_it_in(tmp_path: Path) -> None:
    # CI writes the keys in one process and finds them again in the next day's: a key that is not the same in every
    # process is a cache that is never found.
    step = tmp_path / "step"
    _ = subprocess.run(
        [sys.executable, Path(__file__).parent / "cacheoutputs.py"],
        env={**os.environ, "GITHUB_ENV": str(step)},
        check=True,
    )

    assert step.read_text() == outputs(IN_PYTEST_CACHE)


@pytest.mark.outside
def test_ci_is_given_the_linux_hub_s_cache_by_the_key_and_path_this_process_has(tmp_path: Path) -> None:
    step = tmp_path / "step"
    _ = subprocess.run(
        [sys.executable, Path(__file__).parent / "caches.py", "linux-hub"],
        env={**os.environ, "GITHUB_OUTPUT": str(step)},
        check=True,
    )

    cache = linux_hub()
    assert step.read_text() == f"key={cache.key}\npath={cache.path}\n"
