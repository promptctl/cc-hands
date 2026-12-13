"""What a run fetches and what CI keeps of it across runs (tests/fetches.py, tests/caches.py, tests/cacheoutputs.py): each
test's needs read off its marks, each cache under its own name, at its directories, keyed on the pins of what it holds."""

import json
import os
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest
from caches import HUB_CLIENT, MODELS, PAIR, WHISPER, Cache, Model, keyed
from fetches import CLAUDE_CODE, FETCHES, IN_PYTEST_CACHE, NLTK_DATA, SHARED_OUTSIDE, outputs
from huggingface_hub.file_download import repo_folder_name

from hands.voice.hubmodels import Snapshot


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


def test_a_model_s_cache_is_its_repositories_in_the_hub_cache_keyed_on_their_pins_and_the_hub_client() -> None:
    one = Snapshot("org/one", "1" * 40, ("*.json",))
    model = Model("one", (one,))

    cache = model.cache("/hub")

    assert cache.directories == ("/hub/models--org--one",)
    # Where the hub's cache is does not move what is kept in it.
    assert cache.key == model.cache("/elsewhere").key
    assert cache.key == keyed("one", (), (one,), HUB_CLIENT).key
    assert cache.key != Model("one", (Snapshot("org/one", "2" * 40, ("*.json",)),)).cache("/hub").key


@pytest.mark.parametrize("model", MODELS, ids=[model.name for model in MODELS])
def test_a_model_s_directories_are_where_the_hub_client_keeps_its_repositories(model: Model) -> None:
    assert [each.folder for each in model.snapshots] == [
        repo_folder_name(repo_id=each.repo, repo_type="model") for each in model.snapshots
    ]


def test_a_model_is_fetched_into_its_cache_as_its_pins_name_it() -> None:
    [recognizer, diarizer] = PAIR.downloads()

    assert shlex.split(recognizer)[:8] == [
        "uvx",
        "--from",
        HUB_CLIENT,
        "hf",
        "download",
        PAIR.snapshots[0].repo,
        "--revision",
        PAIR.snapshots[0].revision,
    ]
    assert shlex.split(recognizer)[8:] == [
        argument for pattern in PAIR.snapshots[0].patterns for argument in ("--include", pattern)
    ]
    assert shlex.split(diarizer)[5] == PAIR.snapshots[1].repo
    assert shlex.split(WHISPER.downloads()[0])[8:] == ["--include", "*"]


def test_ci_is_given_each_cache_s_path_and_key_under_its_name() -> None:
    nltk = Cache("nltk-data", (".pytest_cache/d/nltk-data",), "nltk-data-0123456789abcdef")
    claude = Cache("claude-code", (".pytest_cache/d/claude-code",), "claude-code-fedcba9876543210")

    assert outputs((nltk, claude)) == (
        "CACHE_NLTK_DATA_PATH=.pytest_cache/d/nltk-data\nCACHE_NLTK_DATA_KEY=nltk-data-0123456789abcdef\n"
        "CACHE_CLAUDE_CODE_PATH=.pytest_cache/d/claude-code\nCACHE_CLAUDE_CODE_KEY=claude-code-fedcba9876543210\n"
    )


def test_no_two_caches_share_a_name() -> None:
    # Two of one name would write one pair of variables, and the second's would be taken for both.
    names = [cache.name for cache in IN_PYTEST_CACHE] + [model.name for model in MODELS]
    assert len(set(names)) == len(names), names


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
def test_a_job_with_no_environment_built_keys_each_model_s_cache_as_the_run_does(tmp_path: Path) -> None:
    # The fill job runs the standard library's Python on the checkout alone, with the source on its path.
    root = Path(__file__).resolve().parent.parent
    printed = subprocess.run(
        [
            *(
                "/usr/bin/env",
                "-i",
                f"PATH={os.environ['PATH']}",
                f"PYTHONPATH={root / 'src'}",
                f"HF_HUB_CACHE={tmp_path}",
            ),
            *(sys.executable, "-S", root / "tests" / "caches.py"),
        ],
        capture_output=True,
        text=True,
        check=True,
    )

    assert json.loads(printed.stdout) == [
        {
            "model": model.name,
            "key": model.cache(str(tmp_path)).key,
            "path": "\n".join(model.cache(str(tmp_path)).directories),
            "downloads": model.downloads(),
        }
        for model in MODELS
    ]
