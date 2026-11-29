"""The weights hands loads from the hub (src/hands/voice/hub.py): CI keys a cache of each group on its pins, from a runner with
nothing installed, and a run fetches the groups its tests load."""

import ast
import os
import runpy
import sys
from pathlib import Path

import huggingface_hub.constants
import pytest
from huggingface_hub.file_download import repo_folder_name

from fetches import LOADS, Fetches
from hands.voice import hub

HUB = Path(hub.__file__)
PINS = [pin for held in hub.GROUPS.values() for pin in held]


def test_ci_reads_each_groups_key_and_directories() -> None:
    lines = hub.github_output().splitlines()
    for group, held in hub.GROUPS.items():
        assert f"{group}_key={hub.key(group)}" in lines
        start = lines.index(f"{group}_paths<<EOF")
        assert lines[start + 1 : start + 1 + len(held)] == [f"{hub.CACHE}/{pin.directory}" for pin in held]
        assert lines[start + 1 + len(held)] == "EOF"


def test_the_cache_and_its_directories_are_where_huggingface_hub_keeps_them_when_nothing_moves_it(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("HF_HOME", "XDG_CACHE_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        monkeypatch.delenv(name, raising=False)
    # The module's own sum, made again with nothing moving it, and the imported module, which a run has moved, left alone.
    assert os.path.expanduser(hub.CACHE) == runpy.run_path(huggingface_hub.constants.__file__)["HF_HUB_CACHE"]
    assert [pin.directory for pin in PINS] == [repo_folder_name(repo_id=pin.repo, repo_type="model") for pin in PINS]


def test_the_module_imports_nothing_but_the_standard_library_since_ci_reads_it_with_nothing_installed() -> None:
    imported = {alias.name.split(".")[0] for node in ast.walk(ast.parse(HUB.read_text())) if isinstance(node, ast.Import) for alias in node.names}
    imported |= {(node.module or "").split(".")[0] for node in ast.walk(ast.parse(HUB.read_text())) if isinstance(node, ast.ImportFrom)}
    assert imported <= set(sys.stdlib_module_names)


@pytest.mark.parametrize("moved", [hub.Pin(hub.WHISPER.repo, "0" * 40), hub.Pin("someone/else", hub.WHISPER.revision), hub.FilePin(hub.WHISPER.repo, hub.WHISPER.revision, "model.bin")])
def test_a_weight_moved_to_another_revision_repository_or_file_is_a_new_key(moved: hub.Pin) -> None:
    assert hub.fingerprint((moved,)) != hub.fingerprint(hub.GROUPS["whisper"])


def test_every_group_is_fetched_by_the_module_that_loads_it_and_no_other_is() -> None:
    assert set(LOADS) == set(hub.GROUPS)


@pytest.mark.parametrize("weights", [None, frozenset[str](), frozenset({"whisper", "streaming"})], ids=["held", "none", "two"])
def test_the_groups_a_run_fetches_reach_its_fetch_process_as_they_were_given(weights: frozenset[str] | None) -> None:
    fetches = Fetches(Path("/n"), Path("/w"), Path("/c"), Path("/m"), Path("/d"), Path("/r"), {}, weights)
    assert Fetches.read(fetches.written()) == fetches
