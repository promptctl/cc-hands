"""CI's cache of each group of weights (tests/weight_caches.py): keyed on the group's pins, at the hub cache's own paths, and
read from a runner with nothing installed."""

import ast
import os
import runpy
import sys
from pathlib import Path

import huggingface_hub.constants
import pytest
from huggingface_hub.file_download import repo_folder_name

import weight_caches
from hands.voice import hub

HUB = Path(hub.__file__)
# What `python3 -I tests/weight_caches.py` runs of the tree besides itself: hub.py and the packages above it.
READ = (HUB.parent.parent / "__init__.py", HUB.parent / "__init__.py", HUB)
PINS = [pin for held in hub.GROUPS.values() for pin in held]


def test_ci_reads_each_groups_key_and_directories() -> None:
    lines = weight_caches.github_output().splitlines()
    for group, held in hub.GROUPS.items():
        assert f"{group}_key={weight_caches.key(group)}" in lines
        start = lines.index(f"{group}_paths<<EOF")
        assert lines[start + 1 : start + 1 + len(held)] == [f"{weight_caches.CACHE}/{weight_caches.directory(pin)}" for pin in held]
        assert lines[start + 1 + len(held)] == "EOF"


def test_the_cache_and_its_directories_are_where_huggingface_hub_keeps_them_when_nothing_moves_it(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("HF_HOME", "XDG_CACHE_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        monkeypatch.delenv(name, raising=False)
    # The module's own sum, made again with nothing moving it, and the imported module, which a run has moved, left alone.
    assert os.path.expanduser(weight_caches.CACHE) == runpy.run_path(huggingface_hub.constants.__file__)["HF_HUB_CACHE"]
    assert [weight_caches.directory(pin) for pin in PINS] == [repo_folder_name(repo_id=pin.repo, repo_type="model") for pin in PINS]


def beyond_the_standard_library(path: Path) -> set[str]:
    """What `path` imports, by its full name, that is not of the standard library."""
    tree = ast.parse(path.read_text())
    imported = {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
    imported |= {f"{node.module}.{alias.name}" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) for alias in node.names}
    return {name for name in imported if name.split(".")[0] not in sys.stdlib_module_names}


def test_what_ci_reads_imports_the_pins_and_the_standard_library_alone_since_ci_reads_it_with_nothing_installed() -> None:
    assert beyond_the_standard_library(Path(weight_caches.__file__)) == {"hands.voice.hub"}
    assert {str(path): beyond_the_standard_library(path) for path in READ} == {str(path): set() for path in READ}


@pytest.mark.parametrize("moved", [hub.Pin(hub.WHISPER.repo, "0" * 40), hub.Pin("someone/else", hub.WHISPER.revision), hub.FilePin(hub.WHISPER.repo, hub.WHISPER.revision, "model.bin")])
def test_a_weight_moved_to_another_revision_repository_or_file_is_a_new_key(moved: hub.Pin) -> None:
    assert weight_caches.fingerprint((moved,)) != weight_caches.fingerprint(hub.GROUPS["whisper"])
