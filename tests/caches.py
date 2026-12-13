"""What CI keeps of the run's fetches across runs: each cache's name, where it is, and the key it is kept under, a digest of
the pins of what it holds, read off them by import.

It imports the pins and nothing that loads a model, so the step that writes each job's keys (tests/cacheoutputs.py) costs
what reading the pins costs, and not the voice stack's import, seconds on a runner."""

import hashlib
import json
import platform
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import PurePosixPath

import huggingface_hub.constants
from huggingface_hub.file_download import repo_folder_name
from mlx_audio.utils import DEFAULT_ALLOW_PATTERNS
from mockrelease import MOCK
from sentences import PUNKT_TAB

from hands.brain import pinned
from hands.sessions.audit import jsonable
from hands.voice import dtln, hub, ortweb, wakemodels
from hands.voice.hub import Group


@dataclass(frozen=True)
class Cache:
    """What CI keeps across runs (outside.yml, the testbed action): its name, the paths it is made of, each from the
    checkout or absolute, and the key CI keeps it under."""

    name: str
    paths: tuple[str, ...]
    key: str


def keyed(name: str, paths: tuple[str, ...], *pins: object) -> Cache:
    """The cache `name` of `paths`, keyed on a digest of the pins of what it holds, each whole, every field of it, as the
    audit log encodes a value (jsonable): a pin that moves, or gains a field, is a new key, and the same pins are the same
    key in every process. One that is not a value, a function among them, raises here, as the module is imported."""
    digest = hashlib.sha256(json.dumps(jsonable(pins)).encode()).hexdigest()[:16]
    return Cache(name, paths, f"{name}-{digest}")


# Where pytest keeps a directory of its cache by name (`config.cache.mkdir`): `d` under its cache_dir, which this project
# leaves at pytest's default.
PYTEST_CACHE = PurePosixPath(".pytest_cache", "d")


def in_pytest_cache(name: str, *pins: object) -> Cache:
    return keyed(name, (str(PYTEST_CACHE / name),), *pins)


# What of each pin a group's fetch takes (fetches.LOADS, each the call its loading module fetches by), as the hub's allow
# patterns match: mlx_audio's fetch takes the files its own patterns match, Whisper's its whole repository, and the voiceprint
# model's its pin's one file.
TAKEN: Mapping[Group, tuple[str, ...]] = {
    "streaming": tuple(DEFAULT_ALLOW_PATTERNS),
    "smart_turn": tuple(DEFAULT_ALLOW_PATTERNS),
    "whisper": ("*",),
    "voiceprint": (hub.VOICEPRINT.file,),
}


def weights(held: frozenset[Group]) -> Cache:
    """The cache of the weights a job's tests load, the groups `held` (hub.GROUPS): the directory of each of their repositories
    in the hub's cache, each holding its own blobs and the snapshots that link into them, so a job restores its own weights
    and no others. Keyed on each group's pins and what of them its fetch takes."""
    names = sorted(held)
    pins = [pin for name in names for pin in hub.GROUPS[name]]
    return keyed(
        "weights-" + "-".join(names),
        tuple(
            f"{huggingface_hub.constants.HF_HUB_CACHE}/{repo_folder_name(repo_id=pin.repo, repo_type='model')}"
            for pin in pins
        ),
        *((name, hub.GROUPS[name], TAKEN[name]) for name in names),
    )


# [LAW:one-source-of-truth] every cache of what the run fetches, each keyed on the pins its fetch reads, read by import: a
# pin that moves takes its key with it, and one that cannot be imported fails `make check`, which imports this module, on
# the change that broke it. conftest makes the directories in pytest's cache by these names, and CI keeps each under its
# key (tests/cacheoutputs.py).
NLTK_DATA = in_pytest_cache("nltk-data", PUNKT_TAB)
DTLN_AEC = in_pytest_cache("dtln-aec", dtln.REPOSITORY, dtln.REVISION, dtln.PARTS)
WAKE_WORD = in_pytest_cache("wake-word", wakemodels.OPENWAKEWORD)
ONNXRUNTIME_WEB = in_pytest_cache("onnxruntime-web", ortweb.BUILD)
# Claude Code's build and the mock's executable are each one platform's.
CLAUDE_CODE = in_pytest_cache("claude-code", pinned.PIN.version, pinned.PIN.build(platform.machine()))
MOCK_ANTHROPIC = in_pytest_cache("mock-anthropic", MOCK, platform.system(), platform.machine())
IN_PYTEST_CACHE = (NLTK_DATA, DTLN_AEC, WAKE_WORD, ONNXRUNTIME_WEB, CLAUDE_CODE, MOCK_ANTHROPIC)
# The caches every job that runs the suite's tests keeps (the testbed action, outside.yml's test jobs). The weights each
# outside job restores are its own (`weights`), given it by the job's plan (tests/outside_jobs.py).
CACHES = IN_PYTEST_CACHE


def outputs(caches: Iterable[Cache]) -> str:
    """The step outputs CI's caches are given, as GITHUB_OUTPUT takes them: for each of `caches`, `<name>-path`, its
    paths a line each as actions/cache takes several, and `<name>-key`."""
    return "".join(
        f"{cache.name}-path<<EOF\n{''.join(f'{path}\n' for path in cache.paths)}EOF\n{cache.name}-key={cache.key}\n"
        for cache in caches
    )
