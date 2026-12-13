"""Every cache CI keeps of what a run fetches: its name, where it is and the key it is kept under, keyed on the pins of what
it holds. The speech models a test loads are kept one cache to a model, so a job restores only the models its tests load.

The standard library alone, so a job with no environment built keys the models' caches and fetches them:

    PYTHONPATH=src HF_HUB_CACHE=<dir> python3 tests/caches.py

prints each model's cache, as JSON: its name, its key, the directories it keeps under the hub cache HF_HUB_CACHE names,
and the `hf download` commands that fill them, with the hub client uv.lock locks."""

import hashlib
import json
import os
import shlex
import tomllib
from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path, PurePath
from typing import cast

from hands.voice import hubmodels
from hands.voice.hubmodels import Snapshot

LOCK = Path(__file__).resolve().parent.parent / "uv.lock"


@dataclass(frozen=True)
class Cache:
    """A cache CI keeps across runs: its name, the directories it keeps, and the key CI keeps it under."""

    name: str
    directories: tuple[str, ...]
    key: str


def encoded(value: object) -> object:
    """A pin as JSON holds it, every field of a dataclass, for `json.dumps` to call on what it cannot write itself.
    [LAW:no-silent-failure] anything else, a function among them, raises: a key a pin cannot be written into is no key."""
    match value:
        case PurePath():
            return str(value)
        case _ if is_dataclass(value) and not isinstance(value, type):
            return {field.name: getattr(value, field.name) for field in fields(value)}
        case _:
            raise TypeError(f"a cache cannot be keyed on a {type(value).__name__}: {value!r}")


def keyed(name: str, directories: tuple[str, ...], *pins: object) -> Cache:
    """The cache `name` of `directories`, keyed on a digest of the pins of what it holds, each whole, every field of it: a
    pin that moves, or gains a field, is a new key, and the same pins are the same key in every process."""
    digest = hashlib.sha256(json.dumps(pins, default=encoded).encode()).hexdigest()[:16]
    return Cache(name, directories, f"{name}-{digest}")


def locked(package: str) -> str:
    """The version of `package` uv.lock locks."""
    packages = cast(list[dict[str, object]], tomllib.loads(LOCK.read_text())["package"])
    [version] = [str(each["version"]) for each in packages if each["name"] == package]
    return version


# The hub client every fetch of a model is made with: the tests' through hands' loads, and CI's fill of a model's cache.
HUB_CLIENT = f"huggingface-hub=={locked('huggingface-hub')}"


@dataclass(frozen=True)
class Model:
    """A speech model a test loads from the hub: the snapshots its load reads. A test says it loads one with
    `@pytest.mark.loads(<model>)`, and a run fetches, and CI keeps, only the models its tests say they load."""

    name: str
    snapshots: tuple[Snapshot, ...]

    def cache(self, hub: str) -> Cache:
        """The model's cache in the hub cache `hub`: its repositories' directories, keyed on their pins and the hub client
        that fetches them."""
        return keyed(self.name, tuple(f"{hub}/{each.folder}" for each in self.snapshots), self.snapshots, HUB_CLIENT)

    def downloads(self) -> list[str]:
        """The commands that fetch the model into the hub cache HF_HUB_CACHE names, as a load would fetch it."""
        return [
            shlex.join(
                [
                    "uvx",
                    "--from",
                    HUB_CLIENT,
                    "hf",
                    "download",
                    each.repo,
                    "--revision",
                    each.revision,
                    *(argument for pattern in each.patterns for argument in ("--include", pattern)),
                ]
            )
            for each in self.snapshots
        ]


# [LAW:one-source-of-truth] every speech model a test loads, each of the pins hands.voice.hubmodels holds.
PAIR = Model("streaming-pair", (hubmodels.RECOGNIZER, hubmodels.DIARIZER))
SMART_TURN = Model("smart-turn", (hubmodels.SMART_TURN,))
WHISPER = Model("whisper", (hubmodels.WHISPER,))
VOICEPRINTS = Model("voiceprints", (hubmodels.VOICEPRINTS,))
MODELS = (PAIR, SMART_TURN, WHISPER, VOICEPRINTS)


def described(model: Model, hub: str) -> dict[str, object]:
    """A model's cache as CI's jobs read it."""
    cache = model.cache(hub)
    return {"model": model.name, "key": cache.key, "path": "\n".join(cache.directories), "downloads": model.downloads()}


if __name__ == "__main__":
    print(json.dumps([described(model, os.environ["HF_HUB_CACHE"]) for model in MODELS]))
