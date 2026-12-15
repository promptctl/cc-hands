"""Every cache CI keeps of what a run fetches: its name, where it is and the key it is kept under, keyed on the pins of what
it holds. The speech models a test loads are kept one cache to a model, so a job restores only the models its tests load.

    HF_HUB_CACHE=<dir> python tests/caches.py <model>

fetches the model named into the hub cache HF_HUB_CACHE names, as its load fetches it: how CI fills a model's cache."""

import hashlib
import json
import sys
import tomllib
from collections.abc import Callable
from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path, PurePath
from typing import cast

from huggingface_hub.file_download import repo_folder_name

from hands.voice import speechfiles, voiceprints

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
    """`package` at the version uv.lock locks."""
    packages = cast(list[dict[str, object]], tomllib.loads(LOCK.read_text())["package"])
    [version] = [str(each["version"]) for each in packages if each["name"] == package]
    return f"{package}=={version}"


# The hub client every model is fetched with, and mlx-audio, whose allow patterns name what an MLX port's fetch takes
# (`Snapshot.mlx_path`).
HUB_CLIENT = locked("huggingface-hub")
MLX_AUDIO = locked("mlx-audio")


@dataclass(frozen=True)
class Model:
    """A speech model a test loads from the hub: the repositories its load reads, the pins that move what it fetches of
    them, and the fetch its load makes. A test says it loads one with `@pytest.mark.loads(<model>)`, and a run fetches,
    and CI keeps, only the models its tests say they load."""

    name: str
    repositories: tuple[str, ...]
    pins: tuple[object, ...]
    fetch: Callable[[], object]

    def cache(self, hub: str) -> Cache:
        """The model's cache in the hub cache `hub`: its repositories' directories, keyed on its pins and the hub client
        that fetches them."""
        folders = tuple(f"{hub}/{repo_folder_name(repo_id=each, repo_type='model')}" for each in self.repositories)
        return keyed(self.name, folders, *self.pins, HUB_CLIENT)


def whisper() -> object:
    # Imported here, so a run that loads no Whisper never imports MLX to key or fetch another model.
    from hands.voice import transcription

    return transcription.weights()


# [LAW:one-source-of-truth] every speech model a test loads, each fetched by the fetch its load makes, of the pins
# hands.voice.speechfiles holds, or the voiceprint model's own.
PAIR = Model(
    "streaming-pair",
    (speechfiles.STREAMING.repo, speechfiles.DIARIZER.repo),
    (speechfiles.STREAMING, speechfiles.DIARIZER, MLX_AUDIO),
    lambda: (speechfiles.STREAMING.mlx_path(), speechfiles.DIARIZER.mlx_path()),
)
SMART_TURN = Model("smart-turn", (speechfiles.TURN.repo,), (speechfiles.TURN, MLX_AUDIO), speechfiles.TURN.mlx_path)
WHISPER = Model("whisper", (speechfiles.WHISPER.repo,), (speechfiles.WHISPER,), whisper)
VOICEPRINTS = Model(
    "voiceprints",
    (voiceprints.MODEL,),
    (voiceprints.MODEL, voiceprints.REVISION, voiceprints.FILE),
    voiceprints.weights,
)
MODELS = (PAIR, SMART_TURN, WHISPER, VOICEPRINTS)


if __name__ == "__main__":
    [name] = sys.argv[1:]
    [model] = [each for each in MODELS if each.name == name]
    print(model.fetch())
