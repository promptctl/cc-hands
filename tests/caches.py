"""Every cache CI keeps of what a run fetches: its name, where it is and the key it is kept under, keyed on the pins of what
it holds. The speech models a test loads are kept one cache to a model, so a job restores only the models its tests load.

    HF_HUB_CACHE=<dir> python tests/caches.py <model>

fetches the model named into the hub cache HF_HUB_CACHE names, as its load fetches it: how CI fills a model's cache.

    python tests/caches.py linux-hub

writes to GITHUB_OUTPUT the key and the path of the installed Linux hub's cache (`linux_hub`), which outside.yml keeps and
restores it by."""

import hashlib
import json
import os
import platform
import sys
import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from huggingface_hub.file_download import repo_folder_name

from hands.sessions.audit import jsonable
from hands.voice import speechfiles, voiceprints

ROOT = Path(__file__).resolve().parent.parent
LOCK = ROOT / "uv.lock"
# What fills the installed Linux hub's cache.
LINUX_HUB_FILL = ROOT / "scripts/fill-linux-hub-cache.sh"


@dataclass(frozen=True)
class Cache:
    """A cache CI keeps across runs: its name, the directories it keeps, and the key CI keeps it under."""

    name: str
    directories: tuple[str, ...]
    key: str

    @property
    def path(self) -> str:
        """[LAW:one-source-of-truth] its directories as actions/cache takes a path: one a line."""
        return "\n".join(self.directories)


def keyed(name: str, directories: tuple[str, ...], *pins: object) -> Cache:
    """The cache `name` of `directories`, keyed on a digest of the pins of what it holds, each whole, every field of it, as
    the audit log encodes a value (jsonable): a pin that moves, or gains a field, is a new key, and the same pins are the
    same key in every process. One that is not a value, a function among them, raises here, as the module is imported."""
    digest = hashlib.sha256(json.dumps(jsonable(pins)).encode()).hexdigest()[:16]
    return Cache(name, directories, f"{name}-{digest}")


def locked(package: str) -> str:
    """`package` at the version uv.lock locks. [LAW:no-silent-failure] a lock that holds it other than once, as one that
    locks a version per platform does, is refused naming it: which version a key is of would be a guess."""
    packages = cast(list[dict[str, object]], tomllib.loads(LOCK.read_text())["package"])
    match [str(each["version"]) for each in packages if each["name"] == package]:
        case [version]:
            return f"{package}=={version}"
        case versions:
            raise ValueError(f"uv.lock locks {package} at {versions}, not at one version a cache can be keyed on")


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


def linux_hub() -> Cache:
    """[LAW:one-source-of-truth] the installed Linux hub's cache, in this home, which scripts/fill-linux-hub-cache.sh fills
    and scripts/verify-linux-hub.sh starts the hub on: keyed, as the speech models are, on the pins of what the fill
    fetches, the fill itself among them. A pin that moves, or a fill that fetches otherwise, is a new key; a change to the
    hub's code that moves neither keeps the cache. The pins: Claude Code's build for this machine; CPU Whisper's weights;
    the voice the fill speaks in, which pocket-tts fetches as its version and pipecat's service of it ask; the sentence
    tokenizer's data; and the hub client. Built when asked, so a run of the suite never imports the Linux hub's fetches."""
    from sentences import PUNKT_TAB

    from hands.brain import pinned
    from hands.voice import cpuwhisper, voicechoice

    return keyed(
        "linux-hub",
        (str(Path.home() / ".cache/hands-linux-test"),),
        LINUX_HUB_FILL.read_text(),
        pinned.PIN.version,
        pinned.PIN.build(platform.machine()),
        cpuwhisper.WEIGHTS,
        voicechoice.DEFAULT,
        locked("pocket-tts"),
        locked("pipecat-ai"),
        PUNKT_TAB,
        HUB_CLIENT,
    )


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["linux-hub"]:
            cache = linux_hub()
            # Written by Python itself, so whatever an import prints on stdout cannot become part of the key.
            with open(os.environ["GITHUB_OUTPUT"], "a") as output:
                _ = output.write(f"key={cache.key}\npath={cache.path}\n")
        case [name]:
            [model] = [each for each in MODELS if each.name == name]
            print(model.fetch())
        case other:
            sys.exit(f"usage: caches.py MODEL | caches.py linux-hub, not {other!r}")
