"""The files the wake word is heard with, and the one owner of fetching them: the desk (`hands.voice.wake`) hears with them
and the phone's page (`hands.voice.phonewake`) runs them in a browser, so what the two ask for together is fetched once.
This module loads none of them.

openWakeWord's release is fetched the way every file hands runs a model from is (`hands.voice.pinnedfile`): each file
held to the digest pinned here.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Literal

from hands.clock import Clock
from hands.threads import off_loop
from hands.voice import pinnedfile
from hands.voice.pinnedfile import (
    Contents,
    Download,
    How,
    Kept,
    Pin,
    PinnedCache,
    Unserved,
    contents_of,
    downloaded,
)
from hands.voice.wakeword import Phrase, Pretrained, Trained, Word

VERSION = "v0.5.1"
RELEASE = f"https://github.com/dscripka/openWakeWord/releases/download/{VERSION}"


def _pin(name: str, digest: str) -> Pin:
    return Pin(name, f"{RELEASE}/{name}", digest, f"openWakeWord {VERSION}")


# [LAW:one-source-of-truth] every file of the release hands runs, each as the pin that holds it to its digest. The two
# models that turn audio into the features every wake word model hears:
MELSPECTROGRAM = _pin("melspectrogram.onnx", "ba2b0e0f8b7b875369a2c89cb13360ff53bac436f2895cced9f479fa65eb176f")
EMBEDDING = _pin("embedding_model.onnx", "70d164290c1d095d1d4ee149bc5e00543250a7316b59f31d056cff7bd3075c1f")
# and a model of each of openWakeWord's own wake words, by how each is said.
PRETRAINED: Mapping[Phrase, Pin] = {
    "Hey Jarvis": _pin("hey_jarvis_v0.1.onnx", "94a13cfe60075b132f6a472e7e462e8123ee70861bc3fb58434a73712ee0d2cb"),
    "Hey Mycroft": _pin("hey_mycroft_v0.1.onnx", "c2a311e8fa1338de89c31b3b46dc4dffd4af2f9a8d6ddead48893c2d301b1f18"),
    "Hey Rhasspy": _pin("hey_rhasspy_v0.1.onnx", "5a9b3ed3be2910e35780e097905aa9f35a9c10038df47914cf2b3ec4d670f6ea"),
    "Alexa": _pin("alexa_v0.1.onnx", "6ff566a01d12670e8d9e3c59da32651db1575d17272a601b7f8a39283dfbae3e"),
}


@dataclass(frozen=True)
class Release:
    """openWakeWord's files a word is heard with, each as the pin that holds it to its digest: the two that turn audio into
    features, and a model of each of its own wake words, by how each is said."""

    melspectrogram: Pin
    embedding: Pin
    pretrained: Mapping[Phrase, Pin]


OPENWAKEWORD = Release(MELSPECTROGRAM, EMBEDDING, PRETRAINED)


# The role each model plays in the stream of openWakeWord's steps, which is also the name the phone's page asks it by.
type Role = Literal["melspectrogram", "embedding", "word"]
ROLES: tuple[Role, ...] = ("melspectrogram", "embedding", "word")


@dataclass(frozen=True)
class Files:
    """The three models the wake word is heard with, each in its place, each the file it should be, by the role it plays."""

    melspectrogram: Path
    embedding: Path
    word: Path

    def by_role(self) -> dict[Role, Path]:
        return {"melspectrogram": self.melspectrogram, "embedding": self.embedding, "word": self.word}


@dataclass(frozen=True)
class Ensured:
    """What an ask for a word's models got: the files, and how this ask came by each of openWakeWord's among them (a
    trained word's is the user's own, so not one of those)."""

    files: Files
    how: Mapping[str, How]

    def facts(self) -> dict[str, str]:
        """What the unit of work that asked says of it: the files heard with, those it fetched, and those it wrote over."""
        return {"files": ", ".join(path.name for path in self.files.by_role().values()), **pinnedfile.facts(self.how)}


@dataclass(frozen=True)
class Model:
    """One of a word's models as the phone's page is served it: its file, its contents as this ask read them, and how this
    ask came by it if it is one of openWakeWord's."""

    path: Path
    contents: Contents
    how: Mapping[str, How]

    def facts(self) -> dict[str, str]:
        """What the unit of work that served it says of it: the file, and whether this ask fetched it or wrote it over."""
        return {"file": self.path.name, **pinnedfile.facts(self.how)}


def _served(kept: Kept) -> Model:
    return Model(kept.path, kept.contents, {kept.path.name: kept.how})


class WakeModels:
    """The wake word's models in `directory`, `release`'s fetched when they are first asked for."""

    def __init__(
        self, directory: Path, clock: Clock, release: Release = OPENWAKEWORD, download: Download = downloaded
    ) -> None:
        self._cache = PinnedCache(directory, clock, download)
        self._release = release

    async def ensured(self, word: Word) -> Ensured:
        """`word`'s three models, fetched if they are not there; raises Unserved naming why one cannot be had.

        A word the user trained is never fetched: its model is theirs, where they keep it.
        """
        melspectrogram = await self._cache.path(self._release.melspectrogram)
        embedding = await self._cache.path(self._release.embedding)
        kept = [melspectrogram, embedding]
        match word:
            case Pretrained(phrase=phrase):
                own = await self._cache.path(self._release.pretrained[phrase])
                kept.append(own)
                own_path = own.path
            case Trained(model=model):
                own_path = await off_loop(partial(_there, model), f"finding {model.name}")
        return Ensured(
            Files(melspectrogram.path, embedding.path, own_path), {each.path.name: each.how for each in kept}
        )

    async def model(self, word: Word, role: Role) -> Model:
        """The model that plays `role` in hearing `word`, as this ask read it; raises Unserved naming why it cannot be had."""
        match role, word:
            case "melspectrogram", _:
                return _served(await self._cache.path(self._release.melspectrogram))
            case "embedding", _:
                return _served(await self._cache.path(self._release.embedding))
            case "word", Pretrained(phrase=phrase):
                return _served(await self._cache.path(self._release.pretrained[phrase]))
            case "word", Trained(model=model):
                return Model(model, await off_loop(partial(_read, model), f"reading {model.name}"), {})


def _there(model: Path) -> Path:
    """`model`, the file of a word the user trained, once it is there to be heard with; raises Unserved naming why it is
    not, which asking again would not change. It blocks, so it is run off the loop.

    [LAW:single-enforcer] the one judge of whether a model the user trained is there to be heard with: openWakeWord's are
    held to their pins by the cache, which fetches one that is not there."""
    try:
        if model.is_file():
            return model
    except OSError as error:
        raise Unserved(f"hands cannot read {model.name}: {error}", transient=False) from error
    raise Unserved(f"no wake word model at {model}", transient=False)


def _read(model: Path) -> Contents:
    """The contents of the model of a word the user trained, as `_there` judges it; raises Unserved naming why they cannot
    be had, which asking again would not change. It blocks, so it is run off the loop."""
    try:
        return contents_of(_there(model))
    except OSError as error:
        raise Unserved(f"hands cannot read {model.name}: {error}", transient=False) from error
