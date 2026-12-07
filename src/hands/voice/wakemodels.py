"""The files the wake word is heard with, and the one owner of fetching them: the desk (`hands.voice.wake`) hears with them
and the phone's page (`hands.voice.phonewake`) runs them in a browser, so what the two ask for together is fetched once.
This module loads none of them.

openWakeWord's two feature models are fetched the way every file hands runs a model from is (`hands.voice.pinnedfile`):
each held to the digest pinned here. The word's own model is never fetched: it is the word's file, shipped in the package
or kept by the user who trained it (`hands.voice.wakeword`).
"""

from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Literal, get_args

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
from hands.voice.wakeword import Word

VERSION = "v0.5.1"
RELEASE = f"https://github.com/dscripka/openWakeWord/releases/download/{VERSION}"


def _pin(name: str, digest: str) -> Pin:
    return Pin(name, f"{RELEASE}/{name}", digest, f"openWakeWord {VERSION}")


# [LAW:one-source-of-truth] every file of the release hands runs, each as the pin that holds it to its digest: the two
# models that turn audio into the features every wake word model hears.
MELSPECTROGRAM = _pin("melspectrogram.onnx", "ba2b0e0f8b7b875369a2c89cb13360ff53bac436f2895cced9f479fa65eb176f")
EMBEDDING = _pin("embedding_model.onnx", "70d164290c1d095d1d4ee149bc5e00543250a7316b59f31d056cff7bd3075c1f")


@dataclass(frozen=True)
class Release:
    """openWakeWord's files every word is heard with, each as the pin that holds it to its digest: the two that turn audio
    into features."""

    melspectrogram: Pin
    embedding: Pin


OPENWAKEWORD = Release(MELSPECTROGRAM, EMBEDDING)


# The role each model plays in the stream of openWakeWord's steps, which is also the name the phone's page asks it by.
Role = Literal["melspectrogram", "embedding", "word"]
ROLES: tuple[Role, ...] = get_args(Role)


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
    """What an ask for a word's models got: the files, and how this ask came by each of openWakeWord's among them (the
    word's own is its file, so not one of those)."""

    files: Files
    how: Mapping[str, How]

    def facts(self) -> dict[str, str]:
        """What the unit of work that asked says of it: the files heard with, those it fetched, and those it wrote over."""
        return {"files": ", ".join(path.name for path in self.files.by_role().values()), **pinnedfile.facts(self.how)}


@dataclass(frozen=True)
class Model:
    """One of a word's models as the phone's page is served it: its file, its contents as this ask read them, and how this
    ask came by it if it is one of openWakeWord's feature models."""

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
        """`word`'s three models, openWakeWord's fetched if they are not there; raises Unserved naming why one cannot be
        had."""
        # The word's own file first: a word that is not there is said as itself, never as a fetch that failed before it.
        own = await off_loop(partial(_there, word.model), f"finding {word.model.name}")
        melspectrogram = await self._cache.path(self._release.melspectrogram)
        embedding = await self._cache.path(self._release.embedding)
        return Ensured(
            Files(melspectrogram.path, embedding.path, own),
            {each.path.name: each.how for each in (melspectrogram, embedding)},
        )

    async def model(self, word: Word, role: Role) -> Model:
        """The model that plays `role` in hearing `word`, as this ask read it; raises Unserved naming why it cannot be had."""
        match role:
            case "melspectrogram":
                return _served(await self._cache.path(self._release.melspectrogram))
            case "embedding":
                return _served(await self._cache.path(self._release.embedding))
            case "word":
                return Model(word.model, await off_loop(partial(_read, word.model), f"reading {word.model.name}"), {})


def _there(model: Path) -> Path:
    """`model`, a word's own file, once it is there to be heard with; raises Unserved naming why it is not, which asking
    again would not change. It blocks, so it is run off the loop.

    [LAW:single-enforcer] the one judge of whether a word's model is there to be heard with: openWakeWord's feature models
    are held to their pins by the cache, which fetches one that is not there."""
    try:
        if model.is_file():
            return model
    except OSError as error:
        raise Unserved(f"hands cannot read {model.name}: {error}", transient=False) from error
    raise Unserved(f"no wake word model at {model}", transient=False)


def _read(model: Path) -> Contents:
    """The contents of a word's own model, as `_there` judges it; raises Unserved naming why they cannot
    be had, which asking again would not change. It blocks, so it is run off the loop."""
    try:
        return contents_of(_there(model))
    except OSError as error:
        raise Unserved(f"hands cannot read {model.name}: {error}", transient=False) from error
