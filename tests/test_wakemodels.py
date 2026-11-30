"""The files the wake word is heard with: the three a word needs, each fetched from openWakeWord's release as the digest
pinned for it says, once however many ask. The fetch is the test's (`hands.voice.pinnedfile` holds a file to its digest,
tested there): no socket opens and no model loads."""

import asyncio
import os
import urllib.error
from collections.abc import Callable
from pathlib import Path
from typing import get_args

import pytest
from fakefetch import Fetching

from hands.virtualclock import VirtualClock
from hands.voice.pinnedfile import Contents, Mismatch, Pin, Unserved
from hands.voice.wakemodels import (
    EMBEDDING,
    MELSPECTROGRAM,
    PRETRAINED,
    RELEASE,
    ROLES,
    VERSION,
    Files,
    Model,
    Role,
    WakeModels,
)
from hands.voice.wakeword import Phrase, Pretrained, Trained

JARVIS = PRETRAINED["Hey Jarvis"]


def test_every_wake_word_of_openwakeword_hands_offers_has_its_model_pinned() -> None:
    assert set(PRETRAINED) == set(get_args(Phrase.__value__))


def test_each_file_is_pinned_to_the_release_at_its_version_and_a_digest_of_a_file() -> None:
    pins = [MELSPECTROGRAM, EMBEDDING, *PRETRAINED.values()]
    assert [(pin.url, pin.at, len(pin.digest)) for pin in pins] == [
        (f"{RELEASE}/{pin.name}", f"openWakeWord {VERSION}", 64) for pin in pins
    ]
    assert len({pin.name for pin in pins}) == len(pins)


def test_a_files_fields_are_the_roles_the_page_asks_the_models_by() -> None:
    files = Files(Path("a"), Path("b"), Path("c"))
    assert (ROLES, files.by_role()) == (
        ("melspectrogram", "embedding", "word"),
        {"melspectrogram": Path("a"), "embedding": Path("b"), "word": Path("c")},
    )


async def test_a_pretrained_words_three_models_are_fetched_as_their_pins_say(tmp_path: Path) -> None:
    fetching = Fetching()
    models = WakeModels(tmp_path, VirtualClock(), fetching)
    ensured = await models.ensured(Pretrained())
    assert ensured.files == Files(tmp_path / MELSPECTROGRAM.name, tmp_path / EMBEDDING.name, tmp_path / JARVIS.name)
    assert [pin for _, pin in fetching.calls] == [MELSPECTROGRAM, EMBEDDING, JARVIS]
    assert ensured.facts() == {
        "files": "melspectrogram.onnx, embedding_model.onnx, hey_jarvis_v0.1.onnx",
        "fetched": "melspectrogram.onnx, embedding_model.onnx, hey_jarvis_v0.1.onnx",
        "replaced": "",
    }
    # The next ask is its own: it found the files there with their digests, fetched nothing, and its facts say so.
    assert (await models.ensured(Pretrained())).how == dict.fromkeys(
        (MELSPECTROGRAM.name, EMBEDDING.name, JARVIS.name), "kept"
    )


async def test_another_pretrained_word_is_its_own_file_and_no_other_words_model_is_fetched(tmp_path: Path) -> None:
    fetching = Fetching()
    ensured = await WakeModels(tmp_path, VirtualClock(), fetching).ensured(Pretrained("Hey Mycroft"))
    assert (ensured.files.word, [pin for _, pin in fetching.calls]) == (
        tmp_path / PRETRAINED["Hey Mycroft"].name,
        [MELSPECTROGRAM, EMBEDDING, PRETRAINED["Hey Mycroft"]],
    )


async def test_a_word_the_user_trained_is_heard_with_their_file_where_they_keep_it_and_only_the_two_feature_models_are_fetched(
    tmp_path: Path,
) -> None:
    mine = tmp_path / "mine" / "hey_hands.onnx"
    mine.parent.mkdir()
    mine.write_bytes(b"my model")
    fetching = Fetching()
    ensured = await WakeModels(tmp_path / "models", VirtualClock(), fetching).ensured(Trained("Hey Hands", mine))
    assert (ensured.files.word, [pin for _, pin in fetching.calls]) == (mine, [MELSPECTROGRAM, EMBEDDING])


@pytest.mark.parametrize(
    "failure",
    [
        urllib.error.URLError("the network is down"),
        Mismatch("embedding_model.onnx at openWakeWord v0.5.1 is aaa, not the bbb pinned"),
    ],
)
async def test_a_model_that_cannot_be_had_is_unserved_with_the_reason_a_fetch_gave(
    tmp_path: Path, failure: Exception
) -> None:
    fetching = Fetching()
    fetching.failure = failure
    with pytest.raises(Unserved) as unserved:
        await WakeModels(tmp_path, VirtualClock(), fetching).ensured(Pretrained())
    assert (
        f"openWakeWord {VERSION}'s {MELSPECTROGRAM.name}" in str(unserved.value),
        str(failure) in str(unserved.value),
    ) == (True, True)


async def test_asks_that_arrive_while_the_models_are_being_fetched_wait_for_that_fetch_and_each_file_is_fetched_once(
    tmp_path: Path,
) -> None:
    fetching = Fetching()
    fetching.release.clear()
    models = WakeModels(tmp_path, VirtualClock(), fetching)
    first = asyncio.create_task(models.ensured(Pretrained()))
    await fetching.begun.wait()
    second = asyncio.create_task(models.ensured(Pretrained()))
    await asyncio.sleep(0)
    assert not second.done()
    fetching.release.set()
    names = (MELSPECTROGRAM.name, EMBEDDING.name, JARVIS.name)
    assert ((await first).how, (await second).how) == (dict.fromkeys(names, "fetched"), dict.fromkeys(names, "kept"))
    assert (await first).files == (await second).files


@pytest.mark.parametrize(
    ("role", "pin"), [("melspectrogram", MELSPECTROGRAM), ("embedding", EMBEDDING), ("word", JARVIS)]
)
async def test_each_role_of_a_pretrained_word_is_served_as_its_own_pins_file_and_no_other_is_fetched(
    tmp_path: Path, role: Role, pin: Pin
) -> None:
    fetching = Fetching()
    served = await WakeModels(tmp_path, VirtualClock(), fetching).model(Pretrained(), role)
    contents = Contents(f"the contents of {pin.name}".encode())
    assert (served, fetching.names) == (Model(tmp_path / pin.name, contents, {pin.name: "fetched"}), [pin.name])
    assert served.facts() == {"file": pin.name, "fetched": pin.name, "replaced": ""}


async def test_the_word_of_one_the_user_trained_is_served_as_their_file_reads_and_nothing_is_fetched(
    tmp_path: Path,
) -> None:
    mine = tmp_path / "hey_hands.onnx"
    mine.write_bytes(b"my model")
    fetching = Fetching()
    served = await WakeModels(tmp_path / "models", VirtualClock(), fetching).model(Trained("Hey Hands", mine), "word")
    assert (served, fetching.calls) == (Model(mine, Contents(b"my model"), {}), [])
    assert served.facts() == {"file": "hey_hands.onnx", "fetched": "", "replaced": ""}


def gone(_path: Path) -> None:
    pass


def a_pipe(path: Path) -> None:
    os.mkfifo(path)


# A path with no model there, and one with something there that is not a file, which a read would wait on forever.
@pytest.mark.parametrize("made", [gone, a_pipe])
async def test_a_trained_word_with_no_model_file_there_is_unserved_naming_it_for_its_files_and_its_model(
    tmp_path: Path, made: Callable[[Path], None]
) -> None:
    mine = tmp_path / "hey_hands.onnx"
    made(mine)
    models, word = WakeModels(tmp_path / "models", VirtualClock(), Fetching()), Trained("Hey Hands", mine)
    with pytest.raises(Unserved) as for_its_files:
        await models.ensured(word)
    with pytest.raises(Unserved) as for_its_model:
        await models.model(word, "word")
    assert [(str(each.value), each.value.transient) for each in (for_its_files, for_its_model)] == [
        (f"no wake word model at {mine}", False)
    ] * 2


async def test_a_trained_words_model_hands_may_not_read_is_unserved_naming_why_and_its_files_are_still_found(
    tmp_path: Path,
) -> None:
    mine = tmp_path / "hey_hands.onnx"
    mine.touch(mode=0)
    models = WakeModels(tmp_path / "models", VirtualClock(), Fetching())
    # The settings tell the page where the file is, which it is; the read is the model's ask's, which says why it fails.
    assert (await models.ensured(Trained("Hey Hands", mine))).files.word == mine
    with pytest.raises(Unserved) as unserved:
        await models.model(Trained("Hey Hands", mine), "word")
    assert (str(unserved.value), unserved.value.transient) == (
        f"hands cannot read hey_hands.onnx: [Errno 13] Permission denied: '{mine}'",
        False,
    )
