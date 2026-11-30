"""The files the wake word is heard with: the three a word needs, each fetched from openWakeWord's release as the digest
pinned for it says, once however many ask. The download is the test's, and the release is one whose pins its answers
match (`fakefetch.OPENWAKEWORD`): no socket opens and no model loads."""

import asyncio
import os
import urllib.error
from collections.abc import Callable
from pathlib import Path
from typing import get_args

import pytest
from fakefetch import OPENWAKEWORD, Downloads, answer

from hands.virtualclock import VirtualClock
from hands.voice.pinnedfile import Contents, Pin, Unserved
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


def models(directory: Path, downloads: Downloads) -> WakeModels:
    return WakeModels(directory, VirtualClock(), OPENWAKEWORD, downloads)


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
    downloads = Downloads()
    asked = models(tmp_path, downloads)
    ensured = await asked.ensured(Pretrained())
    assert ensured.files == Files(tmp_path / MELSPECTROGRAM.name, tmp_path / EMBEDDING.name, tmp_path / JARVIS.name)
    assert downloads.asked == [
        OPENWAKEWORD.melspectrogram,
        OPENWAKEWORD.embedding,
        OPENWAKEWORD.pretrained["Hey Jarvis"],
    ]
    assert ensured.facts() == {
        "files": "melspectrogram.onnx, embedding_model.onnx, hey_jarvis_v0.1.onnx",
        "fetched": "melspectrogram.onnx, embedding_model.onnx, hey_jarvis_v0.1.onnx",
        "replaced": "",
    }
    # The next ask is its own: it found the files there with their digests, fetched nothing, and its facts say so.
    assert (await asked.ensured(Pretrained())).how == dict.fromkeys(
        (MELSPECTROGRAM.name, EMBEDDING.name, JARVIS.name), "kept"
    )


async def test_another_pretrained_word_is_its_own_file_and_no_other_words_model_is_fetched(tmp_path: Path) -> None:
    downloads = Downloads()
    ensured = await models(tmp_path, downloads).ensured(Pretrained("Hey Mycroft"))
    assert (ensured.files.word, downloads.names) == (
        tmp_path / PRETRAINED["Hey Mycroft"].name,
        [MELSPECTROGRAM.name, EMBEDDING.name, PRETRAINED["Hey Mycroft"].name],
    )


async def test_a_word_the_user_trained_is_heard_with_their_file_where_they_keep_it_and_only_the_two_feature_models_are_fetched(
    tmp_path: Path,
) -> None:
    mine = tmp_path / "mine" / "hey_hands.onnx"
    mine.parent.mkdir()
    mine.write_bytes(b"my model")
    downloads = Downloads()
    ensured = await models(tmp_path / "models", downloads).ensured(Trained("Hey Hands", mine))
    assert (ensured.files.word, downloads.names) == (mine, [MELSPECTROGRAM.name, EMBEDDING.name])


def unreachable() -> Downloads:
    downloads = Downloads()
    downloads.failure = urllib.error.URLError("the network is down")
    return downloads


def other_bytes() -> Downloads:
    return Downloads({MELSPECTROGRAM.name: b"other bytes"})


@pytest.mark.parametrize(
    ("downloads", "reason", "transient"),
    [
        (unreachable, "<urlopen error the network is down>", True),
        (
            other_bytes,
            f"is {Contents(b'other bytes').digest}, not the {OPENWAKEWORD.melspectrogram.digest} pinned",
            False,
        ),
    ],
)
async def test_a_model_that_cannot_be_had_is_unserved_with_the_reason_and_whether_it_may_pass(
    tmp_path: Path, downloads: Callable[[], Downloads], reason: str, transient: bool
) -> None:
    with pytest.raises(Unserved) as unserved:
        await models(tmp_path, downloads()).ensured(Pretrained())
    assert (
        str(unserved.value).startswith(f"hands cannot get openWakeWord {VERSION}'s {MELSPECTROGRAM.name}: "),
        str(unserved.value).endswith(reason),
        unserved.value.transient,
    ) == (True, True, transient)


async def test_asks_that_arrive_while_the_models_are_being_fetched_wait_for_that_fetch_and_each_file_is_fetched_once(
    tmp_path: Path,
) -> None:
    downloads = Downloads()
    downloads.release.clear()
    asked = models(tmp_path, downloads)
    first = asyncio.create_task(asked.ensured(Pretrained()))
    await asyncio.to_thread(downloads.begun.wait)
    second = asyncio.create_task(asked.ensured(Pretrained()))
    await asyncio.sleep(0)
    assert not second.done()
    downloads.release.set()
    names = (MELSPECTROGRAM.name, EMBEDDING.name, JARVIS.name)
    assert ((await first).how, (await second).how) == (dict.fromkeys(names, "fetched"), dict.fromkeys(names, "kept"))
    assert (await first).files == (await second).files


@pytest.mark.parametrize(
    ("role", "pin"), [("melspectrogram", MELSPECTROGRAM), ("embedding", EMBEDDING), ("word", JARVIS)]
)
async def test_each_role_of_a_pretrained_word_is_served_as_its_own_pins_file_and_no_other_is_fetched(
    tmp_path: Path, role: Role, pin: Pin
) -> None:
    downloads = Downloads()
    served = await models(tmp_path, downloads).model(Pretrained(), role)
    contents = Contents(answer(pin.name))
    assert (served, downloads.names) == (Model(tmp_path / pin.name, contents, {pin.name: "fetched"}), [pin.name])
    assert served.facts() == {"file": pin.name, "fetched": pin.name, "replaced": ""}


async def test_the_word_of_one_the_user_trained_is_served_as_their_file_reads_and_nothing_is_fetched(
    tmp_path: Path,
) -> None:
    mine = tmp_path / "hey_hands.onnx"
    mine.write_bytes(b"my model")
    downloads = Downloads()
    served = await models(tmp_path / "models", downloads).model(Trained("Hey Hands", mine), "word")
    assert (served, downloads.asked) == (Model(mine, Contents(b"my model"), {}), [])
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
    asked, word = models(tmp_path / "models", Downloads()), Trained("Hey Hands", mine)
    with pytest.raises(Unserved) as for_its_files:
        await asked.ensured(word)
    with pytest.raises(Unserved) as for_its_model:
        await asked.model(word, "word")
    assert [(str(each.value), each.value.transient) for each in (for_its_files, for_its_model)] == [
        (f"no wake word model at {mine}", False)
    ] * 2


async def test_a_trained_words_model_hands_may_not_read_is_unserved_naming_why_and_its_files_are_still_found(
    tmp_path: Path,
) -> None:
    mine = tmp_path / "hey_hands.onnx"
    mine.touch(mode=0)
    asked = models(tmp_path / "models", Downloads())
    # The settings tell the page where the file is, which it is; the read is the model's ask's, which says why it fails.
    assert (await asked.ensured(Trained("Hey Hands", mine))).files.word == mine
    with pytest.raises(Unserved) as unserved:
        await asked.model(Trained("Hey Hands", mine), "word")
    assert (str(unserved.value), unserved.value.transient) == (
        f"hands cannot read hey_hands.onnx: [Errno 13] Permission denied: '{mine}'",
        False,
    )
