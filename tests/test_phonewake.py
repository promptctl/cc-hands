"""What hands serves the phone's page to hear the wake word on the phone: the detector's scripts, the runtime it runs on, and
the Mac's own wake word models with the word's settings: each the one thing it is, as the page asks for it. The models
the real page runs are the Chrome test's (tests/test_pages.py). The downloads are the test's, and the release and the
runtime are ones whose pins their answers match: no socket opens."""

import base64
import hashlib
import os
import urllib.error
from collections.abc import AsyncGenerator, Callable
from dataclasses import dataclass, replace
from importlib import resources
from pathlib import Path

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from conftest import events
from fakefetch import OPENWAKEWORD, Downloads, answer, like

from hands.sessions.audit import Entry
from hands.sessions.wide import WideEvent
from hands.virtualclock import VirtualClock
from hands.voice import ortweb
from hands.voice.bearerroute import NO_TOKEN
from hands.voice.clips import PRE_ROLL_SECONDS
from hands.voice.ortweb import BUILD, Build, File
from hands.voice.phonewake import KEPT_A_YEAR, SCRIPTS, wake_routes
from hands.voice.pinnedfile import Contents, PinnedCache
from hands.voice.wakemodels import EMBEDDING, MELSPECTROGRAM, ROLES, WakeModels
from hands.voice.wakeword import HEY_HANDS, THRESHOLD, Word

pytestmark = pytest.mark.outside

TOKEN = "the-phones-token"
AUTHORISED = {"Authorization": f"Bearer {TOKEN}"}


def answered(file: File) -> File:
    return replace(file, pin=like(file.pin))


# The runtime as a test's download answers it, and what each of its files is: bytes that say which file it is.
ANSWERED = Build(answered(BUILD.script), answered(BUILD.wasm))
RUNTIME = {file.pin.name: answer(file.pin.name) for file in ANSWERED.files}
SCRIPT, WASM = (file.pin.name for file in ANSWERED.files)


def sent_as(data: bytes) -> str:
    """The Repr-Digest (RFC 9530) of a response whose body is `data`: its sha-256, base64 between colons."""
    return f"sha-256=:{base64.b64encode(hashlib.sha256(data).digest()).decode()}:"


@dataclass
class Served:
    client: TestClient[web.Request, web.Application]
    runtime: Downloads
    models: Downloads
    recorded: list[Entry]

    def events(self, name: str) -> list[WideEvent]:
        return events(self.recorded, name)


async def serving(tmp_path: Path, word: Word) -> AsyncGenerator[Served]:
    recorded: list[Entry] = []
    runtime, models = Downloads(), Downloads()
    app = web.Application()
    app.add_routes(
        wake_routes(
            VirtualClock(),
            word,
            WakeModels(tmp_path / "models", VirtualClock(), OPENWAKEWORD, models),
            PinnedCache(tmp_path / "runtime", VirtualClock(), runtime),
            TOKEN,
            recorded.append,
            ANSWERED,
        )
    )
    async with TestClient(TestServer(app)) as client:
        yield Served(client, runtime, models, recorded)


@pytest.fixture
async def served(tmp_path: Path) -> AsyncGenerator[Served]:
    async for each in serving(tmp_path, HEY_HANDS):
        yield each


async def test_the_detectors_scripts_are_served_to_anyone_and_kept_by_no_browser(served: Served) -> None:
    for name in SCRIPTS:
        response = await served.client.get(f"/{name}")
        assert (response.status, response.content_type, response.headers["Cache-Control"]) == (
            200,
            "text/javascript",
            "no-store",
        )
        assert await response.text() == resources.files("hands.voice").joinpath(name).read_text()


async def test_a_file_of_the_runtime_is_served_to_anyone_for_a_year_as_what_it_is(served: Served) -> None:
    script = await served.client.get(f"/ort/{ortweb.VERSION}/{SCRIPT}")
    wasm = await served.client.get(f"/ort/{ortweb.VERSION}/{WASM}")
    for response, name, content_type in ((script, SCRIPT, "text/javascript"), (wasm, WASM, "application/wasm")):
        assert (
            response.status,
            response.content_type,
            response.headers["Cache-Control"],
            response.headers["Repr-Digest"],
            await response.read(),
        ) == (200, content_type, KEPT_A_YEAR, sent_as(RUNTIME[name]), RUNTIME[name])
    # [LAW:nothing-unseen] each request says it made hands fetch the file, and what it sent.
    assert [
        (event.facts["file"], event.facts["source"], event.facts["bytes"], event.facts["sha256"])
        for event in served.events("phone.wake.runtime")
    ] == [(name, "fetched", len(RUNTIME[name]), hashlib.sha256(RUNTIME[name]).hexdigest()) for name in (SCRIPT, WASM)]
    # What a later request came by is its own: the file is there with its digest.
    await served.client.get(f"/ort/{ortweb.VERSION}/{SCRIPT}")
    assert [event.facts["source"] for event in served.events("phone.wake.runtime")] == ["fetched", "fetched", "kept"]


@pytest.mark.parametrize(
    "path",
    [
        f"/ort/1.0.0/{SCRIPT}",
        f"/ort/{ortweb.VERSION}/anything-else.js",
        f"/ort/{ortweb.VERSION}/..%2Fsecret",
        "/wake/models/passwd",
    ],
)
async def test_a_version_or_a_file_hands_does_not_serve_is_not_found_and_nothing_is_fetched_for_it(
    served: Served, path: str
) -> None:
    response = await served.client.get(path, headers=AUTHORISED)
    assert response.status == 404
    assert (served.runtime.asked, served.models.asked) == ([], [])


async def test_a_runtime_not_the_one_pinned_is_refused_in_hands_words_as_what_asking_again_would_not_change(
    served: Served,
) -> None:
    served.runtime.answers[SCRIPT] = b"not the runtime"
    response = await served.client.get(f"/ort/{ortweb.VERSION}/{SCRIPT}")
    said = f"is {Contents(b'not the runtime').digest}, not the {ANSWERED.script.pin.digest} pinned"
    assert (response.status, said in await response.text()) == (500, True)
    [event] = served.events("phone.wake.runtime")
    assert (event.outcome, said in (event.error or "")) == ("failed", True)


async def test_the_settings_and_the_models_are_the_phones_alone(served: Served) -> None:
    for path in ("/wake/settings", *(f"/wake/models/{role}" for role in ROLES)):
        response = await served.client.get(path)
        assert (response.status, await response.text()) == (401, NO_TOKEN)
    assert [event.outcome for event in served.events("phone.wake.settings")] == ["failed"]
    assert [event.outcome for event in served.events("phone.wake.model")] == ["failed"] * 3
    assert (served.runtime.asked, served.models.asked) == ([], [])


async def test_the_settings_are_the_macs_word_and_threshold_the_second_kept_and_where_the_files_are(
    served: Served,
) -> None:
    response = await served.client.get("/wake/settings", headers=AUTHORISED)
    assert (response.status, response.headers["Cache-Control"]) == (200, "no-store")
    assert await response.json() == {
        "phrase": "Hey Hands",
        "threshold": THRESHOLD,
        "pre_roll_seconds": PRE_ROLL_SECONDS,
        "runtime": f"/ort/{ortweb.VERSION}/{SCRIPT}",
        "wasm": f"/ort/{ortweb.VERSION}/{WASM}",
        "models": {
            "melspectrogram": "/wake/models/melspectrogram",
            "embedding": "/wake/models/embedding",
            "word": "/wake/models/word",
        },
    }
    # The feature models are held to their digests before the page is told where they are, and the unit says what it fetched
    # for it, the word's own being the package's; the runtime is fetched when the page asks for it, which is the one ask
    # that waits as long as the file takes.
    [event] = served.events("phone.wake.settings")
    assert (event.facts["phrase"], event.facts["fetched"]) == ("Hey Hands", f"{MELSPECTROGRAM.name}, {EMBEDDING.name}")
    assert (served.runtime.names, served.models.names) == ([], [MELSPECTROGRAM.name, EMBEDDING.name])


async def test_each_model_is_the_file_the_mac_runs_and_is_kept_by_no_browser(served: Served) -> None:
    files = {
        "melspectrogram": answer(MELSPECTROGRAM.name),
        "embedding": answer(EMBEDDING.name),
        "word": HEY_HANDS.model.read_bytes(),
    }
    for role in ROLES:
        response = await served.client.get(f"/wake/models/{role}", headers=AUTHORISED)
        contents = files[role]
        assert (
            response.status,
            response.headers["Cache-Control"],
            response.headers["Repr-Digest"],
            await response.read(),
        ) == (200, "no-store", sent_as(contents), contents)
    # Each ask fetched its own file and no other, the word's own being the package's, and says so.
    assert served.models.names == [MELSPECTROGRAM.name, EMBEDDING.name]
    assert [
        (event.facts["model"], event.facts["file"], event.facts["fetched"])
        for event in served.events("phone.wake.model")
    ] == [
        ("melspectrogram", MELSPECTROGRAM.name, MELSPECTROGRAM.name),
        ("embedding", EMBEDDING.name, EMBEDDING.name),
        ("word", HEY_HANDS.model.name, ""),
    ]


async def test_a_word_the_user_trained_is_served_from_where_they_keep_it_under_the_same_name(tmp_path: Path) -> None:
    mine = tmp_path / "mine" / "hey_computer.onnx"
    mine.parent.mkdir()
    mine.write_bytes(b"my model")
    async for each in serving(tmp_path, Word("Hey Computer", mine)):
        settings = await each.client.get("/wake/settings", headers=AUTHORISED)
        assert (await settings.json())["phrase"] == "Hey Computer"
        response = await each.client.get("/wake/models/word", headers=AUTHORISED)
        assert (response.status, await response.read()) == (200, b"my model")


def gone(_path: Path) -> None:
    pass


def a_pipe(path: Path) -> None:
    os.mkfifo(path)


# A path with no model there, and one with something there that is not a file, which a read would wait on forever.
@pytest.mark.parametrize("made", [gone, a_pipe])
async def test_a_model_that_is_not_there_is_refused_in_hands_words_naming_it_as_what_asking_again_would_not_change(
    tmp_path: Path, made: Callable[[Path], None]
) -> None:
    mine = tmp_path / "hey_hands.onnx"
    made(mine)
    async for each in serving(tmp_path, Word("Hey Hands", mine)):
        for path, unit in (("/wake/settings", "phone.wake.settings"), ("/wake/models/word", "phone.wake.model")):
            response = await each.client.get(path, headers=AUTHORISED)
            assert (response.status, await response.text()) == (500, f"no wake word model at {mine}")
            assert [(event.outcome, event.error) for event in each.events(unit)] == [
                ("failed", f"no wake word model at {mine}")
            ]


async def test_a_model_hands_may_not_read_is_refused_in_hands_words_naming_it_as_what_asking_again_would_not_change(
    tmp_path: Path,
) -> None:
    mine = tmp_path / "mine" / "hey_hands.onnx"
    mine.parent.mkdir()
    mine.touch(mode=0)
    said = f"hands cannot read hey_hands.onnx: [Errno 13] Permission denied: '{mine}'"
    async for each in serving(tmp_path, Word("Hey Hands", mine)):
        # The settings say where the model is, which it is; the model's own ask is the one that reads it.
        assert (await each.client.get("/wake/settings", headers=AUTHORISED)).status == 200
        response = await each.client.get("/wake/models/word", headers=AUTHORISED)
        assert (response.status, await response.text()) == (500, said)
        assert [(event.outcome, event.error) for event in each.events("phone.wake.model")] == [("failed", said)]


async def test_models_hands_cannot_fetch_are_refused_in_hands_words_naming_why_as_what_may_pass(served: Served) -> None:
    served.models.failure = urllib.error.URLError("the network is down")
    # openWakeWord's feature models are fetched; the word's own is its file.
    response = await served.client.get("/wake/models/melspectrogram", headers=AUTHORISED)
    said = await response.text()
    assert (response.status, "the network is down" in said, said.startswith("hands cannot get openWakeWord")) == (
        503,
        True,
        True,
    )
    [event] = served.events("phone.wake.model")
    assert (event.outcome, event.error) == ("failed", said)
