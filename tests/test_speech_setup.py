"""Recover the installed guide's local speech step in disposable application homes."""

import errno
import hashlib
from collections.abc import Awaitable
from dataclasses import replace
from pathlib import Path

import nltk
import pytest
from fakechildren import FakeChildren, Programs, exited
from fakeparties import main_on_fakes
from nltk.tokenize.punkt import PunktTokenizer

from hands.brain.pinned import Write
from hands.daemon import cli, speech
from hands.daemon.desktop import Page, application_home, environment
from hands.daemon.starting import CannotStart
from hands.sessions.home import Home
from hands.sessions.wide import WideEvent
from hands.virtualclock import VirtualClock
from hands.voice.pinnedfile import Pin
from hands.voice.speechfiles import Asset, local_sentences


def click(page: Page, label: str) -> Page:
    assert page.action == label, page.title
    assert page.advance
    return page.advance()


class Mac:
    def __init__(self, root: Path) -> None:
        self.home = application_home(root)
        self.clock = VirtualClock()
        self.events: list[WideEvent] = []
        self.data = {"English": b"alphabet", "Speaker": b"sentence"}
        self.downloads: list[str] = []
        self.progress: list[tuple[str, str]] = []
        self.assets = tuple(
            Asset(
                name,
                self.home.root / "cache" / name,
                Pin(name, name, hashlib.sha256(content).hexdigest(), "version"),
                len(content),
            )
            for name, content in self.data.items()
        )
        self.free = 100_000_000
        self.failure: str | None = None
        self.tries = 0
        self.error: OSError | None = None

    def fetch(self, url: str, write: Write) -> Awaitable[None]:
        self.downloads.append(url)
        _ = write(self.data[url][:3])
        if url == "Speaker" and self.error:
            raise self.error
        _ = write(self.data[url][3:])
        return self.clock.sleep(0)

    def prove(self) -> str | None:
        self.tries += 1
        assert [asset.path.read_bytes() for asset in self.assets] == [b"alphabet", b"sentence"]
        return self.failure

    def show(self, title: str, detail: str) -> bool:
        self.progress.append((title, detail))
        return True

    def guide(self) -> speech.Setup:
        return speech.Setup(
            self.home, self.clock, self.events.append, self.assets, self.fetch, lambda: self.free, self.prove, self.show
        )


@pytest.mark.parametrize("error", [TimeoutError(), OSError(errno.ENOSPC, "full")], ids=["cut", "full"])
def test_an_interruption_keeps_finished_files_and_reopens_at_the_remaining_download(
    tmp_path: Path, error: OSError
) -> None:
    mac = Mac(tmp_path)
    mac.error = error
    first = mac.guide().page()
    assert mac.downloads == []
    stopped = click(first, "Download speech")
    assert stopped.action == "Try again"
    assert "disk" in stopped.title if error.errno == errno.ENOSPC else "Speaker" in stopped.title
    assert mac.tries == 0
    assert mac.downloads == ["English", "Speaker"]
    assert any("2 of 2" in detail for _, detail in mac.progress)
    mac.error = None
    reopened = mac.guide().page()
    assert "speaker" in reopened.detail.lower()
    assert click(reopened, "Download speech").title == "Local speech is ready"
    assert mac.downloads == ["English", "Speaker", "Speaker"]
    assert mac.tries == 1


def test_short_oversized_and_wrong_downloads_never_reach_the_recognizer(tmp_path: Path) -> None:
    mac = Mac(tmp_path)
    for invalid in (b"short", b"far too long", b"abcdefgh"):
        mac.data["Speaker"] = invalid
        page = click(mac.guide().page(), "Download speech")
        assert "Speaker" in page.title
        assert "didn’t match" in page.detail
        assert mac.tries == 0
    mac.data["Speaker"] = b"sentence"
    assert click(mac.guide().page(), "Download speech").title == "Local speech is ready"
    assert mac.downloads.count("English") == 1


def test_reopening_with_same_size_corruption_repairs_only_that_component(tmp_path: Path) -> None:
    mac = Mac(tmp_path)
    _ = click(mac.guide().page(), "Download speech")
    mac.free = 0
    assert mac.guide().page().title == "Local speech is ready"
    assert mac.tries == 2
    _ = mac.assets[0].path.write_bytes(b"tampered")
    short = mac.guide().page()
    assert "Make room" in short.title
    assert mac.downloads == ["English", "Speaker"]
    mac.free = 100_000_000
    offered = click(short, "Try again")
    mac.failure = "Wake word"
    broken = click(offered, "Download speech")
    assert "Wake word" in broken.title
    mac.failure = None
    assert click(broken, "Try again").title == "Local speech is ready"
    assert mac.tries == 4
    assert mac.downloads == ["English", "Speaker", "English"]


def test_closing_during_a_transfer_resumes_only_unfinished_work(tmp_path: Path) -> None:
    mac = Mac(tmp_path)
    mac.data["Speaker"] = b"d" * 1_000_010
    small, large = mac.assets
    mac.assets = (small, replace(large, size=len(mac.data["Speaker"])))

    def stop(title: str, detail: str) -> bool:
        _ = mac.show(title, detail)
        return title != "Speaker" or "0 MB left" not in detail

    assert click(replace(mac.guide(), progress=stop).page(), "Download speech").title == "Speech setup paused"
    assert mac.downloads == ["English", "Speaker"]
    mac.assets = (small, large)
    mac.data["Speaker"] = b"sentence"
    assert click(mac.guide().page(), "Download speech").title == "Local speech is ready"
    assert mac.downloads == ["English", "Speaker", "Speaker"]


def test_linked_development_models_cannot_be_used_or_replaced(tmp_path: Path) -> None:
    development = tmp_path / ".hands"
    development.mkdir()
    _ = (development / "English").write_bytes(b"alphabet")
    mac = Mac(tmp_path)
    (mac.home.root / "cache").symlink_to(development, target_is_directory=True)
    assert "linked" in mac.guide().page().title
    assert mac.downloads == []
    assert (development / "English").read_bytes() == b"alphabet"


def test_unknown_weights_are_kept_out_of_the_loader_even_after_setup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    development = tmp_path / ".hands"
    development.mkdir()
    sentinel = development / "weights.safetensors"
    _ = sentinel.write_bytes(b"developer")
    mac = Mac(tmp_path)
    hub = mac.home.root / "cache/huggingface/hub"
    snapshot = hub / "models--turn/snapshots/revision"
    snapshot.mkdir(parents=True)
    first, second = mac.assets
    mac.assets = (replace(first, path=snapshot / "model.safetensors"), second)
    extra = snapshot / "extra.safetensors"
    extra.symlink_to(sentinel)
    gated = hub / "models--kyutai--pocket-tts"
    gated.mkdir()
    _ = (gated / "weights").write_bytes(b"unexpected")

    def load() -> str | None:
        assert [file.read_bytes() for file in snapshot.glob("*.safetensors")] == [b"alphabet"]
        assert not gated.exists()
        return None

    guide = replace(mac.guide(), prove=load)
    assert click(guide.page(), "Download speech").title == "Local speech is ready"
    [removed] = mac.home.root.glob("unused-speech-*")
    assert (removed / gated.name / "weights").read_bytes() == b"unexpected"
    assert (removed / extra.relative_to(hub)).readlink() == sentinel

    extra.symlink_to(sentinel)
    checked: list[str | None] = []

    def files(_home: Home) -> tuple[Asset, ...]:
        return mac.assets

    def sentences(_home: Home) -> None:
        checked.append(load())

    monkeypatch.setattr(speech, "inventory", files)
    monkeypatch.setattr(speech, "local_sentences", sentences)
    speech.for_voice(mac.home, mac.clock, mac.events.append)
    assert checked == [None]
    _ = mac.assets[0].path.write_bytes(b"tampered")
    with pytest.raises(CannotStart, match="English needs repair"):
        speech.for_voice(mac.home, mac.clock, mac.events.append)
    assert checked == [None]
    assert sentinel.read_bytes() == b"developer"


def test_running_the_installed_voice_ignores_the_developers_tokenizer_and_keychain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = application_home(tmp_path)
    # The fixture has working sentence data. A broken installation must not silently use it.
    _ = PunktTokenizer("english")
    programs = Programs()

    def download(*_args: object, **_kwargs: object) -> None:
        pytest.fail("Pipecat tried to download into the user's home")

    def run(*_args: object) -> int:
        with pytest.raises(LookupError):
            local_sentences(home)
        return 0

    monkeypatch.setattr(nltk, "download", download)
    monkeypatch.setattr(nltk.data, "path", [str(home.root / "cache/nltk_data"), *nltk.data.path])

    monkeypatch.setattr(cli, "run_daemon", run)
    assert main_on_fakes(["--home", str(home.root), "run"], clock=VirtualClock(), children_on=programs) == 0
    assert programs.asked == []
    _ = PunktTokenizer("english")


def test_only_a_successful_offline_probe_in_the_app_cache_can_advance(tmp_path: Path) -> None:
    home = application_home(tmp_path)
    runtime = tmp_path / "Hands.app" / "runtime"
    python = runtime / "bin/python"
    settings = environment({"HOME": str(tmp_path), "HF_HOME": "/foreign", "HF_TOKEN": "private"}, home, runtime)
    children = FakeChildren(VirtualClock(), {str(python): exited(14, err=b"private")})
    assert speech.probe(children, python, settings, home) == "Wake word"
    [request] = children.asked
    assert request.cwd == home.root
    assert request.env
    assert request.env["HF_HUB_OFFLINE"] == "1"
    assert "HF_TOKEN" not in request.env
    assert Path(request.env["HF_HOME"]).is_relative_to(home.root)
    assert Path(request.env["NLTK_DATA"]).is_relative_to(home.root)
    children.programs[str(python)] = exited(0)
    assert speech.probe(children, python, settings, home) is None
