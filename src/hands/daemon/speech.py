"""Prepare pinned local speech files while the menu app is running."""

import errno
import hashlib
import shutil
import tempfile
import zipfile
from collections.abc import Awaitable, Callable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from enum import IntEnum
from functools import partial
from pathlib import Path
from typing import BinaryIO
from urllib.parse import urlsplit

import aiohttp

from hands.brain import pinned
from hands.brain.pinned import download as web_request
from hands.clock import Clock
from hands.daemon import cli
from hands.daemon.operations import Cancellation, Stopped
from hands.daemon.starting import CannotStart, Remedy
from hands.sessions import wide
from hands.sessions.child import Children, Ran
from hands.sessions.files import replace_whole
from hands.sessions.home import Home
from hands.sessions.payload import Rejected
from hands.sessions.waitstatus import Exited
from hands.voice import pinnedfile
from hands.voice.pinnedfile import bounded
from hands.voice.speechfiles import SENTENCES, Asset, embeddings, inventory, local_sentences
from hands.voice.voicechoice import DEFAULT, Chosen, LibraryVoice, Voice, spoken

type Fetch = Callable[[str, Sink], Awaitable[None]]
type Progress = Callable[[str, str], None]


class Component(IntEnum):
    """The probe's exit status identifies the failed operation without sharing model output."""

    TRANSCRIPTION = 10
    STREAMING = 11
    TURN = 12
    ECHO = 13
    WAKE = 14
    SENTENCES = 15
    SPEAKER = 16


NAMES = {
    Component.TRANSCRIPTION: "English transcription",
    Component.STREAMING: "Live speech and speaker detection",
    Component.TURN: "End of turn",
    Component.ECHO: "Echo cancellation",
    Component.WAKE: "Wake word",
    Component.SENTENCES: "English sentences",
    Component.SPEAKER: "Spoken replies",
}


def probe(children: Children, python: Path, environment: Mapping[str, str], home: Home) -> Awaitable[str | None]:
    async def run() -> str | None:
        """The child uses its working directory as its app home. Release its MLX memory on exit."""
        checked = await children.run(
            str(python),
            "-IB",
            "-m",
            "hands.daemon.speechcheck",
            cwd=home.root,
            env={**environment, "HF_HUB_OFFLINE": "1"},
            limit=240,
        )
        match checked:
            case Ran(ending=Exited(0)):
                return None
            case Ran(ending=Exited(code)) if code in Component:
                return NAMES[Component(code)]
            case _:
                return "The local speech check"

    return run()


class Interrupted(Exception):
    """The host stopped delivering bytes. The next request can use the prefix."""

    def result(self) -> "Disconnected":
        return Disconnected(f"{self} download interrupted", "Check your connection, then resume the download.")


class Incorrect(Exception):
    """A file failed its size or digest check."""


def amount(size: int) -> str:
    if size >= 1_000_000_000:
        return f"{size / 1_000_000_000:.2f} GB"
    return f"{max(1, (size + 999_999) // 1_000_000)} MB" if size else "0 MB"


def private(home: Home, path: Path) -> None:
    """[LAW:effects-at-boundaries] The app never borrows files or overwrites a linked developer cache."""
    current = home.root
    for part in path.relative_to(home.root).parts:
        current = current / part
        if part == ".." or current.is_symlink():
            raise OSError(errno.ELOOP, "Linked speech data")


def unpack(home: Home, archive: Path) -> None:
    """Repair English tokenizer data directly from the verified archive, even when offline."""
    with zipfile.ZipFile(archive) as data:
        for name in data.namelist():
            if name.startswith("punkt_tab/english/") and not name.endswith("/"):
                path = home.root / "cache/nltk_data/tokenizers" / name
                private(home, path)
                content = data.read(name)
                if not path.is_file() or path.read_bytes() != content:
                    replace_whole(path, content.decode(), 0o600)


def chunks(source: BinaryIO, stop: Cancellation | None) -> Iterator[bytes]:
    while chunk := source.read(1 << 20):
        if stop:
            stop.check()
        yield chunk


def complete(asset: Asset, stop: Cancellation | None = None) -> bool:
    try:
        if asset.path.stat().st_size != asset.size:
            return False
        with asset.path.open("rb") as source:
            digest = hashlib.sha256()
            for chunk in chunks(source, stop):
                digest.update(chunk)
            return asset.pin.matches(digest.hexdigest())
    except FileNotFoundError:
        return False


def local_voice(home: Home, kept: Chosen) -> Voice:
    """Startup is offline. If an optional file was lost, retain the preference for a later retry."""
    if not isinstance(kept, LibraryVoice) and (asset := embeddings(home).get(kept)) is not None and complete(asset):
        return kept
    return DEFAULT


# A short spoken request cannot wait out the setup download budget on each of several host addresses.
VOICE_DEADLINE = 12.0


async def fetch_voice(
    home: Home, clock: Clock, voice: Chosen, download: pinnedfile.Download = pinnedfile.downloaded
) -> None:
    """An explicit choice or preview can add one public voice while the Hub stays offline."""
    if isinstance(voice, LibraryVoice) or (asset := embeddings(home).get(voice)) is None:
        raise Rejected("Choose a built-in voice. Ask to hear the available voices.")
    private(home, asset.path)
    pin = replace(asset.pin, name=asset.path.name)
    try:
        _ = await bounded(asset.path.parent, pin, clock, download, VOICE_DEADLINE)
    except pinnedfile.Unserved as error:
        raise OSError(f"I couldn't download {spoken(voice)}. Try again or ask for another voice.") from error


def isolate(home: Home, assets: tuple[Asset, ...]) -> int:
    """[LAW:single-enforcer] MLX opens every weights file and Pocket may prefer an unrelated cached model.
    Keep only the verified inventory visible to loaders. Move unexpected entries intact, never follow links.
    """
    hub = home.root / "cache/huggingface/hub"
    private(home, hub)
    files = {asset.path for asset in assets if asset.path.is_relative_to(hub)}
    optional = {asset.path: asset for name, asset in embeddings(home).items() if name != DEFAULT}
    folders = {p for file in files | optional.keys() for p in file.parents if p.is_relative_to(hub)}
    saved: Path | None = None
    moved = 0
    pending = [hub] if hub.is_dir() else []
    while pending:
        for path in pending.pop().iterdir():
            if not path.is_symlink():
                if path in folders and path.is_dir():
                    pending.append(path)
                    continue
                if path.is_file() and (path in files or (path in optional and complete(optional[path]))):
                    continue
            if saved is None:
                saved = Path(tempfile.mkdtemp(prefix="unused-speech-", dir=home.root))
            destination = saved / path.relative_to(hub)
            destination.parent.mkdir(parents=True, exist_ok=True)
            _ = path.rename(destination)
            moved += 1
    return moved


def restore_snapshot(home: Home, asset: Asset, stop: Cancellation | None) -> bool:
    """An earlier release may need a snapshot moved aside by a newer inventory."""
    hub = home.root / "cache/huggingface/hub"
    if not asset.path.is_relative_to(hub):
        return False
    for saved in home.root.glob("unused-speech-*"):
        prior = saved / asset.path.relative_to(hub)
        if prior.is_symlink() or not prior.is_file():
            continue
        try:
            private(home, prior)
        except OSError:
            continue
        if complete(replace(asset, path=prior), stop):
            asset.path.parent.mkdir(parents=True, exist_ok=True)
            _ = prior.replace(asset.path)
            return True
    return False


def missing_files(home: Home, assets: tuple[Asset, ...], checking: Callable[[Asset], None],
                  stop: Cancellation | None = None) -> list[Asset]:
    """Held under the same home lock by the setup worker and the voice process."""
    missing: list[Asset] = []
    for asset in assets:
        checking(asset)
        private(home, asset.path)
        staged(asset).unlink(missing_ok=True)
        if not complete(asset, stop) and not restore_snapshot(home, asset, stop):
            missing.append(asset)
    wide.annotate(set_aside=isolate(home, assets))
    return missing


def tokenizer(home: Home, assets: tuple[Asset, ...]) -> None:
    for asset in assets:
        if asset.pin == SENTENCES:
            unpack(home, asset.path)


def for_voice(home: Home, clock: Clock, record: Callable[[wide.WideEvent], None]) -> None:
    """Recheck after setup, before any loader sees the cache. Only setup downloads required files."""
    with wide.unit("speech.verify", record, wide.begun(clock)):
        assets = inventory(home)
        try:
            if missing := missing_files(home, assets, lambda _: None):
                raise CannotStart(f"{missing[0].component} needs repair. Open Downloads in Settings to repair it.", remedy=Remedy.SPEECH)
            tokenizer(home, assets)
            local_sentences(home)
        except (OSError, LookupError, ValueError) as error:
            wide.annotate(reason=type(error).__name__)
            raise CannotStart("Can’t load local speech. Open Downloads in Settings to repair speech.", remedy=Remedy.SPEECH) from error


def staged(asset: Asset) -> Path:
    return asset.path.with_name(f".{asset.path.name}.download")


class Sink:
    """One pinned asset. The transport may resume a prefix or send the whole representation."""

    def __init__(self, stream: BinaryIO, size: int, advance: Callable[[int], None], stop: Cancellation) -> None:
        self.stream = stream
        self.size = size
        self.advance = advance
        self.digest = hashlib.sha256()
        for chunk in chunks(stream, stop):
            self.digest.update(chunk)
        self.received = stream.tell()
        self.advance(self.received)

    def response(self, status: int, content_range: str | None) -> None:
        # [LAW:effects-at-boundaries] A full response to Range replaces the prefix. Never append it.
        if status == 206 and content_range == f"bytes {self.received}-{self.size - 1}/{self.size}":
            return
        if status != 200:
            raise Incorrect
        if self.received:
            _ = self.stream.seek(0)
            _ = self.stream.truncate()
            self.received = 0
            self.digest = hashlib.sha256()
            self.advance(0)

    def __call__(self, chunk: bytes) -> None:
        self.received += len(chunk)
        if self.received > self.size:
            raise Incorrect
        _ = self.stream.write(chunk)
        self.digest.update(chunk)
        self.advance(self.received)


class Staging:
    """[LAW:decomposition] Retain at most one unpublished prefix outside the model loader's cache."""

    def __init__(self) -> None:
        self.partial: Path | None = None

    @staticmethod
    def path(home: Home, asset: Asset) -> Path:
        return home.root / f".speech-{asset.pin.digest}.part"

    def saved(self, home: Home, missing: list[Asset]) -> int:
        if self.partial and any(self.path(home, file) == self.partial for file in missing):
            return self.partial.stat().st_size
        return 0

    def discard(self) -> None:
        if self.partial:
            self.partial.unlink(missing_ok=True)
            self.partial = None


async def download(
    staging: Staging, home: Home, request: Fetch, asset: Asset, advance: Callable[[int], None],
    stop: Cancellation,
) -> None:
    temporary = staging.path(home, asset)
    if staging.partial != temporary:
        staging.discard()
        temporary.unlink(missing_ok=True)
        staging.partial = temporary
    try:
        with temporary.open("r+b" if temporary.exists() else "x+b") as stream:
            sink = Sink(stream, asset.size, advance, stop)
            if sink.received < asset.size:
                await request(asset.pin.url, sink)
        if sink.received != asset.size or not asset.pin.matches(sink.digest.hexdigest()):
            raise Incorrect
        _ = temporary.replace(asset.path)
        staging.partial = None
    except aiohttp.ClientResponseError as error:
        if error.status in (408, 429) or 500 <= error.status < 600:
            raise Interrupted(asset.component) from error
        staging.discard()
        raise
    except (TimeoutError, aiohttp.ClientConnectionError, aiohttp.ClientPayloadError) as error:
        # [LAW:no-ambient-temporal-coupling] A broken connection leaves the same usable prefix as Pause.
        raise Interrupted(asset.component) from error
    except Stopped:
        raise
    except Exception:
        staging.discard()
        raise


@dataclass(frozen=True)
class Result:
    title: str
    detail: str


@dataclass(frozen=True)
class Suspended(Result):
    """The writer has closed and yielded its prefix."""


@dataclass(frozen=True)
class Disconnected(Suspended):
    """An interrupted transfer is retryable on the same terms as a paused one."""


@dataclass(frozen=True)
class Ready(Result):
    """The complete local installation passed the speech probe."""


@dataclass(frozen=True, kw_only=True)
class NeedsCheck(Result):
    """Installation or a live start identified a required problem."""


@dataclass(frozen=True, kw_only=True)
class DownloadOffer(NeedsCheck):
    missing: tuple[Asset, ...]

    @property
    def required(self) -> int:
        return sum(file.size for file in self.missing)


@dataclass(frozen=True)
class Setup:
    home: Home
    clock: Clock
    record: Callable[[wide.WideEvent], None]
    assets: tuple[Asset, ...]
    fetch: Fetch
    free: Callable[[], int]
    prove: Callable[[], Awaitable[str | None]]
    progress: Progress
    access: cli.SetupAccess
    stop: Cancellation = field(default_factory=Cancellation)
    staging: Staging = field(default_factory=Staging)

    def show(self, title: str, detail: str) -> None:
        self.progress(title, detail)
        self.stop.check()

    def install(self, consent: int = 0) -> Result:
        with wide.unit("setup.speech", self.record, wide.begun(self.clock)):
            try:
                with self.access.hold() as owner:
                    if owner:
                        wide.annotate(result="busy")
                        return Result("Hands is busy", "Wait for the other setup or voice session to finish.")
                    return self.prepare(consent)
            except Interrupted as error:
                wide.fail("interrupted")
                return error.result()
            except Stopped:
                wide.annotate(paused=True)
                return Suspended("Speech setup paused", "Hands kept the completed downloads.")
            except OSError as error:
                wide.annotate(errno=error.errno)
                if error.errno == errno.ENOSPC:
                    return self.retry("Your disk is full", "Free some space on this Mac.")
                if error.errno == errno.ELOOP:
                    return self.retry(
                        "Speech data is linked",
                        "Restore the original Hands data folder. Hands won't change a linked cache.",
                    )
                return self.retry("Can’t save speech data", "Check that Hands can read and write its data folder.")

    def retry(self, title: str, detail: str) -> Result:
        wide.fail(title)
        return NeedsCheck(title, f"{detail}\n\nHands will reuse verified files.")

    def prepare(self, consent: int) -> Result:
        missing = missing_files(
            self.home, self.assets, lambda asset: self.show("Checking local speech files", asset.component), self.stop,
        )
        required = sum(asset.size for asset in missing)
        wide.annotate(missing=len(missing), download_bytes=required, kept=len(self.assets) - len(missing))
        if required:
            # Leave room for the tokenizer and filesystem metadata beyond the pinned bytes.
            space = self.free()
            needed = required - self.staging.saved(self.home, missing) + 10_000_000
            if space < needed:
                return self.retry(
                    "Make room for speech",
                    f"Hands needs {amount(needed)} free. This Mac has {amount(space)} available.",
                )
            if required > consent:
                return DownloadOffer(
                    "Download speech for this Mac",
                    f"{amount(required)} left. First up is {missing[0].component}. "
                    "Hands uses these files to hear English, speak, reduce echo and detect “Hey Hands”. "
                    "Other voices are optional.\n\nHands downloads each file once and keeps it here. "
                    "Transcription runs on this Mac. Claude needs an internet connection to answer.",
                    missing=tuple(missing),
                )
        remaining = required
        for index, asset in enumerate(missing, 1):
            wide.annotate(component=asset.component)
            asset.path.parent.mkdir(parents=True, exist_ok=True)
            try:
                self.transfer(asset, remaining, f"{index} of {len(missing)}")
            except (Incorrect, *pinned.DOWNLOAD_FAILURES) as error:
                wide.annotate(reason=type(error).__name__)
                reason = (
                    "The file didn’t match the verified version."
                    if isinstance(error, Incorrect)
                    else f"Check your connection to {urlsplit(asset.pin.url).hostname or 'the model host'}."
                )
                return self.retry(
                    f"{asset.component} download interrupted", f"{reason} Your Claude sign-in is separate."
                )
            remaining -= asset.size
        tokenizer(self.home, self.assets)
        self.show(
            "Trying local speech",
            "Listening to a sample recording and making a spoken reply. Your microphone stays off.",
        )
        failure = self.stop.run(self.prove)
        if failure:
            wide.annotate(component=failure)
            return self.retry(
                f"{failure} couldn’t start",
                "Try the local check again here. If it still fails, reinstall the app to repair its runtime.",
            )
        wide.annotate(ready=True)
        return Ready(
            "Local speech is ready",
            "Hands understood a sample recording and made a spoken reply. Your microphone hasn’t been used.",
        )

    def transfer(self, asset: Asset, remaining: int, position: str) -> None:
        def progress(received: int) -> None:
            self.show(asset.component, f"File {position} · {amount(remaining - received)} left in total")

        self.receive(asset, progress)

    def receive(self, asset: Asset, progress: Callable[[int], None], *, deadline: float | None = None) -> None:
        async def receive() -> None:
            try:
                async with self.clock.timeout(deadline):
                    await download(self.staging, self.home, self.fetch, asset, progress, self.stop)
            except TimeoutError as error:
                raise Interrupted(asset.component) from error

        def request() -> Awaitable[None]:
            return receive()

        self.stop.run(request)


def web_download(url: str, sink: Sink) -> Awaitable[None]:
    return web_request(pinned.STALL_SECONDS, url, sink, offset=sink.received, response_start=sink.response)


def setup(
    access: cli.SetupAccess,
    children: Children,
    environment: Mapping[str, str],
    python: Path,
    progress: Progress,
) -> Setup:
    home = access.home
    return Setup(
        home,
        access.clock,
        access.record,
        inventory(home),
        web_download,
        lambda: shutil.disk_usage(home.root).free,
        partial(probe, children, python, environment, home),
        progress,
        access,
    )
