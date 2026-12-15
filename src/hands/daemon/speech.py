"""First-use speech preparation, serialized with the app's daemon and account checks."""

import asyncio
import errno
import hashlib
import shutil
import tempfile
import zipfile
from collections.abc import Awaitable, Callable, Coroutine, Mapping
from dataclasses import dataclass, replace
from enum import IntEnum
from functools import partial
from pathlib import Path
from urllib.parse import urlsplit

from hands.brain import pinned
from hands.brain.pinned import download as web_download
from hands.clock import Clock
from hands.daemon import cli
from hands.daemon.guidance import Page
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

type Fetch = Callable[[str, pinned.Write], Awaitable[None]]
type Progress = Callable[[str, str], bool]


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


def probe(children: Children, python: Path, environment: Mapping[str, str], home: Home) -> str | None:
    """A fresh interpreter sees just the installed model cache. Release its MLX memory on exit."""
    checked = children.run_blocking(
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


class Paused(Exception):
    """The person closed the window between files or during a transfer."""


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


def complete(asset: Asset) -> bool:
    try:
        if asset.path.stat().st_size != asset.size:
            return False
        with asset.path.open("rb") as source:
            return asset.pin.matches(hashlib.file_digest(source, "sha256").hexdigest())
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


def restore_snapshot(home: Home, asset: Asset) -> bool:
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
        if complete(replace(asset, path=prior)):
            asset.path.parent.mkdir(parents=True, exist_ok=True)
            _ = prior.replace(asset.path)
            return True
    return False


def missing_files(home: Home, assets: tuple[Asset, ...], checking: Callable[[Asset], None]) -> list[Asset]:
    """Held under the same home lock by the setup worker and the voice process."""
    missing: list[Asset] = []
    for asset in assets:
        checking(asset)
        private(home, asset.path)
        staged(asset).unlink(missing_ok=True)
        if not complete(asset) and not restore_snapshot(home, asset):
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
                raise CannotStart(f"{missing[0].component} needs repair. Reopen Hands to finish speech setup.", remedy=Remedy.SPEECH)
            tokenizer(home, assets)
            local_sentences(home)
        except (OSError, LookupError, ValueError) as error:
            wide.annotate(reason=type(error).__name__)
            raise CannotStart("Can’t load local speech. Reopen Hands to repair the speech files.", remedy=Remedy.SPEECH) from error


def staged(asset: Asset) -> Path:
    return asset.path.with_name(f".{asset.path.name}.download")


async def download(fetch: Fetch, asset: Asset, advance: Callable[[int], None]) -> None:
    """Stage at most one file beside its destination. Neither a crash nor a short read publishes a partial file."""
    temporary = staged(asset)
    digest = hashlib.sha256()
    received = 0
    try:
        with temporary.open("xb") as stream:

            def write(chunk: bytes) -> None:
                nonlocal received
                received += len(chunk)
                if received > asset.size:
                    raise Incorrect
                _ = stream.write(chunk)
                digest.update(chunk)
                advance(received)

            await fetch(asset.pin.url, write)
        if received != asset.size or not asset.pin.matches(digest.hexdigest()):
            raise Incorrect
        _ = temporary.replace(asset.path)
    finally:
        temporary.unlink(missing_ok=True)


@dataclass(frozen=True)
class Setup:
    home: Home
    clock: Clock
    record: Callable[[wide.WideEvent], None]
    assets: tuple[Asset, ...]
    fetch: Fetch
    free: Callable[[], int]
    prove: Callable[[], str | None]
    progress: Progress
    proceed: Callable[[], Page] | None = None
    sign_in: Callable[[], Page] | None = None

    def show(self, title: str, detail: str) -> None:
        if not self.progress(title, detail):
            raise Paused

    def page(self, consent: int = 0) -> Page:
        result = self.check(consent)
        if self.sign_in:
            return replace(result, alternative=("Check sign-in", self.sign_in))
        return result

    def check(self, consent: int) -> Page:
        with wide.unit("setup.speech", self.record, wide.begun(self.clock)):
            try:
                with cli.during_setup(self.clock, self.home, self.record) as owner:
                    if owner:
                        return self.retry("Hands is busy", "Wait for the other setup or voice session to finish.")
                    return self.prepare(consent)
            except Paused:
                wide.annotate(paused=True)
                return Page("Speech setup paused", "Hands kept the completed downloads.", "Resume", self.page)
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

    def retry(self, title: str, detail: str) -> Page:
        wide.fail(title)
        return Page(title, f"{detail}\n\nHands will reuse verified files.", "Try again", self.page)

    def prepare(self, consent: int) -> Page:
        missing = missing_files(
            self.home, self.assets, lambda asset: self.show("Checking local speech files", asset.component)
        )
        required = sum(asset.size for asset in missing)
        wide.annotate(missing=len(missing), download_bytes=required, kept=len(self.assets) - len(missing))
        if required:
            # Leave room for the tokenizer and filesystem metadata beyond the pinned bytes.
            space = self.free()
            needed = required + 10_000_000
            if space < needed:
                return self.retry(
                    "Make room for speech",
                    f"Hands needs {amount(needed)} free. This Mac has {amount(space)} available.",
                )
            if required > consent:
                return Page(
                    "Download speech for this Mac",
                    f"{amount(required)} left. First up is {missing[0].component}. "
                    "Hands uses these files to hear English, speak, reduce echo and detect “Hey Hands”. "
                    "Other voices are optional.\n\nHands downloads each file once and keeps it here. "
                    "Transcription runs on this Mac. Claude needs an internet connection to answer.",
                    "Download speech",
                    lambda: self.page(required),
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
        failure = self.prove()
        if failure:
            wide.annotate(component=failure)
            return self.retry(
                f"{failure} couldn’t start",
                "Reopen Hands to try the local check again. If it still fails, reinstall the app to repair its runtime.",
            )
        wide.annotate(ready=True)
        return Page(
            "Local speech is ready",
            "Hands understood a sample recording and made a spoken reply. Your microphone hasn’t been used.",
            "Continue" if self.proceed else "Check again",
            self.proceed or self.page,
        )

    def transfer(self, asset: Asset, remaining: int, position: str) -> None:
        last = -1

        def progress(received: int) -> None:
            nonlocal last
            # Post at most once per MB. The main thread also tells the worker when the window closes.
            shown = received // 1_000_000
            if shown != last:
                last = shown
                self.show(
                    asset.component, f"Downloading file {position} · {amount(remaining - received)} left in total"
                )

        progress(0)
        work: Coroutine[object, object, None] = download(self.fetch, asset, progress)
        asyncio.run(work)


def fetch(url: str, write: pinned.Write) -> Awaitable[None]:
    return web_download(pinned.STALL_SECONDS, url, write)


def setup(
    home: Home,
    children: Children,
    environment: Mapping[str, str],
    python: Path,
    record: Callable[[wide.WideEvent], None],
    progress: Progress,
    sign_in: Callable[[], Page] | None = None,
    proceed: Callable[[], Page] | None = None,
) -> Setup:
    return Setup(
        home,
        children.clock,
        record,
        inventory(home),
        fetch,
        lambda: shutil.disk_usage(home.root).free,
        partial(probe, children, python, environment, home),
        progress,
        sign_in=sign_in,
        proceed=proceed,
    )
