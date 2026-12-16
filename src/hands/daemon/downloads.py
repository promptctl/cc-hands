"""What local speech requires and what the person has chosen to download."""

import asyncio
import threading
from collections.abc import Coroutine
from dataclasses import dataclass, replace
from enum import Enum, auto

from hands.daemon import speech
from hands.daemon.speech import fetch_voice
from hands.daemon.guidance import Page
from hands.voice.speechfiles import Asset, embeddings, phone_runtime
from hands.voice.voicechoice import DEFAULT, Voice, chosen, spoken


PURPOSE = {
    "English transcription": "Whisper · final transcript",
    "Live speech": "Nemotron · hear interruptions as you speak",
    "Speaker detection": "Distinguish speakers",
    "End of turn": "Know when you finish speaking",
    "Spoken replies": f"Pocket TTS · reply in {spoken(DEFAULT)}",
    "English sentences": "Split replies into sentences",
    "Echo cancellation": "Keep Hands from hearing its own reply",
    "Wake word": "Recognize “Hey Hands” on this Mac",
}


def present(asset: Asset) -> bool:
    try:
        return asset.path.stat().st_size == asset.size
    except FileNotFoundError:
        return False


@dataclass(frozen=True)
class Inventory:
    remaining: int
    installed: int
    details: str
    can_speak: bool
    extras: tuple[tuple[Voice, Asset, bool], ...]
    problem: str = ""


def inventory(setup: speech.Setup) -> Inventory:
    try:
        return inspect(setup)
    except OSError as error:
        return Inventory(0, 0, "", False, (), f"Check access to the speech folder. {error}")


def inspect(setup: speech.Setup) -> Inventory:
    required: dict[str, int] = {}
    missing: dict[str, int] = {}
    for file in setup.assets:
        name = file.component
        required[name] = required.get(name, 0) + file.size
        if not present(file):
            missing[name] = missing.get(name, 0) + file.size
    remaining = sum(missing.values())
    extras = tuple(
        (voice, asset, present(asset)) for voice, asset in embeddings(setup.home).items() if voice != DEFAULT
    )
    installed = sum(required.values()) - remaining + sum(asset.size for _, asset, kept in extras if kept)
    lines = []
    for name, size in required.items():
        status = "installed" if name not in missing else f"{speech.amount(missing[name])} left"
        lines.append(f"{PURPOSE.get(name, name)}   {speech.amount(size)} · {status}")
    phone = sum(file.size for file in phone_runtime(setup.home) if not present(file))
    if phone:
        lines.append(f"\nPhone wake word · {speech.amount(phone)} on first use on your phone.")
    return Inventory(remaining, installed, "\n".join(lines), "Spoken replies" not in missing, extras)


class State(Enum):
    RUNNING = auto()
    PAUSED = auto()
    CANCELLED = auto()


class Transfer:
    """[LAW:no-ambient-temporal-coupling] One worker owns staging, even while the window is closed."""

    def __init__(self) -> None:
        self.changed = threading.Condition()
        self.state = State.RUNNING
        self.message = "Checking installed files…"

    def set(self, state: State) -> None:
        with self.changed:
            if self.state != State.CANCELLED:
                self.state = state
                self.changed.notify_all()

    def progress(self, title: str, detail: str) -> bool:
        with self.changed:
            self.message = f"{title} · {detail}"
            _ = self.changed.wait_for(lambda: self.state != State.PAUSED)
            return self.state != State.CANCELLED

    def download(self, setup: speech.Setup, consent: int) -> Page:
        outcome = replace(setup, progress=self.progress).page(consent)
        if self.state == State.CANCELLED:
            return Page("Download cancelled", "Completed files are saved. An unfinished file starts over.", "")
        return outcome


def extra(setup: speech.Setup, name: Voice, remove: bool) -> Page:
    if remove:
        if name == chosen(setup.home):
            return Page("This is your current voice", "Choose another voice in Audio before removing it.", "")
        embeddings(setup.home)[name].path.unlink(missing_ok=True)
        return Page("Voice removed", spoken(name), "")
    task: Coroutine[object, object, None] = fetch_voice(setup.home, setup.clock, name)
    asyncio.run(task)
    return Page("Voice installed", f"Choose {spoken(name)} in Audio.", "")
