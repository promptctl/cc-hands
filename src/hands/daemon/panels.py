"""The value rendered by the native window and its available actions."""

import json
from collections.abc import Callable
from dataclasses import dataclass
from enum import IntEnum


class Pane(IntEnum):
    HOME = 20
    ACCOUNT = 21
    DOWNLOADS = 22
    AUDIO = 23
    KEY = 24
    PROJECTS = 25
    PHONE = 26
    HELP = 27


NAMES = {
    Pane.HOME: "Home", Pane.ACCOUNT: "Account", Pane.DOWNLOADS: "Downloads",
    Pane.AUDIO: "Audio", Pane.KEY: "Talk key", Pane.PROJECTS: "Claude Code", Pane.PHONE: "Phone",
    Pane.HELP: "How to use Hands",
}
ICONS = ("house", "person.crop.circle", "arrow.down.circle", "speaker.wave.2", "keyboard", "terminal", "iphone", "questionmark.circle")
FIRST_BUTTON = 100


@dataclass(frozen=True)
class Button:
    label: str
    run: Callable[[], None]
    note: str = ""


@dataclass(frozen=True)
class Panel:
    title: str
    detail: str
    buttons: tuple[Button, ...] = ()
    image: bytes | None = None
    key_field: bool = False
    results: str = ""

    def render(self, pane: Pane) -> bytes:
        return json.dumps({
            "tabs": [{"id": int(key), "name": name, "icon": icon}
                     for (key, name), icon in zip(NAMES.items(), ICONS, strict=True)],
            "keyField": self.key_field, "pane": int(pane), "title": self.title, "detail": self.detail,
            "buttons": [{"label": button.label, "note": button.note} for button in self.buttons],
            "results": self.results,
            "image": self.image.decode("ascii") if self.image else "",
        }, ensure_ascii=False).encode()
