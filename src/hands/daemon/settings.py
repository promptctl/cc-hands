"""The installed Mac's persistent preferences. Only the AppKit callback consumes completed work."""

import json
from collections.abc import Callable
from concurrent.futures import Executor, Future
from dataclasses import dataclass
from enum import IntEnum
from functools import partial

from hands.daemon import audiosetup, speech
from hands.daemon.application import Action, Application, Menu
from hands.daemon.connectphone import Code
from hands.daemon.guidance import Page
from hands.voice.speechfiles import Asset


class Pane(IntEnum):
    HOME = 20
    ACCOUNT = 21
    DOWNLOADS = 22
    AUDIO = 23
    KEY = 24
    PROJECTS = 25
    PHONE = 26


NAMES = {
    Pane.HOME: "Home", Pane.ACCOUNT: "Account", Pane.DOWNLOADS: "Downloads",
    Pane.AUDIO: "Audio", Pane.KEY: "Talk key", Pane.PROJECTS: "Claude Code", Pane.PHONE: "Phone",
}
ICONS = ("house", "person.crop.circle", "arrow.down.circle", "speaker.wave.2", "keyboard", "terminal", "iphone")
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

    def render(self, pane: Pane) -> bytes:
        return json.dumps({
            "tabs": [{"id": int(key), "name": name, "icon": icon}
                     for (key, name), icon in zip(NAMES.items(), ICONS, strict=True)],
            "pane": int(pane), "title": self.title, "detail": self.detail,
            "buttons": [{"label": button.label, "note": button.note} for button in self.buttons],
            "image": self.image.decode("ascii") if self.image else "",
        }, ensure_ascii=False).encode()


@dataclass(frozen=True)
class Facts:
    claude: bool
    remaining: int
    microphone: bool
    keyboard: bool
    commands: bool

    @property
    def can_start(self) -> bool:
        return self.claude and self.remaining == 0 and self.microphone and self.keyboard


def present(asset: Asset) -> bool:
    try:
        return asset.path.stat().st_size == asset.size
    except FileNotFoundError:
        return False


def facts(app: Application, assets: tuple[Asset, ...]) -> Facts:
    signed = app.signed
    home = signed.home
    access = app.audio.access
    return Facts(
        signed.release.claude(home.brain).is_file(),
        sum(file.size for file in assets if not present(file)),
        access.microphone() == audiosetup.Authorization.AUTHORIZED,
        access.keyboard(),
        (home.commands / "hands").is_file(),
    )


class Settings:
    def __init__(self, app: Application, downloads: speech.Setup, worker: Executor) -> None:
        self.app = app
        self.downloads = downloads
        self.worker = worker
        self.pane = Pane.HOME
        self.facts = facts(app, downloads.assets)
        self.voice: Page | None = None
        self.pages: dict[Pane, Page] = {}
        self.jobs: dict[Pane, Future[Page]] = {}
        self.buttons: tuple[Button, ...] = ()

    def select(self, pane: Pane) -> None:
        self.pane = pane

    def link(self, pane: Pane, note: str) -> Button:
        return Button(NAMES[pane], partial(self.select, pane), note)

    def work(self, pane: Pane, operation: Callable[[], Page]) -> None:
        # [LAW:no-ambient-temporal-coupling] Navigation has no bearing on where a result lands.
        if pane not in self.jobs:
            self.jobs[pane] = self.worker.submit(operation)

    def collect(self) -> None:
        for pane, job in tuple(self.jobs.items()):
            if job.done():
                del self.jobs[pane]
                try:
                    self.pages[pane] = job.result()
                except Exception as error:
                    self.pages[pane] = Page(f"Couldn’t finish in {NAMES[pane]}", str(error), "")
                self.refresh()

    def refresh(self) -> None:
        self.facts = facts(self.app, self.downloads.assets)

    def start(self) -> None:
        self.refresh()
        if self.facts.can_start:
            self.voice = self.app.start()

    def home(self) -> Panel:
        f = self.facts
        account = "Check sign-in" if f.claude else "Connect your Claude account"
        if self.app.menu and self.app.menu.terminal:
            account = "Connected"
        actions = (
            self.link(Pane.ACCOUNT, account),
            self.link(Pane.DOWNLOADS, "In progress" if Pane.DOWNLOADS in self.jobs else (
                f"{speech.amount(f.remaining)} needed for speech" if f.remaining else "Speech files installed"
            )),
            self.link(Pane.AUDIO, "Microphone allowed" if f.microphone else "Allow the microphone to speak"),
            self.link(Pane.KEY, "Input Monitoring allowed" if f.keyboard else "Enable talking from other apps"),
            self.link(Pane.PROJECTS, "Review connections" if f.commands else "Optional · Connect project sessions"),
        )
        if f.can_start and not self.app.voice.active:
            actions = (Button("Start voice", self.start), *actions)
        if self.voice:
            return Panel(self.voice.title, self.voice.detail, actions)
        return Panel("Hands", "Choose what to set up. You can close Settings at any time.", actions)

    def page(self, pane: Pane, page: Page) -> Panel:
        def follow(operation: Callable[[], Page]) -> None:
            if pane == Pane.PHONE:
                self.pages[pane] = operation()
            else:
                self.work(pane, operation)

        choices: list[Button] = []
        if page.advance:
            choices.append(Button(page.action, partial(follow, page.advance)))
        if page.alternative:
            label, run = page.alternative
            choices.append(Button(label, partial(follow, run)))
        return Panel(page.title, page.detail, tuple(choices), page.image if isinstance(page, Code) else None)

    def panel(self) -> Panel:
        pane = self.pane
        if pane == Pane.HOME:
            return self.home()
        if pane in self.jobs:
            return Panel(NAMES[pane], "Working… You can keep using Settings.")
        if pane in self.pages:
            return self.page(pane, self.pages[pane])
        if pane == Pane.ACCOUNT:
            return self.page(pane, self.app.signed.introduction())
        if pane == Pane.DOWNLOADS:
            return Panel("Speech downloads", f"{speech.amount(self.facts.remaining)} left for local speech.", (
                Button("Review files", partial(self.work, pane, self.downloads.page)),
            ))
        if pane == Pane.PROJECTS:
            return Panel("Claude Code", "Connect sessions in your projects.", (
                Button("Review connection", partial(self.work, pane, self.app.connection)),
            ))
        if pane == Pane.PHONE:
            return Panel("Phone", "Use your phone to talk while Hands is running.", (
                Button("Connect phone", self.connect),
            ))
        mic = pane == Pane.AUDIO
        access = audiosetup.Pane.MICROPHONE if mic else audiosetup.Pane.KEY
        return self.page(pane, self.app.audio.permission(access, False))

    def connect(self) -> None:
        self.pane = Pane.PHONE
        if self.app.voice.active:
            self.pages[self.pane] = self.app.connect_phone()

    def visit(self, command: int) -> Panel:
        if command == Action.OPEN:
            self.start()
        elif command == Action.SHOW:
            self.refresh()
        elif command == Action.CHECK:
            self.refresh()
            self.select(Pane.HOME)
        elif command == Action.TERMINAL:
            self.select(Pane.PROJECTS)
        elif command == Action.PHONE:
            self.connect()
        elif command == Action.POLL:
            self.collect()
            if self.app.voice.active:
                if Pane.PHONE in self.pages:
                    self.pages[Pane.PHONE] = self.app.visit(self.pages[Pane.PHONE], Action.POLL)
                self.voice = self.app.status()
        elif command in Pane:
            self.select(Pane(command))
        elif FIRST_BUTTON <= command < FIRST_BUTTON + len(self.buttons):
            self.buttons[command - FIRST_BUTTON].run()
        if not self.app.voice.active and not self.voice:
            self.app.show(Menu("✋ •" if not self.facts.can_start else "✋", "Open Settings to start voice"))
        panel = self.panel()
        self.buttons = panel.buttons
        return panel
