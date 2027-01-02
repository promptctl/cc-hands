"""The menu app owns ongoing work. Window visibility has no part in voice readiness."""

from collections.abc import Callable
from concurrent.futures import Executor
from dataclasses import replace

from hands.daemon import service, soundsettings, speech
from hands.daemon.access import Access
from hands.daemon.accountsettings import Accounts
from hands.daemon.application import Application, Menu
from hands.daemon.connections import Projects
from hands.daemon.downloads import Library
from hands.daemon.guidance import Page
from hands.daemon.playerlink import PlayerLink
from hands.daemon.starting import Remedy
from hands.sessions.child import Children, Probes


class Resident:
    def __init__(
        self, app: Application, downloads: speech.Setup, worker: Executor,
        auth: Callable[[Probes], Children] | None, audio: soundsettings.AudioIO | None,
    ) -> None:
        self.controller = app
        home, clock = app.signed.home, app.signed.clock
        self.accounts = Accounts(app, worker, self.changing, auth)
        self.library = Library(replace(downloads, access=app.signed.access), worker)
        self.access = Access(app, worker, self.start)
        self.sound = soundsettings.Controls(home, clock, audio or soundsettings.installed(home, clock), worker)
        self.projects = Projects(app, worker)
        self.player: PlayerLink | None = None
        self.voice: Page | None = None
        self.pending = False
        self.closed = False

    def open(self) -> None:
        if self.accounts.installed and self.accounts.has_key is not None:
            self.accounts.inspect()
            self.pending = True

    def refresh(self) -> None:
        self.accounts.refresh()
        self.library.refresh()
        self.access.refresh()
        self.projects.refresh()
        self.sound.refresh()

    @property
    def ready(self) -> bool:
        # [LAW:one-source-of-truth] Optional downloads, project scans and the selected pane cannot gate a conversation.
        return (self.accounts.ready and self.library.ready and self.access.valid
                and self.access.microphone and self.access.keyboard and not self.sound.choosing)

    def changing(self) -> None:
        if self.player:
            self.player.follow(None)
        self.pending |= self.controller.voice.active
        self.voice = None
        self.controller.checks.cancel()
        self.controller.show(None)

    def start(self) -> None:
        self.refresh()
        self.pending = True
        if (state := self.reconcile()) is not None:
            self.observe(state)

    def reconcile(self) -> service.State | None:
        if not self.pending or self.accounts.work.busy or self.library.required.current or self.sound.choosing:
            return None
        self.pending = False
        if self.ready and not self.controller.voice.active:
            return self.controller.launch()
        return None

    def observe(self, state: service.State) -> None:
        self.voice = self.controller.display(state)
        if state == Remedy.SPEECH:
            self.library.failed()
        if state == Remedy.ACCOUNT or (isinstance(state, service.Observed) and state.expired):
            self.accounts.expired()
        if self.controller.available(state):
            self.projects.observe(state)
            if self.player:
                self.player.follow(state)
        elif self.player:
            self.player.follow(None)

    def poll(self) -> service.State | None:
        self.sound.collect()
        self.accounts.collect()
        repair = self.library.issue
        self.library.collect()
        if repair and not self.library.issue and not self.controller.voice.active:
            self.voice = None
        self.access.poll()
        self.projects.collect()
        state = self.reconcile()
        if state is None and self.controller.voice.active and not self.accounts.work.busy:
            state = self.controller.voice.read()
        if state is not None:
            self.observe(state)
        return state

    def menu(self) -> None:
        if not self.controller.voice.active and not self.closed:
            if self.player:
                self.player.follow(None)
            self.controller.show(Menu("✋", "Open Settings to start voice") if self.ready else
                          Menu("✋ •", "Open Settings to see what voice needs"))

    def stop_work(self) -> None:
        if self.player:
            self.player.follow(None)
        self.pending = False
        self.sound.close()
        self.accounts.close()
        self.library.close()

    def shutdown(self) -> bool:
        if self.closed:
            return True
        if not self.controller.quit():
            return False
        self.closed = True
        self.stop_work()
        return True
