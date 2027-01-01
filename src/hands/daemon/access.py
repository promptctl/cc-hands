"""Microphone and keyboard access. Only explicit requests may open a system dialog."""

from collections.abc import Callable
from concurrent.futures import Executor
from functools import partial

from hands.daemon import audiosetup
from hands.daemon.application import Application
from hands.daemon.guidance import Page
from hands.daemon.operations import Failure, Operation
from hands.daemon.panels import Button, Panel
from hands.voice import talkkey


class Permission:
    def __init__(self, worker: Executor, setup: audiosetup.Setup, section: audiosetup.Pane) -> None:
        self.work = Operation[Page](worker)
        self.setup = setup
        self.section = section
        self.requested = False
        self.message = ""

    def open(self) -> None:
        self.work.begin(partial(self.setup.settings, self.section))

    def observe(self, granted: bool) -> None:
        result = self.work.take()
        if granted:
            self.requested = False
            self.message = ""
        elif isinstance(result, Failure):
            self.message = result.message
        elif result:
            self.message = result.title


class Access:
    def __init__(self, app: Application, worker: Executor, resume: Callable[[], None]) -> None:
        self.app = app
        self.resume = resume
        self.input = Permission(worker, app.audio, audiosetup.Pane.MICROPHONE)
        self.key = Permission(worker, app.audio, audiosetup.Pane.KEY)
        self.issue = ""
        self.valid = False
        self.read_side()
        self.mic = app.audio.access.microphone()
        self.keyboard = app.audio.access.keyboard()

    def read_side(self) -> None:
        try:
            self.app.side = talkkey.side(self.app.signed.home.root)
        except (OSError, ValueError):
            self.valid = False
            self.issue = "Can’t read the saved talk key. Choose a side to restore it."
        else:
            self.valid = True

    @property
    def microphone(self) -> bool:
        return self.mic == audiosetup.Authorization.AUTHORIZED

    def refresh(self) -> None:
        self.mic = self.app.audio.access.microphone()
        self.keyboard = self.app.audio.access.keyboard()
        self.input.observe(self.microphone)
        self.key.observe(self.keyboard)

    def poll(self) -> None:
        if self.input.requested or self.key.requested or self.input.work.busy or self.key.work.busy:
            self.refresh()

    def request(self, permission: Permission) -> None:
        permission.requested = True
        if permission is self.input:
            self.app.audio.access.request_microphone()
        else:
            self.app.audio.access.request_keyboard()
        self.refresh()

    def choose_side(self, next_side: talkkey.Side, running: bool) -> None:
        if running and not self.app.voice.pause():
            self.issue = "Voice is still stopping. Try again in a moment."
            return
        try:
            talkkey.select(self.app.signed.home.root, next_side)
        except OSError as error:
            self.issue = f"Couldn’t save the talk key. {error}"
            self.read_side()
        else:
            self.app.side = next_side
            self.issue = ""
            self.valid = True
        if running:
            self.resume()

    def side_button(self, side: talkkey.Side, running: bool) -> Button:
        return Button(("choose-side", side, running), f"Use {side} keys", partial(self.choose_side, side, running),
                      "Restarts voice and clears drafts" if running else "Shift and Command")

    def panel(self, permission: Permission, relaunch: Callable[[], None]) -> Panel:
        mic = permission is self.input
        name = "Microphone" if mic else "Input Monitoring"
        granted = self.microphone if mic else self.keyboard
        detail = "Hands uses your microphone to hear spoken requests." if mic else (
            f"Input Monitoring lets Hands recognize {self.app.side} Shift while you’re in another app. "
            "Hands checks for other keys to distinguish holding the key from typing."
        )
        actions: list[Button] = []
        if granted:
            if not mic:
                detail += (f"\n\nHold {self.app.side} Shift to talk and release to send. Triple-tap {self.app.side} Shift "
                           f"for conversation or {self.app.side} Command for the wake word.")
        else:
            detail += (f"\n\nSystem Settings → Privacy & Security → {name}. Enable Hands. "
                       "If it’s missing, click + and choose Hands in Applications." if not mic else
                       f"\n\nSystem Settings → Privacy & Security → {name}. Enable Hands.")
            if not permission.requested and (not mic or self.mic == audiosetup.Authorization.UNDETERMINED):
                actions.append(Button(("request-permission", permission.section), f"Request {name}", partial(self.request, permission)))
            if not permission.work.busy:
                actions.append(Button(("open-permission", permission.section), "Open System Settings", permission.open))
            if permission.requested or permission.message or (mic and self.mic == audiosetup.Authorization.DENIED):
                detail += "\n\nIf Hands is already enabled, restart Hands so macOS can apply the change."
                actions.append(Button("relaunch", "Restart Hands", relaunch, "Stops voice and returns here"))
            if permission.message:
                detail += f"\n\n{permission.message}"
        if not mic:
            running = self.app.voice.active
            if self.issue:
                detail = self.issue + "\n\n" + detail
                actions.extend(self.side_button(side, running) for side in talkkey.Side)
            else:
                other = talkkey.Side.LEFT if self.app.side == talkkey.Side.RIGHT else talkkey.Side.RIGHT
                actions.append(self.side_button(other, running))
        return Panel(f"{name} · " + ("Allowed" if granted else "No access"), detail, tuple(actions))
