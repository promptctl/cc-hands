"""The Mac Settings window. The serial AppKit callback applies commands and presents current state."""

from collections.abc import Callable
from concurrent.futures import Executor
from functools import partial
from itertools import count

from hands.daemon import soundsettings, speech
from hands.daemon.application import Action, Application
from hands.daemon.connections import Phone
from hands.daemon.guidance import Page
from hands.daemon.panels import NAMES, Button, Pane, Panel
from hands.daemon.resident import Resident
from hands.sessions.child import Children, Probes


class Settings:
    def __init__(
        self, app: Application, downloads: speech.Setup, worker: Executor,
        auth: Callable[[Probes], Children] | None = None,
        audio: soundsettings.AudioIO | None = None,
    ) -> None:
        self.resident = Resident(app, downloads, worker, auth, audio)
        self.phone = Phone(app, self.back)
        self.pane = Pane.HOME
        self.visible = True
        self.restart = False
        self.buttons: dict[str, Button] = {}
        self._button_ids = count()
        self._published_pane = self.pane

    def select(self, pane: Pane) -> None:
        app = self.resident
        if self.pane == Pane.AUDIO:
            app.sound.stop()
            app.sound.pick("")
        if self.pane == Pane.PHONE:
            self.phone.dismiss()
        app.accounts.dismiss()
        self.pane = pane
        self.show()
        if pane == Pane.PROJECTS:
            app.projects.open()

    def show(self) -> None:
        self.visible = True
        app = self.resident
        app.refresh()
        if self.pane == Pane.AUDIO:
            app.sound.inspect()
        if self.pane == Pane.PROJECTS:
            app.projects.rescan_projects()
        elif self.pane in (Pane.HOME, Pane.HELP):
            app.projects.read_projects()

    def back(self, page: Page) -> None:
        self.resident.voice = page
        self.select(Pane.HOME)

    def dismiss(self) -> None:
        self.visible = False
        self.buttons.clear()
        self.resident.sound.stop()
        self.resident.accounts.dismiss()
        self.phone.dismiss()
        if self.pane == Pane.HELP:
            self.pane = Pane.HOME

    def relaunch(self) -> None:
        self.restart = True

    def link(self, pane: Pane, note: str) -> Button:
        return Button(("open-pane", pane), NAMES[pane], partial(self.select, pane), note)

    def help(self) -> Panel:
        app = self.resident
        f = app.access
        projects = app.projects.projects
        actions = []
        if not app.library.ready:
            actions.append(self.link(Pane.DOWNLOADS, app.library.status))
        if not app.accounts.ready:
            actions.append(self.link(Pane.ACCOUNT, "Connect Claude for voice"))
        if not f.microphone:
            actions.append(self.link(Pane.AUDIO, "Allow the microphone"))
        if not f.keyboard:
            actions.append(self.link(Pane.KEY, "Enable talking from other apps"))
        if not projects.example:
            actions.append(self.link(Pane.PROJECTS, "See how to open a connected project"))
        text = ["Talk to Claude Code and Codex Desktop from any app. Ask “Which Codex chats are open?” to hear just those chats."]
        if not app.controller.voice.active:
            text.append("Choose any starting point below. You can keep setting things up during downloads. "
                        "Open Home to start voice when you’re ready.")
        text.append(f"Once voice is ready, press ⌘Q to close Settings. Hands stays in the menu bar. "
                    f"In your usual app, hold {app.controller.side} Shift. When 🎙 appears in the menu bar, ask "
                    "“Which sessions are open?” Release Shift to hear the answer.")
        if name := projects.example:
            text.append(f"Try “Ask {name} how to run the tests. Don’t run them.” Listen for the destination "
                        "and draft. Say “Just the unit tests.” Hear the correction, then say “Discard it” "
                        f"or “Send it.” After sending, ask “What did {name} say?”")
        elif app.projects.failed:
            text.append(projects.detail)
        elif projects.names:
            text.append(f"{projects.names[0]} is visible. Check Claude Code for when it can receive a draft.")
        else:
            text.append("No sessions open? Open a chat in Codex Desktop, or run claude in your usual terminal "
                        "after connecting Claude Code. If you kept an existing command, use the command shown "
                        "in Claude Code settings. Home shows the session when it joins.")
        return Panel("How to use Hands", "\n\n".join(text), (
            self.link(Pane.HOME, "Leave help and see what’s ready"), *actions,
        ))


    def home(self) -> Panel:
        app = self.resident
        f = app.access
        projects = app.projects
        actions = (
            self.link(Pane.ACCOUNT, app.accounts.summary),
            self.link(Pane.DOWNLOADS, app.library.status),
            self.link(Pane.AUDIO, "Microphone allowed" if f.microphone else "Allow the microphone to speak"),
            self.link(Pane.KEY, f.issue or ("Input Monitoring allowed" if f.keyboard else "Enable talking from other apps")),
            self.link(Pane.PROJECTS, "Couldn’t check projects" if projects.failed else projects.projects.summary),
        )
        if app.ready and not app.controller.voice.active:
            actions = (Button("start-voice", "Start voice", app.start), *actions)
        if app.controller.voice.active and (not f.microphone or not f.keyboard):
            missing = "Audio" if not f.microphone else "Talk key"
            return Panel("Access needed", f"Open {missing} to restore access.", actions)
        if app.voice:
            return Panel(app.voice.title, app.voice.detail, actions)
        return Panel("Hands", "Choose what to set up. You can close Settings at any time.", actions)

    def panel(self) -> Panel:
        app = self.resident
        access = app.access
        match self.pane:
            case Pane.HOME:
                return self.home()
            case Pane.HELP:
                return self.help()
            case Pane.ACCOUNT:
                return app.accounts.panel()
            case Pane.DOWNLOADS:
                return app.library.panel(app.controller.voice.active)
            case Pane.AUDIO:
                return app.sound.panel(access.panel(access.input, self.relaunch), access.microphone,
                                       app.library.files, app.controller.voice.active,
                                       self.link(Pane.DOWNLOADS, "Install speech and additional voices"))
            case Pane.KEY:
                return access.panel(access.key, self.relaunch)
            case Pane.PROJECTS:
                return app.projects.panel()
            case Pane.PHONE:
                return self.phone.panel(self.link(Pane.HOME, "Check voice settings"))

    def visit(self, command: int, value: str = "") -> Panel:
        app = self.resident
        if command == Action.OPEN:
            root = app.controller.signed.home.root
            # [LAW:single-enforcer] Only the menu owner offers help. 739 left a setup marker on existing Macs.
            try:
                (root / "help-offered").touch(exist_ok=False)
            except FileExistsError:
                pass
            else:
                if self.pane == Pane.HOME and not (root / "setup-speech").exists() and not app.accounts.installed:
                    self.select(Pane.HELP)
            app.open()
        elif command == Action.SHOW:
            self.show()
        elif command == Action.HELP:
            self.select(Pane.HELP)
        elif command == Action.TERMINAL:
            self.select(Pane.PROJECTS)
        elif command == Action.PHONE:
            self.select(Pane.PHONE)
            self.phone.connect()
        elif command == Action.POLL:
            if self.visible and self.pane == Pane.AUDIO and app.controller.voice.active:
                # Voice and phone commands can also change the preference.
                app.sound.refresh()
            if (state := app.poll()) is not None:
                self.phone.observe(state)
        elif command == Action.SAVE_KEY and self.pane == Pane.ACCOUNT:
            app.accounts.save(value)
        elif command in Pane:
            self.select(Pane(command))
        elif command == Action.CHOOSE and (picked := self.buttons.get(value)) is not None:
            picked.run()
        app.menu()
        panel = self.panel()
        # [LAW:single-enforcer] Only actions still present on the published pane retain their identifiers.
        previous = (
            {button.intent: token for token, button in self.buttons.items()} if self._published_pane == self.pane else {}
        )
        self.buttons = {
            previous.pop(button.intent, None) or str(next(self._button_ids)): button for button in panel.buttons
        }
        self._published_pane = self.pane
        return panel
