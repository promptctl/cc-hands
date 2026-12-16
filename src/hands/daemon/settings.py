"""The installed Mac's persistent preferences. Only the AppKit callback consumes completed work."""

from collections.abc import Callable
from concurrent.futures import Executor, Future
from dataclasses import dataclass
from functools import partial

from hands.brain import apikey, configdir, process
from hands.daemon import audiosetup, cli, diagnostics, identity, soundsettings, speech
from hands.daemon.downloads import State, Transfer, extra, inventory
from hands.sessions import wide
from hands.sessions.child import Children, Probes
from hands.daemon.application import Action, Application, Menu
from hands.daemon.connectphone import Code
from hands.daemon.guidance import Page
from hands.daemon.panels import FIRST_BUTTON, NAMES, Button, Pane, Panel
from hands.sessions.payload import Rejected
from hands.voice import talkkey
from hands.voice.voicechoice import spoken


@dataclass(frozen=True)
class Facts:
    claude: bool
    remaining: int | None
    mic: audiosetup.Authorization
    keyboard: bool
    commands: bool

    @property
    def microphone(self) -> bool:
        return self.mic == audiosetup.Authorization.AUTHORIZED

    @property
    def can_start(self) -> bool:
        return self.claude and self.remaining == 0 and self.microphone and self.keyboard


def facts(app: Application, remaining: int | None) -> Facts:
    signed = app.signed
    home = signed.home
    access = app.audio.access
    return Facts(
        signed.release.claude(home.brain).is_file(),
        remaining,
        access.microphone(),
        access.keyboard(),
        (home.commands / "hands").is_file(),
    )


class Settings:
    def __init__(
        self, app: Application, downloads: speech.Setup, worker: Executor,
        auth: Callable[[Probes], Children] | None = None,
        audio: soundsettings.AudioIO | None = None,
    ) -> None:
        self.auth: Callable[[Probes], Children] = auth or (
            lambda scope: cli.spawned_children(app.signed.clock, lambda _: None, probes=scope)
        )
        self.app = app
        self.sound = soundsettings.Controls(app.signed.home, app.signed.clock,
                                            audio or soundsettings.installed(app.signed.home, app.signed.clock), worker)
        self.downloads = downloads
        self.worker = worker
        self.projects = diagnostics.ProjectList((), "No connected projects open")
        self.scanning: Future[diagnostics.ProjectList] | None = None
        self.rescan = False
        self.reported: int | None = None
        self.history_gap = False
        self.show_components = False
        self.pane = Pane.HOME
        self.files = inventory(downloads)
        self.facts = facts(app, None if self.files.problem else self.files.remaining)
        self.transfer: Transfer | None = None
        self.extras = False
        self.requested: set[Pane] = set()
        self.restart = False
        self.key_issue = ""
        try:
            self.side = talkkey.side(app.signed.home.root)
        except (OSError, ValueError):
            self.side = talkkey.Side.RIGHT
            self.key_issue = "Can’t read the saved talk key. Choose a side to restore it."
        self.start_when_ready = False
        self.voice: Page | None = None
        self.pages: dict[Pane, Page] = {}
        self.jobs: dict[Pane, Future[Page]] = {}
        self.buttons: tuple[Button, ...] = ()
        self.login: Probes | None = None
        self.signing_in: process.Method | None = None
        self.attempt: identity.Login | None = None
        self.retry_login = False
        self.account: identity.Identity | None = None
        self.account_error = ""
        self.key_form = False
        self.key_error = ""
        self.has_key = self.key_selected()

    def key_selected(self) -> bool | None:
        try:
            return apikey.selected(self.app.signed.home.brain)
        except (OSError, Rejected):
            return None

    def select(self, pane: Pane) -> None:
        if self.pane == Pane.AUDIO:
            self.sound.stop()
            self.sound.pick("")
        if pane == Pane.AUDIO:
            self.sound.inspect()
        if self.pane == Pane.PHONE:
            self.hide_phone()
        if pane in (Pane.HOME, Pane.HELP, Pane.PROJECTS):
            self.read_projects()
        if pane == Pane.PROJECTS:
            self.work(pane, self.app.connection)
        self.key_form = False
        self.pane = pane

    def link(self, pane: Pane, note: str) -> Button:
        return Button(NAMES[pane], partial(self.select, pane), note)

    def work(self, pane: Pane, operation: Callable[[], Page]) -> None:
        # [LAW:no-ambient-temporal-coupling] Navigation has no bearing on where a result lands.
        if pane not in self.jobs:
            self.jobs[pane] = self.worker.submit(operation)

    def collect(self) -> None:
        self.sound.collect()
        if self.scanning and self.scanning.done():
            scan, self.scanning = self.scanning, None
            try:
                self.projects = scan.result()
            except OSError:
                self.projects = diagnostics.ProjectList((), "Couldn’t check open projects.")
            if self.rescan:
                self.read_projects()
        for pane, job in tuple(self.jobs.items()):
            if job.done():
                del self.jobs[pane]
                try:
                    self.pages[pane] = job.result()
                except Exception as error:
                    self.pages[pane] = Page(f"Couldn’t finish in {NAMES[pane]}", str(error), "")
                self.refresh()
                if pane == Pane.DOWNLOADS and self.transfer:
                    self.transfer = None
                if pane == Pane.ACCOUNT:
                    result = self.pages.pop(pane)
                    changing = self.login is not None
                    self.login = None
                    self.attempt = None
                    if self.retry_login and self.signing_in:
                        self.retry_login = False
                        self.browser(self.signing_in)
                        continue
                    self.signing_in = None
                    if isinstance(result, identity.Identity):
                        self.account = result
                        self.account_error = ""
                    else:
                        if changing:
                            self.account = None
                        self.account_error = result.detail or result.title
                    if self.account_error or not self.account or not self.account.user:
                        self.start_when_ready = False
        # [LAW:no-ambient-temporal-coupling] Account and speech can finish in either order.
        if self.start_when_ready and not self.start_pending():
            self.start()

    def refresh(self) -> None:
        self.files = inventory(self.downloads)
        self.facts = facts(self.app, None if self.files.problem else self.files.remaining)
        self.has_key = self.key_selected()

    def start_pending(self) -> bool:
        return self.transfer is not None or Pane.ACCOUNT in self.jobs or self.sound.choosing

    def start(self) -> None:
        self.refresh()
        self.start_when_ready = self.start_pending()
        if not self.start_when_ready and self.ready():
            self.voice = self.app.start()

    def ready(self) -> bool:
        return (self.facts.can_start and not isinstance(self.pages.get(Pane.DOWNLOADS), speech.DownloadOffer)
                and not self.key_issue and self.has_key is not None
                and self.account is not None and self.account.user is not None)

    def dismiss(self) -> None:
        self.sound.stop()
        if self.pane == Pane.HELP:
            self.pane = Pane.HOME
        if self.pane == Pane.PHONE:
            self.hide_phone()
        self.key_form = False

    def help(self) -> Panel:
        f = self.facts
        actions = []
        if self.files.problem:
            actions.append(self.link(Pane.DOWNLOADS, "Check speech files"))
        elif f.remaining:
            actions.append(self.link(Pane.DOWNLOADS, self.transfer.message if self.transfer else
                                     f"Review {speech.amount(f.remaining)} of local speech files"))
        if not self.account or not self.account.user:
            actions.append(self.link(Pane.ACCOUNT, "Connect Claude for voice"))
        if not f.microphone:
            actions.append(self.link(Pane.AUDIO, "Allow the microphone"))
        if not f.keyboard:
            actions.append(self.link(Pane.KEY, "Enable talking from other apps"))
        if not self.projects.example:
            actions.append(self.link(Pane.PROJECTS, "See how to open a connected project"))
        text = ["Hands lets you talk to Claude Code and direct work in your projects from any app."]
        if not self.app.voice.active:
            text.append("Choose any starting point below. You can keep setting things up during downloads. "
                        "Open Home to start voice when you’re ready.")
        text.append(f"Once voice is ready, press ⌘Q to close Settings. Hands stays in the menu bar. "
                    f"In your usual app, hold {self.side} Shift. When 🎙 appears in the menu bar, ask "
                    "“Which sessions are open?” Release Shift to hear the answer.")
        if name := self.projects.example:
            text.append(f"Try “Ask {name} how to run the tests. Don’t run them.” Listen for the destination "
                        "and draft. Say “Just the unit tests.” Hear the correction, then say “Discard it” "
                        f"or “Send it.” After sending, ask “What did {name} say?”")
        elif self.projects.names:
            text.append(f"{self.projects.names[0]} is visible. Check Claude Code for when it can receive a draft.")
        else:
            text.append("No sessions open? In your usual terminal, open a project folder and run claude "
                        "after connecting Claude Code. If you kept an existing command, use the command shown "
                        "in Claude Code settings. Home shows the session when it joins.")
        return Panel("How to use Hands", "\n\n".join(text), (
            self.link(Pane.HOME, "Leave help and see what’s ready"), *actions,
        ))

    def home(self) -> Panel:
        f = self.facts
        account = "Check sign-in" if f.claude else "Connect your Claude account"
        if self.account:
            account = self.account.title
        if self.has_key is None:
            account = "Check Claude settings"
        elif Pane.ACCOUNT in self.jobs:
            account = "Connecting…"
        speech_status = f"{speech.amount(f.remaining)} needed for speech" if f.remaining else "Speech files installed"
        if isinstance(self.pages.get(Pane.DOWNLOADS), speech.DownloadOffer):
            speech_status = "Repair speech files"
        actions = (
            self.link(Pane.ACCOUNT, account),
            self.link(Pane.DOWNLOADS, self.transfer.message if self.transfer else self.files.problem or speech_status),
            self.link(Pane.AUDIO, "Microphone allowed" if f.microphone else "Allow the microphone to speak"),
            self.link(Pane.KEY, self.key_issue or ("Input Monitoring allowed" if f.keyboard else "Enable talking from other apps")),
            self.link(Pane.PROJECTS, self.projects.summary if f.commands or self.projects.names else "Connect a project"),
        )
        if self.ready() and not self.app.voice.active:
            actions = (Button("Start voice", self.start), *actions)
        if self.app.voice.active and (not f.microphone or not f.keyboard):
            missing = "Audio" if not f.microphone else "Talk key"
            return Panel("Access needed", f"Open {missing} to restore access.", actions)
        if self.voice:
            return Panel(self.voice.title, self.voice.detail, actions)
        return Panel("Hands", "Choose what to set up. You can close Settings at any time.", actions)

    def page(self, pane: Pane, page: Page) -> Panel:
        def follow(operation: Callable[[], Page]) -> None:
            if isinstance(page, diagnostics.Inspection):
                self.phone_result(self.app.phone_page(page, self.app.voice.read(), operation))
            else:
                self.work(pane, operation)

        choices: list[Button] = []
        if page.advance:
            choices.append(Button(page.action, partial(follow, page.advance)))
        if page.alternative:
            label, run = page.alternative
            choices.append(Button(label, partial(follow, run)))
        return Panel(page.title, page.detail, tuple(choices), page.image if isinstance(page, Code) else None)

    def shutdown(self) -> bool:
        self.sound.stop()
        if self.transfer:
            self.transfer.set(State.CANCELLED)
        self.cancel_login()
        return self.app.quit()

    def cancel_login(self, *, again: bool = False) -> None:
        self.retry_login = again
        if self.attempt:
            self.attempt.cancelled.set()
        if self.login:
            self.login.close()

    def change_account(self, operation: Callable[[Children], identity.Identity]) -> None:
        if Pane.ACCOUNT in self.jobs:
            return
        self.start_when_ready |= self.app.voice.active
        scope = Probes()
        self.login = scope
        self.voice = None
        self.app.show(None)
        self.app.checks.cancel()
        _ = self.pages.pop(Pane.PHONE, None)

        def change() -> Page:
            if not self.app.voice.pause():
                raise OSError("Voice is still stopping. Try changing accounts again.")
            signed = self.app.signed
            with wide.unit("account.change", signed.record, wide.begun(signed.clock)):
                try:
                    current = operation(self.auth(scope))
                except Exception as error:
                    wide.fail(type(error).__name__)
                    raise
                wide.annotate(signed_in=current.user is not None)
                return current

        self.work(Pane.ACCOUNT, change)

    def browser(self, method: process.Method | None) -> None:
        if Pane.ACCOUNT in self.jobs:
            return
        self.signing_in = method
        attempt = identity.Login() if method else None
        self.attempt = attempt
        self.change_account(lambda children: identity.change(self.app.signed, children, method, attempt))

    def edit_key(self) -> None:
        self.key_form = True
        self.key_error = ""

    def key(self, value: apikey.Key | None) -> None:
        self.key_form = False
        self.change_account(lambda _: identity.use_key(self.app.signed, value))

    def refresh_account(self) -> None:
        self.refresh()
        if self.has_key is not None:
            self.work(Pane.ACCOUNT, partial(identity.status, self.app.signed))

    def account_panel(self) -> Panel:
        if self.has_key is None:
            path = self.app.signed.home.brain / configdir.SETTINGS
            return Panel("Can’t read Claude settings", f"Check the settings saved for Hands at {path}. "
                         "After correcting the file, refresh your account.",
                         (Button("Refresh account", self.refresh_account),))
        if self.key_form:
            return Panel("API key", self.key_error or "Paste your Anthropic API key. Saving it selects the key for Hands and "
                         "trusts the empty voice workspace. Your browser login stays available when you remove the key.",
                         (Button("Cancel", partial(self.select, Pane.ACCOUNT)),), key_field=True)
        if Pane.ACCOUNT in self.jobs:
            if self.attempt and self.signing_in:
                if self.attempt.cancelled.is_set():
                    return Panel("Cancelling sign-in", "You can keep using Settings.")
                if not self.attempt.browser.is_set():
                    return Panel("Preparing Claude Code", "Checking and downloading Claude Code for Hands before "
                                 "opening your browser.", (Button("Cancel", self.cancel_login),))
                destination = "Claude" if self.signing_in == "claudeai" else "Anthropic Console"
                return Panel(f"Connecting to {destination}", "Finish sign-in in your browser. You can continue using Settings.", (
                    Button("Open browser again", partial(self.cancel_login, again=True), "Restarts this sign-in"),
                    Button("Cancel", self.cancel_login),
                ))
            if self.login and not self.facts.claude:
                return Panel("Preparing Claude Code", "Downloading Claude Code for Hands before saving your key.")
            return Panel("Account", "Checking your Hands account…")
        who = self.account
        user = who.user if who else None
        text = ["Hands uses its own account. Your Claude Code login in the terminal stays the same."]
        if who and who.detail:
            text.insert(0, who.detail)
        if self.account_error:
            text.insert(0, self.account_error)
        if not self.facts.claude:
            text.append("Signing in downloads Claude Code for Hands from Anthropic.")
        if not self.has_key:
            text.append("Sign-in opens your browser and trusts only the empty workspace Hands uses for voice.")
        if self.app.voice.active:
            text.append("Changing accounts stops the current conversation and clears unsent drafts.")
        actions = [
            Button("Switch account" if user and user.method == "claude.ai" else "Sign in to Claude",
                   partial(self.browser, "claudeai"), "Claude plan"),
            Button("Switch Console account" if user and user.method == "api_key" else "Sign in to Console",
                   partial(self.browser, "console"), "Anthropic Console in your browser"),
        ]
        if self.has_key:
            actions = [Button("Replace API key…", self.edit_key),
                       Button("Remove API key", partial(self.key, None), "Return to browser sign-in")]
        else:
            actions.append(Button("API key…", self.edit_key, "Paste a key from Anthropic"))
        if not user and (self.has_key or self.facts.claude or self.app.signed.home.brain.exists()):
            actions.append(Button("Repair Claude Code", partial(self.change_account,
                                  lambda _: identity.restore(self.app.signed)), "Keep your saved login"))
        if user:
            if not self.has_key:
                actions.append(Button("Sign out", partial(self.browser, None)))
            if not self.app.voice.active:
                check = partial(identity.test_connection, self.app.signed, user)
                actions.append(Button("Test connection", partial(self.work, Pane.ACCOUNT, check), "Sends one short prompt"))
        if self.account_error:
            actions.append(Button("Refresh account", self.refresh_account))
        return Panel(who.title if who else "Account", "\n\n".join(text), tuple(actions))

    def download(self, consent: int) -> None:
        self.transfer = Transfer()
        self.work(Pane.DOWNLOADS, partial(self.transfer.download, self.downloads, consent))

    def show_extras(self) -> None:
        self.extras = not self.extras

    def download_panel(self) -> Panel:
        if self.files.problem:
            return Panel("Can’t read speech files", self.files.problem, (Button("Check again", self.refresh),))
        transfer = self.transfer
        if transfer:
            paused = transfer.state == State.PAUSED
            return Panel("Paused" if paused else "Installing speech", transfer.message, (
                Button("Resume" if paused else "Pause", partial(transfer.set, State.RUNNING if paused else State.PAUSED)),
                Button("Cancel download", partial(transfer.set, State.CANCELLED)),
            ))
        if Pane.DOWNLOADS in self.jobs:
            return Panel("Additional voices", "Updating the selected voice…")
        summary = self.pages.get(Pane.DOWNLOADS)
        note = f"{summary.title} · {summary.detail}\n\n" if summary else ""
        if self.extras:
            voices = tuple(
                Button(("Remove " if kept else "Install ") + spoken(name),
                       partial(self.work, Pane.DOWNLOADS, partial(extra, self.downloads, name, kept)),
                       speech.amount(file.size)) for name, file, kept in self.files.extras
            )
            return Panel("Additional voices", note + "Optional · Select your speaking voice in Audio.",
                         (Button("Speech downloads", self.show_extras), *voices))
        remaining = self.files.remaining
        space = self.downloads.free()
        total = f"{speech.amount(self.files.installed)} installed · {speech.amount(space)} free"
        buttons = [Button("Additional voices…", self.show_extras)]
        if isinstance(summary, speech.DownloadOffer):
            buttons.insert(0, Button(f"Repair · {speech.amount(summary.required)}", partial(self.download, summary.required)))
        elif remaining:
            buttons.insert(0, Button(f"Download {speech.amount(remaining)}", partial(self.download, remaining)))
        elif not self.app.voice.active:
            buttons.insert(0, Button("Check and repair", partial(self.download, 0)))
        return Panel("Speech for this Mac", note + total + "\n\n" + self.files.details, tuple(buttons))

    def request(self, pane: Pane) -> None:
        self.requested.add(pane)
        access = self.app.audio.access
        if pane == Pane.AUDIO:
            access.request_microphone()
        else:
            access.request_keyboard()
        self.refresh()

    def open_privacy(self, pane: Pane) -> None:
        section = audiosetup.Pane.MICROPHONE if pane == Pane.AUDIO else audiosetup.Pane.KEY
        self.work(pane, partial(self.app.audio.settings, section))

    def relaunch(self) -> None:
        self.restart = True

    def choose_side(self, next_side: talkkey.Side) -> None:
        running = self.app.voice.active
        if running and not self.app.voice.pause():
            self.key_issue = "Voice is still stopping. Try again in a moment."
            return
        if running:
            self.voice = None
            self.app.show(None)
        try:
            talkkey.select(self.app.signed.home.root, next_side)
        except OSError as error:
            self.key_issue = f"Couldn’t save the talk key. {error}"
            return
        self.key_issue = ""
        self.side = next_side
        if running:
            self.start()

    def permission(self, pane: Pane) -> Panel:
        mic = pane == Pane.AUDIO
        name = "Microphone" if mic else "Input Monitoring"
        granted = self.facts.microphone if mic else self.facts.keyboard
        detail = "Hands uses your microphone to hear spoken requests." if mic else (
            f"Input Monitoring lets Hands recognize {self.side} Shift while you’re in another app. "
            "Hands checks for other keys to distinguish holding the key from typing."
        )
        actions: list[Button] = []
        if granted:
            self.requested.discard(pane)
            _ = self.pages.pop(pane, None)
            if not mic:
                detail += (f"\n\nHold {self.side} Shift to talk and release to send. Triple-tap {self.side} Shift "
                           f"for conversation or {self.side} Command for the wake word.")
        else:
            detail += (f"\n\nSystem Settings → Privacy & Security → {name}. Enable Hands. "
                       "If it’s missing, click + and choose Hands in Applications." if not mic else
                       f"\n\nSystem Settings → Privacy & Security → {name}. Enable Hands.")
            if pane not in self.requested and (not mic or self.facts.mic == audiosetup.Authorization.UNDETERMINED):
                actions.append(Button(f"Request {name}", partial(self.request, pane)))
            actions.append(Button("Open System Settings", partial(self.open_privacy, pane)))
            if pane in self.requested or pane in self.pages or (mic and self.facts.mic == audiosetup.Authorization.DENIED):
                detail += "\n\nIf Hands is already enabled, restart Hands so macOS can apply the change."
                actions.append(Button("Restart Hands", self.relaunch, "Stops voice and returns here"))
            if pane in self.pages:
                detail += f"\n\n{self.pages[pane].title}"
        if not mic and self.key_issue:
            detail = self.key_issue + "\n\n" + detail
            actions.extend(Button(f"Use {side} keys", partial(self.choose_side, side)) for side in talkkey.Side)
        elif not mic:
            other = talkkey.Side.LEFT if self.side == talkkey.Side.RIGHT else talkkey.Side.RIGHT
            actions.append(Button(f"Use {other} keys", partial(self.choose_side, other),
                                  "Restarts voice and clears drafts" if self.app.voice.active else "Shift and Command"))
        return Panel(f"{name} · " + ("Allowed" if granted else "No access"), detail, tuple(actions))

    def read_projects(self) -> None:
        signed = self.app.signed
        self.rescan = self.scanning is not None
        if not self.rescan:
            self.scanning = self.worker.submit(diagnostics.project_list, signed.home, signed.parties.processes,
                                                signed.parties.inspect_prompt, history_gap=self.history_gap)

    def toggle_components(self) -> None:
        self.show_components = not self.show_components

    def project_panel(self) -> Panel:
        page = self.pages.get(Pane.PROJECTS)
        if Pane.PROJECTS in self.jobs or not page:
            current = Panel("Claude Code", "Checking the connection in your usual shell…")
        else:
            current = self.page(Pane.PROJECTS, page)
        text = [self.projects.detail, current.detail]
        buttons = [*current.buttons, Button("Refresh projects", self.read_projects),
                   Button("Hide details" if self.show_components else "What’s included?", self.toggle_components)]
        if self.show_components:
            text.append(self.projects.recent)
            status = "Installed for Hands" if self.facts.commands else "Available with Hands"
            text.append(f"{status} · The Hands command shows recent conversations with recall.\n"
                        "Fritter comes with Hands. It lets Hands type a draft you’ve confirmed.\n"
                        "The Claude Code plugin tells Hands which projects are open and when they need you.")
        return Panel(current.title, "\n\n".join(text), tuple(buttons))

    def panel(self) -> Panel:
        pane = self.pane
        if pane == Pane.HOME:
            return self.home()
        if pane == Pane.HELP:
            return self.help()
        if pane == Pane.ACCOUNT:
            return self.account_panel()
        if pane == Pane.DOWNLOADS:
            return self.download_panel()
        if pane == Pane.AUDIO:
            return self.sound.panel(self.permission(pane), self.facts.microphone, self.files, self.app.voice.active,
                                    self.link(Pane.DOWNLOADS, "Install speech and additional voices"))
        if pane == Pane.KEY:
            return self.permission(pane)
        if pane == Pane.PROJECTS:
            return self.project_panel()
        if pane in self.jobs:
            return Panel(NAMES[pane], "Working… You can keep using Settings.")
        if pane in self.pages:
            return self.page(pane, self.pages[pane])
        if pane == Pane.PHONE:
            if not self.app.voice.active:
                return Panel("Phone", "Start voice on this Mac to connect a phone.",
                             (self.link(Pane.HOME, "Check voice settings"),))
            return Panel("Phone", "Use your phone to talk while Hands is running.", (
                Button("Connect phone", self.connect),
            ))
        raise ValueError(f"Unknown pane {pane}")

    def hide_phone(self) -> None:
        self.app.checks.cancel()
        _ = self.pages.pop(Pane.PHONE, None)

    def phone_result(self, result: Page) -> None:
        if isinstance(result, diagnostics.Inspection):
            self.pages[Pane.PHONE] = result
        else:
            self.voice = result
            self.select(Pane.HOME)

    def connect(self) -> None:
        self.select(Pane.PHONE)
        if self.app.voice.active:
            self.phone_result(self.app.connect_phone())

    def visit(self, command: int, value: str = "") -> Panel:
        if command == Action.OPEN:
            root = self.app.signed.home.root
            # [LAW:single-enforcer] Only the menu owner offers help. CLI probes and reopening the window never consume it.
            try:
                (root / "help-offered").touch(exist_ok=False)
            except FileExistsError:
                pass
            else:
                if self.pane == Pane.HOME and not (root / "setup-speech").exists() and not self.facts.claude:
                    self.select(Pane.HELP)
            if self.facts.claude and self.has_key is not None:
                self.start_when_ready = True
                self.work(Pane.ACCOUNT, partial(identity.status, self.app.signed))
        elif command == Action.SHOW:
            if self.pane in (Pane.HOME, Pane.HELP, Pane.PROJECTS):
                self.read_projects()
            if self.pane == Pane.AUDIO:
                self.sound.inspect()
            self.refresh()
        elif command == Action.HELP:
            self.refresh()
            self.select(Pane.HELP)
        elif command == Action.TERMINAL:
            self.select(Pane.PROJECTS)
        elif command == Action.PHONE:
            self.connect()
        elif command == Action.POLL:
            self.collect()
            if Pane.AUDIO in self.requested and self.facts.mic == audiosetup.Authorization.UNDETERMINED:
                if self.app.audio.access.microphone() != self.facts.mic:
                    self.refresh()
            if self.app.voice.active and self.login is None:
                state = self.app.voice.read()
                self.voice = self.app.display(state)
                phone = self.pages.get(Pane.PHONE)
                if isinstance(phone, diagnostics.Inspection):
                    self.phone_result(self.app.phone_page(phone, state))
                if self.app.available(state):
                    total = state.verdict.status.live_sessions
                    if (total != self.reported or self.history_gap != state.history_gap) and self.scanning is None:
                        self.history_gap = state.history_gap
                        self.reported = total
                        self.read_projects()
        elif command == Action.SAVE_KEY and self.pane == Pane.ACCOUNT and self.key_form:
            try:
                key = apikey.parse(value)
            except ValueError as error:
                self.key_error = str(error)
            else:
                self.key(key)
        elif command in Pane:
            self.refresh()
            self.select(Pane(command))
        elif FIRST_BUTTON <= command < FIRST_BUTTON + len(self.buttons):
            self.buttons[command - FIRST_BUTTON].run()
        if not self.app.voice.active and not self.voice:
            self.app.show(Menu("✋", "Open Settings to start voice") if self.ready() else
                          Menu("✋ •", "Open Settings to see what voice needs"))
        panel = self.panel()
        self.buttons = panel.buttons
        return panel
