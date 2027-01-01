"""Account actions and their effect on the credential used by voice."""

from collections.abc import Callable
from concurrent.futures import Executor
from dataclasses import dataclass, field, replace
from functools import partial

from hands.brain import apikey, configdir, process
from hands.daemon import backend, cli, identity
from hands.daemon.application import Application
from hands.daemon.operations import Cancellation, Failure, Operation
from hands.daemon.panels import Button, Panel
from hands.sessions import wide
from hands.sessions.child import Children, Probes
from hands.sessions.payload import Rejected
from hands.voice.backends import Account


@dataclass
class Editing:
    error: str = ""
    intent: object = field(default_factory=object, init=False, repr=False, compare=False)


@dataclass
class Testing:
    stop: Cancellation = field(default_factory=Cancellation)


@dataclass
class Change:
    login: identity.Login = field(default_factory=identity.Login)
    probes: Probes = field(default_factory=Probes)

    def cancel(self) -> None:
        self.login.stop.stop()
        self.probes.close()


@dataclass
class Browser(Change):
    method: process.Method = field(kw_only=True)
    reopen: bool = False
    intent: object = field(default_factory=object, init=False, repr=False, compare=False)


class Accounts:
    def __init__(self, app: Application, worker: Executor, changing: Callable[[], None],
                 auth: Callable[[Probes], Children] | None) -> None:
        self.app = app
        self.setup = app.signed
        self.changing = changing
        self.auth: Callable[[Probes], Children] = auth or (
            lambda scope: cli.spawned_children(app.signed.clock, lambda _: None, probes=scope)
        )
        self.work = Operation[identity.Identity | identity.Refused](worker)
        self.phase: Testing | Change | Editing | None = None
        self.current: identity.Identity | None = None
        self.notice = ""
        self.installed = False
        self.configured = False
        self.has_key: bool | None = None
        self.refresh()

    def refresh(self) -> None:
        if self.work.busy:
            return
        brain = self.setup.home.brain
        self.configured = brain.exists()
        self.installed = self.setup.release.claude(brain).is_file()
        try:
            self.has_key = apikey.selected(brain)
            if self.current and self.current.user:
                backend.check_selection(brain, self.current.user)
        except (OSError, Rejected):
            self.has_key = None
            self.current = None
        except process.NotLoggedIn as error:
            self.current = identity.Identity("Check sign-in", str(error), user=None)

    @property
    def ready(self) -> bool:
        return bool(self.installed and self.has_key is not None and self.current and self.current.user
                    and not self.work.busy)

    @property
    def summary(self) -> str:
        if self.work.busy:
            return "Connecting…"
        if self.has_key is None:
            return "Check Claude settings"
        if self.current:
            return self.current.title
        return "Check sign-in" if self.installed else "Connect your Claude account"

    def expired(self) -> None:
        self.notice = ""
        self.current = identity.Identity("Check sign-in", "Sign in again or switch accounts.", user=None)

    def collect(self) -> None:
        result = self.work.take()
        if result is None:
            return
        phase, self.phase = self.phase, None
        self.notice = ""
        match result:
            case identity.Identity():
                self.current = result
            case Failure(message) if isinstance(phase, Change):
                # After an interrupted write and a failed re-read the stored identity is unknown.
                self.current = identity.Identity("Check sign-in", message, user=None)
            case identity.Refused(message) | Failure(message):
                self.notice = message
        self.refresh()
        if isinstance(phase, Browser) and phase.reopen:
            self.browser(phase.method)

    def close(self) -> None:
        if isinstance(self.phase, Change):
            self.phase.cancel()
        elif isinstance(self.phase, Testing):
            self.phase.stop.stop()

    def dismiss(self) -> None:
        if isinstance(self.phase, Editing):
            self.phase = None
        elif isinstance(self.phase, Testing):
            self.phase.stop.stop()

    def inspect(self) -> None:
        self.refresh()
        if self.has_key is not None and not self.phase and not self.work.busy:
            self.work.begin(partial(identity.status, self.setup))

    def test(self, user: Account) -> None:
        phase = Testing()
        self.work.begin(partial(identity.check_connection, self.setup, user, phase.stop))
        self.phase = phase

    def change(self, phase: Change, action: Callable[[], identity.Identity]) -> None:
        if self.work.busy:
            raise RuntimeError("Finish the current account change first.")
        setup = self.setup

        def apply() -> identity.Identity | identity.Refused:
            with wide.unit("account.change", setup.record, wide.begun(setup.clock)):
                if not self.app.voice.pause():
                    wide.annotate(result="stopping")
                    return identity.Refused("Voice is still stopping. Try changing accounts again.")
                with setup.access.hold() as owner:
                    if owner:
                        wide.annotate(result="busy")
                        return identity.Refused("Hands is busy. Finish the other account change and try again.")
                    try:
                        result = action()
                    except Exception as error:
                        wide.fail(type(error).__name__)
                        # [LAW:one-source-of-truth] A failed write may leave the old login usable.
                        saved = identity.status(setup)
                        return replace(saved, detail=f"{error}\n{saved.detail}".strip())
                    wide.annotate(signed_in=result.user is not None)
                    return result

        self.changing()
        self.work.begin(apply)
        self.phase = phase

    def browser(self, method: process.Method | None) -> None:
        phase = Browser(method=method) if method else Change()
        self.change(phase, lambda: identity.change(self.setup, self.auth(phase.probes), method, phase.login))

    def reopen(self) -> None:
        if isinstance(self.phase, Browser):
            self.phase.reopen = True
            self.phase.cancel()

    def edit_key(self) -> None:
        if not self.work.busy and self.phase is None:
            self.phase = Editing()

    def save(self, text: str) -> None:
        if isinstance(self.phase, Editing):
            try:
                key = apikey.parse(text)
            except ValueError as error:
                self.phase.error = str(error)
            else:
                self.key(key)

    def key(self, value: apikey.Key | None) -> None:
        phase = Change()
        self.change(phase, partial(identity.use_key, self.setup, value, phase.login.stop))

    def repair(self) -> None:
        phase = Change()
        self.change(phase, partial(identity.restore, self.setup, phase.login.stop))

    def panel(self) -> Panel:
        phase = self.phase
        if isinstance(phase, Browser):
            if phase.login.stop.stopped:
                return Panel("Cancelling sign-in", "You can keep using Settings.")
            cancel = Button(("cancel-browser", phase.intent), "Cancel", phase.cancel)
            if not phase.login.browser.is_set():
                return Panel("Preparing Claude Code", "Checking and downloading Claude Code for Hands before "
                             "opening your browser.", (cancel,))
            destination = "Claude" if phase.method == "claudeai" else "Anthropic Console"
            return Panel(f"Connecting to {destination}", "Finish sign-in in your browser. You can continue using Settings.", (
                Button(("reopen-browser", phase.intent), "Open browser again", self.reopen, "Restarts this sign-in"), cancel,
            ))
        if self.work.busy:
            if isinstance(phase, Change) and not self.installed:
                return Panel("Preparing Claude Code", "Downloading Claude Code for Hands.")
            return Panel("Account", "Checking your Hands account…")
        if self.has_key is None:
            path = self.setup.home.brain / configdir.SETTINGS
            return Panel("Can’t read Claude settings", f"Check the settings saved for Hands at {path}. "
                         "After correcting the file, refresh your account.",
                         (Button("refresh-account", "Refresh account", self.inspect),))
        if isinstance(phase, Editing):
            return Panel("API key", phase.error or "Paste your Anthropic API key. Saving it selects the key for Hands and "
                         "trusts the empty voice workspace. Your browser login stays available when you remove the key.",
                         (Button(("cancel-edit", phase.intent), "Cancel", self.dismiss),), key_field=True)
        who = self.current
        user = who.user if who else None
        text = ["Hands uses its own account. Your Claude Code login in the terminal stays the same."]
        if self.notice:
            text.insert(0, self.notice)
        elif who and who.detail:
            text.insert(0, who.detail)
        if not self.installed:
            text.append("Signing in downloads Claude Code for Hands from Anthropic.")
        if not self.has_key:
            text.append("Sign-in opens your browser and trusts only the empty workspace Hands uses for voice.")
        running = self.app.voice.active
        if running:
            text.append("Changing accounts stops the current conversation and clears unsent drafts.")
        actions = [
            Button(("browser", "claudeai", running),
                   "Switch account" if user and user.method == "claude.ai" else "Sign in to Claude",
                   partial(self.browser, "claudeai"), "Claude plan"),
            Button(("browser", "console", running),
                   "Switch Console account" if user and user.method == "api_key" else "Sign in to Console",
                   partial(self.browser, "console"), "Anthropic Console in your browser"),
        ]
        if self.has_key:
            actions = [Button(("edit-key", True), "Replace API key…", self.edit_key),
                       Button(("remove-key", running), "Remove API key", partial(self.key, None), "Return to browser sign-in")]
        else:
            actions.append(Button(("edit-key", False), "API key…", self.edit_key, "Paste a key from Anthropic"))
        if not user and self.configured:
            actions.append(Button(("repair-claude", running), "Repair Claude Code", self.repair, "Keep your saved login"))
        if user:
            if not self.has_key:
                actions.append(Button(("sign-out", user, running), "Sign out", partial(self.browser, None)))
            if not running:
                actions.append(Button(("test-account", user), "Test connection", partial(self.test, user), "Sends one short prompt"))
        if self.installed and not running:
            actions.append(Button("refresh-account", "Refresh account", self.inspect))
        return Panel(who.title if who else "Account", "\n\n".join(text), tuple(actions))
