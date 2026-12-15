"""Hands.app's own Claude login. An open guide holds no lock between actions."""

import asyncio
import shlex
import signal
from collections.abc import Callable, Coroutine, Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from hands.brain import configdir, pinned, process
from hands.brain.check import Result, check
from hands.brain.pinned import install
from hands.clock import Clock, dashed
from hands.core.session import Runnable
from hands.core.wire import Direct
from hands.daemon import cli, config
from hands.daemon.guidance import Page
from hands.sessions import heartbeat, wide
from hands.sessions.child import Children, Ran
from hands.sessions.files import replace_whole
from hands.sessions.home import Home
from hands.sessions.payload import Rejected
from hands.sessions.waitstatus import Exited
from hands.voice.backends import Account

BILLING: dict[process.Method, str] = {"claudeai": "Claude plan", "console": "Anthropic Console (API billing)"}


@dataclass(frozen=True)
class SignIn:
    method: process.Method
    renew: bool = False


@dataclass(frozen=True)
class Verify:
    account: Account
    model: str


@dataclass(frozen=True)
class ChangeBilling:
    previous: process.Method
    account: Account | None


@dataclass(frozen=True)
class StopVoice:
    pid: int
    started: datetime


@dataclass(frozen=True)
class ResumeLogin:
    """The expired voice session is shutting down."""


type Action = SignIn | Verify | ChangeBilling | StopVoice | ResumeLogin | None
type Prove = Callable[[Path, Account, str], Result]


@dataclass(frozen=True)
class Setup:
    home: Home
    environment: Mapping[str, str]
    app: Path
    parties: cli.Parties
    clock: Clock
    record: Callable[[wide.WideEvent], None]
    release: pinned.Pin
    source: pinned.Source
    prove: Prove
    proceed: Callable[[], Page] | None = None

    @property
    def children(self) -> Children:
        # The guide records outcomes only. Neither login output nor the proxy credential belongs in a child event.
        return self.parties.children_on(self.clock, lambda _: None)

    def introduction(self) -> Page:
        return Page(
            "Connect your Claude account",
            "Hands keeps its own copy of Claude Code so your voice conversations stay separate from Terminal. "
            "Download and verify that copy from Anthropic and check whether Hands is signed in.",
            "Set up Claude for Hands",
            self.page,
        )

    def resume(self, first: Callable[[], Page], voice_check: Callable[[], Page] | None = None) -> Page:
        """The checkpoint only routes to local work. It grants no access and proves no current readiness."""
        if busy := self.active():
            return busy
        if self.proceed and self.checkpoint.is_file() and not self.checkpoint.is_symlink():
            if voice_check and self.checkpoint.read_bytes() == b"voice":
                return voice_check()
            return self.proceed()
        return first()

    @property
    def checkpoint(self) -> Path:
        return self.home.root / "setup-speech"

    def active(self) -> Page | None:
        """Opening the app during a run goes straight to its status. Do no work on its account."""
        with cli.during_setup(self.clock, self.home, self.record) as owner:
            return self.busy(owner, None) if owner else None

    def busy(self, owner: cli.Running, action: Action) -> Page:
        match heartbeat.look(self.parties.processes, self.home.status, self.clock.wall()):
            case heartbeat.Up(status=heartbeat.Status(pid=pid, writer=heartbeat.Run() as run, started_at=start)) if (
                pid == owner.pid and self.home.application_marker.is_file()
            ):
                if heartbeat.LOGIN_EXPIRED.kind not in {item.kind for item in run.degraded}:
                    return Page(
                        "Voice is running",
                        "Hands is using this account. You can close setup.",
                        "Check again",
                        self.page,
                    )
                stop = StopVoice(pid, start)
                if isinstance(action, ResumeLogin):
                    return Page(
                        "Voice is stopping", "Give Hands a moment to finish.", "Check again", lambda: self.page(action)
                    )
                if action == stop:
                    # Both identity and the expired state were checked again under the original home lock.
                    self.checkpoint.unlink(missing_ok=True)
                    sent = self.parties.processes.signal(pid, signal.SIGTERM)
                    wide.annotate(stop_sent=sent)
                    return Page(
                        "Waiting for voice to stop",
                        "Continue when voice has stopped. Your last request won’t be repeated.",
                        "Continue",
                        lambda: self.page(ResumeLogin()),
                    )
                return Page(
                    "Your Claude sign-in expired",
                    "Stop voice to sign in again. Your project sessions will stay open. Hands won’t repeat the last request.",
                    "Stop voice to sign in",
                    lambda: self.page(stop),
                )
            case _:
                return Page(
                    "Hands is still busy",
                    "If the sign-in window is open, finish Claude Code’s questions and close that window. "
                    "If voice is starting or stopping, give it a moment.",
                    "Check again",
                    self.page,
                )

    def page(self, action: Action = None) -> Page:
        with wide.unit("setup.account", self.record, wide.begun(self.clock)):
            wide.annotate(action=type(action).__name__ if action else "inspect")
            try:
                with cli.during_setup(self.clock, self.home, self.record) as owner:
                    if owner:
                        return self.busy(owner, action)
                    step = self.inspect(action)
                    if isinstance(step, Page):
                        return step
                    handoff = self.write_launcher(step)
                # The Terminal process takes its own lock. Release ours before asking the OS to start it.
                return self.open_launcher(handoff)
            except pinned.Uninstallable:
                wide.fail("release unavailable")
                return Page(
                    "Couldn’t verify Claude Code for Hands",
                    "Check your connection and free space, then try again. Your Terminal installation hasn’t changed.",
                    "Try again",
                    self.page,
                )
            except (configdir.Unstartable, process.NotLoggedIn, Rejected) as error:
                wide.fail(type(error).__name__)
                return Page(
                    "Check the Claude settings for Hands",
                    "Hands couldn’t confirm the local account or its settings. Check that your organization allows "
                    "Claude Code with an Anthropic account. No model request was sent.",
                    "Try again",
                    self.page,
                )
            except OSError as error:
                wide.annotate(errno=error.errno)
                wide.fail("local setup failed")
                return Page(
                    "Couldn’t finish connecting Claude",
                    "Check access to your Hands data folder and to Terminal, then reopen this step.",
                    "Try again",
                    self.page,
                )

    def private_home(self) -> None:
        brain = self.home.brain
        target = self.release.claude(brain)
        paths = (
            brain,
            target.parent.parent,
            target.parent,
            target,
            configdir.cwd(brain),
            brain / configdir.SETTINGS,
            brain / ".claude.json",
            brain / "billing",
            self.home.trust,
        )
        if not self.home.application_marker.is_file() or any(path.is_symlink() for path in paths):
            raise OSError("Hands needs its own local data folder")

    def inspect(self, action: Action) -> Page | SignIn:
        self.private_home()
        brain = self.home.brain
        work: Coroutine[object, object, pinned.Installed] = install(brain, self.release, self.source)
        installed = asyncio.run(work)
        wide.annotate(downloaded=installed.fetched, settings_written=process.starting_settings(brain))
        state = configdir.read(brain, self.release, self.parties.machine)
        runnable = configdir.runnable(state)
        if not isinstance(runnable, Runnable) or configdir.around_proxy(state) or configdir.unread_policy(state):
            raise configdir.Unstartable("Local settings or policy prevent use of the Hands login.")
        try:
            held = process.logged_in(self.children, runnable.claude.path, brain, Direct(), self.environment)
        except process.SignedOut:
            held = None
        # [LAW:no-ambient-temporal-coupling] Only a pre-existing login may establish an initial Console choice.
        # Once chosen, an interrupted or mismatched sign-in cannot silently change the billing method.
        choice = process.selected_billing(brain)
        if choice is None:
            choice = "console" if held and held.method == process.AUTH_METHODS["console"] else "claudeai"
            process.select_billing(brain, choice)
        # [LAW:no-ambient-temporal-coupling] A late login can change the account while the choice is on screen.
        # A mismatch by itself never authorizes a switch, even after relaunch.
        if action == ChangeBilling(choice, held):
            self.checkpoint.unlink(missing_ok=True)
            self.launcher.unlink(missing_ok=True)
            choice = "console" if choice == "claudeai" else "claudeai"
            process.select_billing(brain, choice)
        change = ChangeBilling(choice, held)
        alternative = ("Use API billing" if choice == "claudeai" else "Use Claude plan", lambda: self.page(change))
        screens = bool(configdir.unanswered(state))
        wide.annotate(billing=choice, signed_in=held is not None, first_run=screens)
        if isinstance(action, (ResumeLogin, StopVoice)):
            return Page(
                "Sign in again for voice",
                f"Use your {BILLING[choice]}. Your previous request won’t be repeated.",
                "Open sign-in",
                lambda: self.page(SignIn(choice, True)),
                alternative,
            )
        if isinstance(action, SignIn) and action.method == choice and action.renew:
            return action
        if screens or held is None or held.method != process.AUTH_METHODS[choice]:
            if isinstance(action, SignIn) and action.method == choice:
                return action
            if held and held.method != process.AUTH_METHODS[choice]:
                title = "The billing method changed"
                detail = "Hands hasn’t sent a request. Sign in again or choose the other billing method below."
            elif held:
                title = "Finish Claude Code’s first steps"
                detail = "You’re signed in. Complete the remaining prompts in the temporary Terminal window."
            else:
                title = "Sign in for Hands"
                detail = (
                    "Claude Code will open in a temporary Terminal window. Follow its sign-in steps in your browser."
                )
            return Page(
                title,
                f"{detail}\n\nChoose {BILLING[choice]}. Review any request to trust Hands’ empty workspace. "
                "Once you see the prompt, close that window and come back here.",
                "Open sign-in",
                lambda: self.page(SignIn(choice)),
                alternative,
            )
        model = config.load(self.home).config.llm.model
        verify = Verify(held, model)
        if action != verify:
            changed = isinstance(action, Verify) and action.account != held
            identity = " · ".join(
                value for value in (held.email, held.organization or held.organization_id, held.key_source) if value
            )
            account = f"\n{identity}" if identity else ""
            return Page(
                "Your Hands account changed" if changed else "Check your connection to Claude",
                f"{BILLING[choice]}{account}\n\n"
                f"Hands will ask {model} to reply “ready”. This uses one short prompt. "
                "No project or previous conversation is included.",
                "Ask Claude",
                lambda: self.page(verify),
                alternative,
            )
        result = self.prove(runnable.claude.path, held, model)
        wide.annotate(result=result.name, model=model)
        if result is Result.ANSWERED:
            # Save before displaying Continue. Closing that page must not incur another model request.
            if self.proceed:
                replace_whole(self.checkpoint, "", 0o600)
            return Page(
                "Claude answered",
                "Your Hands account is connected. Your Terminal login is unchanged.",
                "Continue" if self.proceed else "Check again",
                self.proceed or self.page,
            )
        wide.fail(result.name)
        if result in (Result.EXPIRED, Result.DENIED):
            why = "Your sign-in expired" if result is Result.EXPIRED else "This account can’t use the selected model"
            return Page(
                why,
                f"Sign in again with {BILLING[choice]} and access to {model}. Hands won’t replay any previous request.",
                "Sign in again",
                lambda: self.page(SignIn(choice, True)),
                alternative,
            )
        message = {
            Result.OFFLINE: "Hands couldn’t reach Claude. Check your internet connection.",
            Result.SERVICE: "Claude’s service is unavailable. Try again in a little while.",
            Result.LIMIT: "Claude reached a usage limit. Try again after your limit resets.",
            Result.UNCONFIRMED: "Hands couldn’t confirm a reply. Check your connection and Claude Code settings.",
            Result.STILL_RUNNING: "The check hasn’t closed. Wait for Claude Code to finish before trying again.",
        }[result]
        return Page("Claude didn’t answer", message + " Your sign-in is saved.", "Review and retry", self.page)

    @property
    def launcher(self) -> Path:
        return self.home.root / "Sign in to Hands.command"

    def script(self, token: str) -> str:
        return "#!/bin/sh\nexec " + shlex.join([str(self.app), "--setup-login", token]) + "\n"

    def write_launcher(self, sign_in: SignIn) -> str:
        token = dashed(self.clock)
        wide.annotate(renew=sign_in.renew)
        self.checkpoint.unlink(missing_ok=True)
        replace_whole(self.launcher, self.script(token), 0o700)
        return token

    def open_launcher(self, token: str) -> Page:
        match self.children.run_blocking("/usr/bin/open", "-b", "com.apple.Terminal", str(self.launcher), limit=10):
            case Ran(ending=Exited(code=0)):
                return Page(
                    "Finish signing in",
                    "When Claude Code is ready, close its temporary window and check again. If you cancelled, "
                    "you can retry. If access was denied, sign in with an authorized account. "
                    "If your browser just finished, Hands will check for the new login.",
                    "Check sign-in",
                    self.page,
                )
            case _:
                if self.launcher.is_file() and self.launcher.read_text() == self.script(token):
                    self.launcher.unlink()
                raise OSError("Terminal did not open")

    def login(self, token: str) -> int:
        """Called in the visible Terminal, once. Claude Code owns the browser and all first-run decisions."""
        with wide.unit("setup.login", self.record, wide.begun(self.clock)):
            try:
                with cli.during_setup(self.clock, self.home, self.record) as owner:
                    if owner:
                        raise process.LoginFailed("busy")
                    self.private_home()
                    if self.launcher.is_symlink() or self.launcher.read_text() != self.script(token):
                        raise process.LoginFailed("expired")
                    self.launcher.unlink()
                    method = process.selected_billing(self.home.brain)
                    if method is None:
                        raise process.LoginFailed("no billing choice")
                    wide.annotate(billing=method)
                    print(f"Sign in for Hands with your {BILLING[method]}. Review the prompts below.", flush=True)
                    print("When Claude Code is ready, close this window and return to Hands.", flush=True)
                    _ = process.login(
                        self.children,
                        self.home.brain,
                        self.release,
                        self.parties.machine,
                        Direct(),
                        self.environment,
                        method,
                    )
                    print("You can close this window and return to Hands.")
                    return 0
            except (
                OSError,
                configdir.Unstartable,
                process.NotLoggedIn,
                process.LoginFailed,
                KeyboardInterrupt,
            ) as error:
                wide.fail(type(error).__name__)
                print("Sign-in didn’t finish here. Close this window and check your sign-in in Hands.")
                return 1


def setup(
    home: Home,
    environment: Mapping[str, str],
    app: Path,
    parties: cli.Parties,
    clock: Clock,
    record: Callable[[wide.WideEvent], None],
    proceed: Callable[[], Page] | None = None,
) -> Setup:
    def prove(path: Path, account: Account, model: str) -> Result:
        terminals = parties.pseudoterminals_on(clock, lambda _: None)
        question: Coroutine[object, object, Result] = check(
            clock, home, environment, terminals, parties.listen, path, account, model
        )
        return asyncio.run(question)

    return Setup(home, environment, app, parties, clock, record, pinned.PIN, pinned.RELEASE, prove, proceed)
