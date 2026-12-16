"""Account changes belong to the app's private Claude configuration."""

import asyncio
import json
import threading
from collections.abc import Awaitable, Coroutine
from dataclasses import dataclass, replace
from pathlib import Path

from hands.brain import apikey, configdir, pinned, process
from hands.brain.check import Result
from hands.brain.pinned import install
from hands.core.wire import Direct
from hands.daemon import account, backend, cli, config
from hands.daemon.guidance import Page
from hands.sessions import wide
from hands.sessions.child import Children, Ran
from hands.sessions.claudestate import STATE
from hands.sessions.files import replace_whole
from hands.sessions.payload import Payload
from hands.sessions.waitstatus import Exited
from hands.voice.backends import Account


@dataclass(frozen=True, kw_only=True)
class Identity(Page):
    user: Account | None


def workspace(brain: Path) -> None:
    """Apply the person's approval of the empty voice workspace, leaving project choices alone."""
    folder = str(process.workdir(brain).resolve())
    state = apikey.read(brain / STATE)
    projects = dict(Payload.of(state.fields.get("projects", {}), "projects").fields)
    project = Payload.of(projects.get(folder, {}), folder)
    projects[folder] = {**project.fields, "hasTrustDialogAccepted": True}
    updated = {**state.fields, "projects": projects, "hasCompletedOnboarding": True}
    replace_whole(brain / STATE, json.dumps(updated), 0o600)


def prepare(setup: account.Setup) -> Path:
    setup.private_home()
    brain = setup.home.brain
    task: Coroutine[object, object, pinned.Installed] = install(brain, setup.release, setup.source)
    executable = asyncio.run(task).path
    _ = process.starting_settings(brain)
    state = configdir.read(brain, setup.release, setup.parties.machine)
    if configdir.around_proxy(state) or configdir.unread_policy(state):
        raise configdir.Unstartable("Claude Code settings or policy prevent connecting this account.")
    workspace(brain)
    return executable


def status(setup: account.Setup, message: str = "", *, connected: process.Method | None = None) -> Identity:
    brain = setup.home.brain
    try:
        executable = setup.release.verified(brain).path
        held = process.logged_in(setup.children, executable, brain, Direct(), setup.environment)
        if connected:
            if held.method != process.AUTH_METHODS[connected] or held.key_source == apikey.SOURCE:
                raise process.NotLoggedIn("The browser returned a different login method. Choose your account again.")
            process.select_billing(brain, connected)
        backend.check_selection(brain, held)
    except pinned.Unpinned:
        return Identity("Claude Code needed", message or "Install or repair the private copy to check your saved login.",
                        "", user=None)
    except process.SignedOut:
        return Identity("Signed out", message, "", user=None)
    except process.NotLoggedIn as error:
        return Identity("Check sign-in", str(error), "", user=None)
    if held.key_source == apikey.SOURCE:
        return Identity("API key", message or "Using the key saved in Hands.", "", user=held)
    who = " · ".join(filter(None, (held.email, held.organization or held.organization_id, held.key_source)))
    method = "Claude plan" if held.method == "claude.ai" else "Anthropic Console"
    return Identity(who or method, "\n".join(filter(None, (method, message))), "", user=held)


class Cancelled(Exception):
    """The user left before Claude could open a browser."""


class Login:
    def __init__(self) -> None:
        self.cancelled = threading.Event()
        self.browser = threading.Event()

    def check(self) -> None:
        if self.cancelled.is_set():
            raise Cancelled

    def prepare(self, setup: account.Setup) -> Path:
        def download(url: str, write: pinned.Write) -> Awaitable[None]:
            def chunk(data: bytes) -> object:
                self.check()
                return write(data)

            self.check()
            return setup.source.fetch(url, chunk)

        self.check()
        path = prepare(replace(setup, source=replace(setup.source, fetch=download)))
        self.check()
        self.browser.set()
        return path


def change(
    setup: account.Setup, children: Children, method: process.Method | None, login: Login | None = None,
) -> Identity:
    brain = setup.home.brain
    attempt = login or Login()
    arguments = ("login", f"--{method}") if method else ("logout",)
    try:
        executable = attempt.prepare(setup) if method else setup.release.verified(brain).path
        ran = children.run_blocking(
            str(executable), "auth", *arguments, cwd=process.workdir(brain),
            env=process.environment(brain, Direct(), setup.environment), limit=300 if method else 15,
        )
    except (Cancelled, InterruptedError):
        if not attempt.cancelled.is_set():
            raise
        return status(setup, "Sign-in cancelled.")
    # [LAW:one-source-of-truth] A browser callback may have committed even if the process was cancelled.
    success = isinstance(ran, Ran) and ran.ending == Exited(0)
    current = status(setup, connected=method if success else None)
    if success and (method or not current.user):
        return current
    if attempt.cancelled.is_set():
        return replace(current, detail="Sign-in cancelled.")
    message = "Sign-in didn’t finish. Choose an account to try again." if method else "Couldn’t sign out."
    return Identity(current.title, f"{current.detail}\n{message}".strip(), "", user=current.user)


def restore(setup: account.Setup) -> Identity:
    _ = prepare(setup)
    return status(setup)


def test_connection(setup: account.Setup, user: Account) -> Identity:
    with wide.unit("account.test", setup.record, wide.begun(setup.clock)):
        # [LAW:no-ambient-temporal-coupling] The installed CLI can also change this login.
        with cli.during_setup(setup.clock, setup.home, setup.record) as owner:
            if owner:
                wide.annotate(result="busy")
                return Identity("Account busy", "Try again after the current operation.", "", user=user)
            current = status(setup)
            if current.user != user:
                wide.annotate(result="changed")
                return replace(current, detail="The account changed. No test prompt was sent.")
            path = setup.release.verified(setup.home.brain).path
            model = config.load(setup.home).config.llm.model
            result = setup.prove(path, user, model)
            wide.annotate(result=result.name)
    explanation = {
        Result.ANSWERED: "Claude answered.",
        Result.LIMIT: "Usage limit reached. Your sign-in is saved. Switch accounts or wait for the limit to reset.",
        Result.OFFLINE: "Couldn’t reach Claude. Check your connection.",
        Result.DENIED: "This account cannot use the selected model.",
        Result.EXPIRED: "Claude rejected this sign-in. Sign in again or switch accounts.",
        Result.SERVICE: "Claude is temporarily unavailable.",
        Result.STILL_RUNNING: "The connection test is still closing.",
        Result.UNCONFIRMED: "No reply was confirmed.",
    }[result]
    return replace(current, detail=f"{current.detail}\n{explanation}".strip())


def use_key(setup: account.Setup, key: apikey.Key | None) -> Identity:
    if key is not None:
        _ = prepare(setup)
    apikey.save(setup.home.brain, key)
    result = status(setup)
    if key and (result.user is None or result.user.key_source != apikey.SOURCE):
        raise ValueError("Claude didn’t select the saved API key. Replace it or remove it to use browser sign-in.")
    return result
