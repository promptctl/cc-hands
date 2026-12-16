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
from hands.daemon import account, config
from hands.daemon.guidance import Page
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


def status(setup: account.Setup, message: str = "") -> Identity:
    brain = setup.home.brain
    try:
        executable = setup.release.verified(brain).path
        held = process.logged_in(setup.children, executable, brain, Direct(), setup.environment)
    except (pinned.Unpinned, process.SignedOut):
        return Identity("Signed out", message, "", user=None)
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
    current = status(setup)
    if current.user:
        if current.user.method == process.AUTH_METHODS["claudeai"]:
            process.select_billing(brain, "claudeai")
        elif current.user.method == process.AUTH_METHODS["console"]:
            process.select_billing(brain, "console")
    if isinstance(ran, Ran) and ran.ending == Exited(0):
        if method is None and current.user is None:
            return current
        if method and current.user and current.user.method == process.AUTH_METHODS[method]:
            return current
    if attempt.cancelled.is_set():
        return replace(current, detail="Sign-in cancelled.")
    message = "Sign-in didn’t finish. Choose an account to try again." if method else "Couldn’t sign out."
    return Identity(current.title, f"{current.detail}\n{message}".strip(), "", user=current.user)


def test_connection(setup: account.Setup, user: Account) -> Identity:
    path = setup.release.verified(setup.home.brain).path
    model = config.load(setup.home).config.llm.model
    result = setup.prove(path, user, model)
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
    return status(setup, explanation)


def use_key(setup: account.Setup, key: str | None) -> Identity:
    if key is not None:
        _ = prepare(setup)
    apikey.save(setup.home.brain, key)
    result = status(setup)
    if key and (result.user is None or result.user.key_source != apikey.SOURCE):
        raise ValueError("Claude didn’t select the saved API key. Replace it or remove it to use browser sign-in.")
    return result
