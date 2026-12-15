"""The guide runs on a disposable account with a controlled Claude release, login and model."""

import asyncio
import json
import os
import shutil
import signal
import subprocess
from collections.abc import Awaitable, Coroutine
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from typing import Protocol

import pytest
from claudelogin import auth_status
from conftest import executable, onboard
from fakechildren import FakeChildren, exited
from fakeprocesses import Running, processes
from fakepseudoterminals import FakePseudoterminals, Hangs
from fixtures import pins
from fixtures.fakemachine import UNMANAGED

from hands.brain import pinned, process
from hands.brain.check import CHECK_SECONDS, QUESTION, Question, Result, ask
from hands.core import wire
from hands.core.session import PromptId, Runnable, SessionId
from hands.core.stopfailure import LoginExpired, StopFailed
from hands.daemon import account, cli, config, speech
from hands.daemon.backend import backend
from hands.daemon.desktop import Page, application_home, environment
from hands.sessions import heartbeat, wide
from hands.sessions.payload import Payload, Rejected
from hands.virtualclock import VirtualClock
from hands.voice.backends import Account
from hands.voice.system import system_text

RELEASE = pins.of(b"controlled")
OPEN = "/usr/bin/open"


def click(page: Page, action: str) -> Page:
    assert page.action == action, page.title
    assert page.advance
    return page.advance()


class Mac:
    def __init__(self, root: Path) -> None:
        self.home = application_home(root)
        self.path = RELEASE.claude(self.home.brain)
        self.clock = VirtualClock()
        self.children = FakeChildren(self.clock, {OPEN: exited(0)})
        self.processes = processes()
        self.events: list[wide.WideEvent] = []
        self.requests: list[tuple[Path, Account, str]] = []
        self.result = Result.ANSWERED
        self.bytes = b"controlled"
        self.downloads = 0
        self.signed_out()
        self.environment = environment(
            {"HOME": str(root), "ANTHROPIC_API_KEY": "foreign", "CLAUDE_CONFIG_DIR": "/developer"},
            self.home,
            root / "runtime",
        )

    def signed_out(self) -> None:
        self.children.programs[str(self.path)] = exited(1, auth_status(False).encode())

    def signed_in(self, method: str = "claude.ai", *, trusted: bool = True) -> None:
        onboard(self.home.brain, trusted=trusted)
        self.children.programs[str(self.path)] = exited(0, auth_status(True, method).encode())

    def fetch(self, _url: str, write: pinned.Write) -> Awaitable[None]:
        self.downloads += 1
        _ = write(self.bytes)
        return self.clock.sleep(0)

    def prove(self, claude: Path, held: Account, model: str) -> Result:
        self.requests.append((claude, held, model))
        return self.result

    def guide(self) -> account.Setup:
        parties = replace(
            cli.parties_on(UNMANAGED),
            children_on=lambda _clock, _emit: self.children,
            processes=self.processes,
        )
        return account.Setup(
            self.home,
            self.environment,
            Path("/Applications/Hands.app/Contents/MacOS/Hands"),
            parties,
            self.clock,
            self.events.append,
            RELEASE,
            pinned.Source(pinned.RELEASE.url, self.fetch, (OSError,)),
            self.prove,
        )


def test_quitting_on_the_answer_page_resumes_local_work_without_contacting_claude(tmp_path: Path) -> None:
    mac = Mac(tmp_path)
    mac.signed_in()
    speech = Page("Local speech", "Verify the models", "Download")
    first = Page("Welcome", "Connect Claude", "Start")
    guide = replace(mac.guide(), proceed=lambda: speech)
    assert guide.resume(lambda: first) == first
    assert click(guide.page(), "Ask Claude").title == "Claude answered"
    mac.result = Result.OFFLINE
    asked = len(mac.children.asked)
    reopened = replace(mac.guide(), proceed=lambda: speech)
    assert reopened.resume(lambda: first) == speech
    assert len(mac.requests) == 1
    assert len(mac.children.asked) == asked


def test_permission_restart_goes_directly_to_the_unfinished_voice_check(tmp_path: Path) -> None:
    mac = Mac(tmp_path)
    mac.signed_in()
    guide = mac.guide()
    _ = click(guide.page(), "Ask Claude")
    count = len(mac.children.asked)
    _ = guide.checkpoint.write_text("voice")
    voice = Page("Voice check", "Check permissions", "Continue")
    earlier = Page("Speech files", "Prepare models", "Continue")
    reopened = replace(mac.guide(), proceed=lambda: earlier)
    assert reopened.resume(lambda: earlier, lambda: voice) == voice
    assert len(mac.children.asked) == count
    with cli.during_setup(mac.clock, mac.home, mac.events.append):
        assert reopened.resume(lambda: earlier, lambda: voice) != voice


def test_account_can_be_repaired_from_speech_after_sign_out_without_replaying_the_question(tmp_path: Path) -> None:
    mac = Mac(tmp_path)
    mac.signed_in()
    local = speech.setup(
        mac.home,
        mac.children,
        mac.environment,
        tmp_path / "python",
        mac.events.append,
        lambda *_: True,
        lambda: guide.page(),
    )
    guide = replace(mac.guide(), proceed=local.page)
    welcome = Page("Welcome", "Connect Claude", "Start")
    assert click(guide.page(), "Ask Claude").title == "Claude answered"
    mac.signed_out()
    asked = len(mac.children.asked)
    resumed = guide.resume(lambda: welcome)
    assert len(mac.children.asked) == asked
    assert resumed.alternative
    label, action = resumed.alternative
    assert label == "Check sign-in"
    renewal = action()
    assert renewal.action == "Open sign-in"
    _ = click(renewal, "Open sign-in")
    assert guide.resume(lambda: welcome) == welcome
    assert len(mac.requests) == 1


def test_cancel_then_late_login_rechecks_first_run_and_the_actual_account(tmp_path: Path) -> None:
    mac = Mac(tmp_path)
    guide = mac.guide()
    initial = guide.introduction()
    assert mac.downloads == 0
    first = click(initial, "Set up Claude for Hands")
    assert "Claude plan" in first.detail
    waiting = click(first, "Open sign-in")
    assert "cancelled" in waiting.detail
    assert "denied" in waiting.detail
    assert mac.children.asked[-1].argv == (OPEN, "-b", "com.apple.Terminal", str(guide.launcher))
    assert "foreign" not in guide.launcher.read_text()
    cancelled = click(waiting, "Check sign-in")
    assert cancelled.action == "Open sign-in"
    mac.signed_in(trusted=False)
    assert "Finish" in mac.guide().page().title
    mac.signed_in()
    # Browser finished after the page was rendered. No second login and no prompt without consent.
    consent = click(cancelled, "Open sign-in")
    assert mac.requests == []
    assert [child.argv[0] for child in mac.children.asked].count(OPEN) == 1
    assert click(consent, "Ask Claude").title == "Claude answered"
    assert mac.requests == [(mac.path, Account("claude.ai", "brain@example.com"), config.Claude().model)]
    assert mac.guide().page().action == "Ask Claude"
    assert mac.downloads == 1
    for child in mac.children.asked:
        if child.argv[0] != OPEN:
            assert child.env
            assert child.env["CLAUDE_CONFIG_DIR"] == str(mac.home.brain)
            assert "ANTHROPIC_API_KEY" not in child.env
    assert "brain@example.com" not in repr(mac.events)


@pytest.mark.outside
def test_terminal_runs_the_generated_command_once_and_the_guide_recognizes_first_run(
    tmp_path: Path, fake_claude: Path
) -> None:
    mac = Mac(tmp_path)
    # Stand in for the packaged launcher, returning the exact arguments Terminal hands it.
    app = executable(tmp_path / "User's Hands", "#!/bin/sh\nprintf '%s\\n' \"$@\"\n")
    pin = pins.of(fake_claude.read_bytes())
    target = pin.claude(mac.home.brain)
    target.parent.mkdir(parents=True)
    _ = shutil.copy2(fake_claude, target)
    mac.children.programs[str(target)] = exited(1, auth_status(False).encode())
    setup = replace(mac.guide(), app=app, release=pin)
    waiting = click(setup.page(), "Open sign-in")
    assert waiting.action == "Check sign-in"
    command = Path(mac.children.asked[-1].argv[-1])
    mode, token = subprocess.check_output([command], text=True).splitlines()
    assert mode == "--setup-login"
    assert not command.stat().st_mode & 0o077
    # The fake foreground process must still create onboarding and trust. Only the status query is scripted.
    mac.children.programs[str(target)] = exited(0, auth_status(True).encode())
    terminal = replace(
        setup,
        environment={**mac.environment, "LOGGED_IN": "0", "ANTHROPIC_API_KEY": "foreign"},
    )
    assert terminal.login(token) == 0
    assert terminal.login(token) == 1
    assert terminal.page().action == "Ask Claude"
    assert Payload.parse((mac.home.brain / "login.json").read_bytes()).fields == {
        "argv": ["--setting-sources", "user"],
        "cwd": str((mac.home.brain / "cwd").resolve()),
        "credentials": [],
        "settings": True,
    }
    assert "brain@example.com" not in repr(mac.events)


def test_the_plan_choice_survives_a_wrong_first_login_and_a_switch_before_sending(tmp_path: Path) -> None:
    mac = Mac(tmp_path)
    _ = click(mac.guide().page(), "Open sign-in")
    mac.signed_in("api_key")
    assert "billing method changed" in mac.guide().page().title
    mac.signed_in()
    ready = mac.guide().page()
    mac.signed_in("api_key")
    assert click(ready, "Ask Claude").action == "Open sign-in"
    assert mac.requests == []
    with pytest.raises(Rejected, match="billing choice"):
        _ = backend(
            mac.children,
            config.Claude(),
            mac.home,
            mac.environment,
            Runnable(RELEASE.verified(mac.home.brain), None),
        )


def change(page: Page, label: str) -> Page:
    assert page.alternative
    name, action = page.alternative
    assert name == label
    return action()


def test_explicit_console_selection_survives_first_sign_in_and_can_be_reversed(tmp_path: Path) -> None:
    mac = Mac(tmp_path)
    plan = mac.guide().page()
    console = change(plan, "Use API billing")
    assert "API billing" in console.detail
    assert "API billing" in mac.guide().page().detail
    _ = click(console, "Open sign-in")
    mac.signed_in("api_key")
    ask = mac.guide().page()
    assert "API billing" in ask.detail
    assert mac.requests == []
    assert click(ask, "Ask Claude").title == "Claude answered"
    assert mac.requests[0][1].method == "api_key"
    back = change(mac.guide().page(), "Use Claude plan")
    assert back.action == "Open sign-in"
    assert process.selected_billing(mac.home.brain) == "claudeai"
    assert len(mac.requests) == 1


def test_late_console_login_needs_an_explicit_billing_change_and_a_new_offer(tmp_path: Path) -> None:
    mac = Mac(tmp_path)
    guide = mac.guide()
    plan = guide.page()
    _ = click(plan, "Open sign-in")
    token = guide.launcher.read_text().split()[-1]
    mac.signed_in("api_key")
    mismatch = change(plan, "Use API billing")
    assert "billing method changed" in mismatch.title
    assert process.selected_billing(mac.home.brain) == "claudeai"
    new = change(mismatch, "Use API billing")
    assert new.action == "Ask Claude"
    assert guide.login(token) == 1
    assert mac.requests == []
    assert click(new, "Ask Claude").title == "Claude answered"
    assert mac.requests[0][1].method == "api_key"


@pytest.mark.parametrize("method", ["claude.ai", "api_key"])
def test_same_method_new_account_cannot_inherit_permission_to_ask(tmp_path: Path, method: str) -> None:
    mac = Mac(tmp_path)
    mac.signed_in(method)
    offered = mac.guide().page()
    assert "brain@example.com" in offered.detail
    status = auth_status(True, method).replace("brain@example.com", "second@example.com")
    mac.children.programs[str(mac.path)] = exited(0, status.encode())
    changed = click(offered, "Ask Claude")
    assert "account changed" in changed.title
    assert "second@example.com" in changed.detail
    assert mac.requests == []
    assert click(changed, "Ask Claude").title == "Claude answered"
    source = "/login managed key" if method == "api_key" else None
    assert mac.requests == [(mac.path, Account(method, "second@example.com", source), config.Claude().model)]
    assert "@example.com" not in repr(mac.events)


@pytest.mark.parametrize("field", ["apiKeySource", "orgId", "orgName"])
def test_same_email_cannot_approve_a_different_billing_source(tmp_path: Path, field: str) -> None:
    mac = Mac(tmp_path)
    mac.signed_in("api_key")

    def status(value: str) -> None:
        reported = {
            **Payload.parse(auth_status(True, "api_key").encode()).fields,
            "orgId": "org-original",
            "orgName": "Original",
            field: value,
        }
        mac.children.programs[str(mac.path)] = exited(0, json.dumps(reported).encode())

    status("before")
    offered = mac.guide().page()
    status("after")
    changed = click(offered, "Ask Claude")
    assert "account changed" in changed.title
    assert mac.requests == []
    assert "brain@example.com" in changed.detail
    if field != "orgId":
        assert "after" in changed.detail
    assert click(changed, "Ask Claude").title == "Claude answered"
    assert len(mac.requests) == 1
    assert "@example.com" not in repr(mac.events)
    assert "org-original" not in repr(mac.events)
    assert "/login managed key" not in repr(mac.events)


def test_existing_console_login_is_explicit_and_losing_it_does_not_default_to_plan(tmp_path: Path) -> None:
    mac = Mac(tmp_path)
    mac.signed_in("api_key")
    offer = mac.guide().page()
    assert "API billing" in offer.detail
    assert click(offer, "Ask Claude").title == "Claude answered"
    assert process.entrypoint(mac.requests[0][1]) == {"CLAUDE_CODE_ENTRYPOINT": "sdk-cli"}
    mac.signed_out()
    assert "API billing" in mac.guide().page().detail


def test_no_status_or_model_until_the_local_copy_and_settings_are_safe(tmp_path: Path) -> None:
    mac = Mac(tmp_path)
    mac.bytes = b"corrupt"
    failed = mac.guide().page()
    assert "verify" in failed.title
    assert mac.children.asked == []
    mac.bytes = b"controlled"
    onboard(mac.home.brain, b'{"syncClaudeAiSkills":true}')
    assert "settings" in click(failed, "Try again").title
    assert mac.children.asked == []
    mac.signed_in()
    mac.children.programs[str(mac.path)] = exited(0, b"private@example.org", b"credential")
    assert "settings" in mac.guide().page().title
    assert "private@example.org" not in repr(mac.events)
    assert "credential" not in repr(mac.events)
    assert mac.requests == []


def test_a_failed_status_cannot_choose_a_billing_method(tmp_path: Path) -> None:
    mac = Mac(tmp_path)
    mac.children.programs[str(mac.path)] = exited(2, auth_status(False).encode())
    assert mac.guide().page().action == "Try again"
    assert process.selected_billing(mac.home.brain) is None


def test_cli_cannot_switch_accounts_during_the_guided_check(tmp_path: Path) -> None:
    mac = Mac(tmp_path)
    _ = mac.guide().page()
    asked = len(mac.children.asked)
    with cli.during_setup(mac.clock, mac.home, mac.events.append):
        result = cli.login(mac.children, mac.home, RELEASE, UNMANAGED, "console", lambda _: None)
    assert result != 0
    assert process.selected_billing(mac.home.brain) == "claudeai"
    assert len(mac.children.asked) == asked


def test_setup_does_not_follow_a_link_to_the_development_account(tmp_path: Path) -> None:
    mac = Mac(tmp_path)
    development = tmp_path / "development"
    development.mkdir()
    mac.home.brain.symlink_to(development)
    assert mac.guide().page().action == "Try again"
    assert list(development.iterdir()) == []
    assert mac.children.asked == []


@pytest.mark.parametrize(
    ("result", "reason", "retry"),
    [
        (Result.OFFLINE, "internet", "Review and retry"),
        (Result.LIMIT, "usage limit", "Review and retry"),
        (Result.DENIED, "can’t use", "Sign in again"),
        (Result.EXPIRED, "expired", "Sign in again"),
        (Result.UNCONFIRMED, "confirm", "Review and retry"),
    ],
)
def test_each_failure_has_a_recovery_and_none_replays(tmp_path: Path, result: Result, reason: str, retry: str) -> None:
    mac = Mac(tmp_path)
    mac.signed_in()
    mac.result = result
    page = click(mac.guide().page(), "Ask Claude")
    assert reason in page.title + page.detail
    next_page = click(page, retry)
    assert next_page.action == ("Check sign-in" if retry == "Sign in again" else "Ask Claude")
    assert len(mac.requests) == 1


def test_only_the_expired_owner_the_person_chose_to_stop_can_be_signalled(tmp_path: Path) -> None:
    mac = Mac(tmp_path)
    guide = mac.guide()
    pid = os.getpid()
    now = mac.clock.wall()
    mac.processes.add(Running(pid))
    expired = heartbeat.Status(
        pid, now, now, timedelta(seconds=1), "running", 0, None, heartbeat.Run(None, False, (heartbeat.LOGIN_EXPIRED,))
    )
    with cli.during_setup(mac.clock, mac.home, mac.events.append):
        heartbeat.write(mac.home.status, expired)
        offer = guide.active()
        assert offer
        heartbeat.write(mac.home.status, replace(expired, writer=heartbeat.Run(None, False, ())))
        assert click(offer, "Stop voice to sign in").title == "Voice is running"
        assert mac.processes.signalled == []
        heartbeat.write(mac.home.status, expired)
        stopped = click(guide.page(), "Stop voice to sign in")
        assert mac.processes.signalled == [(pid, signal.SIGTERM)]
        assert mac.children.asked == []
    mac.signed_in()
    assert click(stopped, "Continue").action == "Open sign-in"
    assert mac.requests == []
    spoken = system_text(LoginExpired(StopFailed("authentication_failed", "sensitive")), guided=True)
    assert "Applications" in spoken
    assert "sensitive" not in spoken


def event(prompt: str, failure: str = "") -> bytes:
    return json.dumps({"prompt_id": prompt, "prompt": QUESTION, "session_id": "check", "error": failure}).encode()


def request(prompt: str, model: str = "model") -> wire.Sent:
    body = {"model": model, "messages": [{"role": "user", "content": QUESTION}]}
    return wire.Sent("x", SessionId("check"), wire.MainTurn(PromptId(prompt)), "main", body)


def exchange(prompt: str, reply: wire.Ending) -> wire.Exchanged:
    return wire.Exchanged(
        "x",
        SessionId("check"),
        wire.MainTurn(PromptId(prompt)),
        None,
        "POST",
        "/v1/messages",
        10,
        (),
        0.0,
        0.0,
        reply,
        False,
        wide.root(VirtualClock()),
    )


async def test_reply_requires_the_actual_session_and_prompt_and_a_finished_turn() -> None:
    question = Question(SessionId("check"), "model")
    _ = question.posted("UserPromptSubmit", event("original"))
    message = wire.Message("m", "model", (wire.Text("ready"),), "end_turn", {})
    reply = wire.Reached(200, 0, 0, 1, wire.Written(message, True))
    question.observe(exchange("elsewhere", reply))
    question.observe(replace(exchange("original", reply), session=SessionId("other")))
    assert question.reply is None
    question.observe(request("original"))
    question.observe(exchange("original", wire.Unreached("offline", 0)))
    question.observe(request("original"))
    question.observe(exchange("original", reply))
    _ = question.posted("Stop", event("other"))
    assert not question.finished.done()
    _ = question.posted("Stop", event("original"))
    assert question.finished.result() is Result.ANSWERED


async def test_stop_before_the_end_of_the_stream_waits_for_the_configured_model() -> None:
    for requested, answered, expected in (
        ("model", "model", Result.ANSWERED),
        ("model", "other", Result.DENIED),
        ("other", "model", Result.DENIED),
    ):
        question = Question(SessionId("check"), "model")
        _ = question.posted("UserPromptSubmit", event("p"))
        question.observe(request("p", requested))
        _ = question.posted("Stop", event("p"))
        if requested == "model":
            assert not question.finished.done()
        message = wire.Message("m", answered, (wire.Text("ready"),), "end_turn", {})
        question.observe(exchange("p", wire.Reached(200, 0, 0, 1, wire.Written(message, True))))
        assert question.finished.result() is expected


async def test_stop_failure_distinguishes_identity_from_reachability() -> None:
    for failure, expected in (
        ("authentication_failed", Result.EXPIRED),
        ("model_not_found", Result.DENIED),
        ("rate_limit", Result.LIMIT),
        ("unknown", Result.OFFLINE),
    ):
        question = Question(SessionId("check"), "model")
        _ = question.posted("UserPromptSubmit", event("p"))
        question.observe(request("p"))
        question.observe(exchange("p", wire.Unreached("network", 0)))
        _ = question.posted("StopFailure", event("p", failure))
        assert question.finished.result() is expected, failure


async def test_a_token_without_a_refresh_fails_before_claude_contacts_the_api() -> None:
    question = Question(SessionId("check"), "model")
    _ = question.posted("UserPromptSubmit", event("p"))
    failure = {
        "session_id": "check",
        "prompt_id": "p",
        "error": "invalid_request",
        "last_assistant_message": "Login expired · Run /login to sign in again, or re-authenticate your Anthropic profile",
    }
    _ = question.posted("StopFailure", json.dumps(failure).encode())
    assert question.finished.result() is Result.EXPIRED


async def test_unanswered_check_is_bounded_and_uses_an_empty_tool_list(tmp_path: Path) -> None:
    clock = VirtualClock()
    question = Question(SessionId("check"), "model")
    terminal = FakePseudoterminals({"claude": Hangs()})
    command = question.command(Path("claude"), "http://localhost")
    assert command[command.index("--tools") + 1] == ""
    assert "--resume" not in command
    assert command[-1] == QUESTION
    work: Coroutine[object, object, Result] = ask(question, clock, terminal, command, tmp_path, {})
    pending = asyncio.create_task(work)

    class Sleeps(Protocol):
        def sleeping(self, until: float) -> Awaitable[None]: ...

    sleeps: Sleeps = clock
    await sleeps.sleeping(CHECK_SECONDS)
    clock.advance(CHECK_SECONDS)
    assert await pending is Result.UNCONFIRMED
