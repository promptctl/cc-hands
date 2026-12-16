"""The guide runs on a disposable account with a controlled Claude release, login and model."""

import asyncio
import json
from collections.abc import Awaitable, Coroutine
from dataclasses import replace
from pathlib import Path
from typing import Protocol

import pytest
from claudelogin import auth_status
from conftest import onboard
from fakechildren import FakeChildren, exited
from fakeprocesses import processes
from fakepseudoterminals import FakePseudoterminals, Hangs
from fixtures import pins
from fixtures.fakemachine import UNMANAGED

from hands.brain import pinned
from hands.brain.check import CHECK_SECONDS, QUESTION, Question, Result, ask
from hands.core import wire
from hands.core.session import PromptId, SessionId
from hands.daemon import account, cli, identity
from hands.daemon.desktop import application_home, environment
from hands.sessions import wide
from hands.virtualclock import VirtualClock
from hands.voice.backends import Account

RELEASE = pins.of(b"controlled")
OPEN = "/usr/bin/open"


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

    def prove(self, claude: Path, held: Account, model: str) -> Awaitable[Result]:
        self.requests.append((claude, held, model))

        async def answer() -> Result:
            return self.result

        return answer()

    def guide(self) -> account.Setup:
        parties = replace(
            cli.parties_on(UNMANAGED),
            children_on=lambda _clock, _emit: self.children,
            processes=self.processes,
        )
        return account.Setup(
            self.home,
            self.environment,
            parties,
            self.clock,
            self.events.append,
            RELEASE,
            pinned.Source(pinned.RELEASE.url, self.fetch, (OSError,)),
            self.prove,
            cli.SetupAccess(self.clock, self.home, self.events.append),
        )


def test_setup_does_not_follow_a_link_to_the_development_account(tmp_path: Path) -> None:
    mac = Mac(tmp_path)
    development = tmp_path / "development"
    development.mkdir()
    mac.home.brain.symlink_to(development)
    with pytest.raises(OSError, match="own local data"):
        _ = identity.prepare(mac.guide())
    assert list(development.iterdir()) == []
    assert mac.children.asked == []


@pytest.mark.parametrize("result", list(Result))
def test_only_an_explicit_connection_test_asks_the_model(tmp_path: Path, result: Result) -> None:
    mac = Mac(tmp_path)
    mac.signed_in()
    mac.result = result
    setup = mac.guide()
    _ = identity.prepare(setup)
    account = identity.status(setup)
    assert account.user
    assert not mac.requests
    answer = identity.check_connection(setup, account.user)
    assert answer.detail != account.detail
    assert identity.status(setup).user == account.user
    assert len(mac.requests) == 1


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


def test_account_preparation_matches_startup_on_an_incomplete_saved_configuration(tmp_path: Path) -> None:
    from hands.brain import configdir

    mac = Mac(tmp_path)
    mac.signed_in()
    setup = mac.guide()
    settings = setup.home.brain / configdir.SETTINGS
    _ = settings.write_text("{}")
    with pytest.raises(configdir.Unstartable, match=r"settings\.json"):
        _ = identity.prepare(setup)
    status = identity.status(setup)
    assert status.user is None
    assert "settings.json" in status.detail
    assert not mac.children.asked
