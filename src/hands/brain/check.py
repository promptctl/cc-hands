"""One startup question through the brain's own route, without taking over its saved conversation."""

import asyncio
import json
from collections.abc import Awaitable, Mapping
from contextlib import AsyncExitStack
from enum import Enum, auto
from pathlib import Path
from typing import Protocol

from hands.brain import process
from hands.brain.hooklistener import Listen, Posting
from hands.clock import Clock, dashed, wait_first
from hands.core import wire
from hands.core.session import PromptId, SessionId
from hands.core.stopfailure import LoginExpired, StopFailed, expired
from hands.sessions.authority import Uninterceptable
from hands.sessions.child import NeverStarted, Unreaped
from hands.sessions.home import Home
from hands.sessions.hookconfig import brain_hook
from hands.sessions.hooks import stop_failure
from hands.sessions.payload import Payload, Rejected
from hands.sessions.proxy import Wire, serve_proxy
from hands.sessions.pseudoterminal import Pseudoterminals
from hands.voice.backends import Account

QUESTION = "Reply with the single word ready."
CHECK_SECONDS = 60.0


class Result(Enum):
    ANSWERED = auto()
    EXPIRED = auto()
    DENIED = auto()
    LIMIT = auto()
    OFFLINE = auto()
    SERVICE = auto()
    UNCONFIRMED = auto()
    STILL_RUNNING = auto()


class Question:
    """[LAW:one-source-of-truth] Only the main request for this submission can prove model access.
    A failed exchange may be retried by Claude Code. Wait for its final answer before reporting failure.
    """

    def __init__(self, session: SessionId, model: str) -> None:
        self.session = session
        self.model = model
        self.exchange: str | None = None
        self.stopped = False
        self.reply: Result | None = None
        self.prompt: PromptId | None = None
        self.finished: asyncio.Future[Result] = asyncio.get_running_loop().create_future()

    @property
    def failure(self) -> Result:
        # A reply without its Stop cannot prove that Claude Code accepted the response.
        return Result.UNCONFIRMED if self.reply in (None, Result.ANSWERED) else self.reply

    def settle(self) -> None:
        # [LAW:no-ambient-temporal-coupling] Claude Code can post Stop before the upstream stream closes.
        if self.stopped and self.reply is not None and not self.finished.done():
            self.finished.set_result(self.reply)

    def posted(self, event: str, body: bytes) -> Mapping[str, object]:
        try:
            post = Payload.parse(body)
            if self.finished.done() or post.session_id() != self.session:
                return {}
            prompt = post.optional_text("prompt_id")
            if event == "UserPromptSubmit" and self.prompt is None and prompt and post.text("prompt") == QUESTION:
                self.prompt = PromptId(prompt)
            elif self.prompt is not None and prompt == self.prompt:
                if event == "Stop":
                    self.stopped = True
                    self.settle()
                elif event == "StopFailure":
                    match expired(stop_failure(post)):
                        case LoginExpired() | StopFailed(kind="authentication_failed"):
                            result = Result.EXPIRED
                        case StopFailed(
                            kind="oauth_org_not_allowed" | "account_on_hold" | "billing_error" | "model_not_found"
                        ):
                            result = Result.DENIED
                        case StopFailed(kind="rate_limit"):
                            result = Result.LIMIT
                        case _:
                            result = self.failure
                    self.finished.set_result(result)
        except Rejected:
            # No usable evidence. A malformed body must never enter a log or supply proof.
            return {}
        return {}

    def observe(self, observed: wire.Observed) -> None:
        if self.prompt is None or self.finished.done():
            return
        if not isinstance(observed, wire.Sent | wire.Exchanged):
            return
        if observed.session != self.session or observed.kind != wire.MainTurn(self.prompt):
            return
        if isinstance(observed, wire.Sent):
            self.reply = None
            self.exchange = observed.exchange
            if wire.read_request(observed.body).model != self.model:
                self.exchange = None
                self.reply = Result.DENIED
            return
        if observed.exchange != self.exchange:
            return
        match observed.reply:
            case wire.Reached(status=200, body=wire.Written(message=message)):
                if message.model != self.model:
                    self.reply = Result.DENIED
                elif any(isinstance(part, wire.Text) and part.text.strip() for part in message.content):
                    self.reply = Result.ANSWERED
                else:
                    self.reply = Result.UNCONFIRMED
            case wire.Unreached():
                self.reply = Result.OFFLINE
            case wire.Reached(status=401):
                self.reply = Result.EXPIRED
            case wire.Reached(status=402 | 403 | 404):
                self.reply = Result.DENIED
            case wire.Reached(status=429):
                self.reply = Result.LIMIT
            case wire.Reached(status=code) if code >= 500:
                self.reply = Result.SERVICE
            case _:
                self.reply = Result.UNCONFIRMED
        self.settle()

    def command(self, claude: Path, listener: str) -> list[str]:
        hooks = {
            event: [{"hooks": [brain_hook(event, listener)]}] for event in ("UserPromptSubmit", "Stop", "StopFailure")
        }
        return [
            *process.slim(claude, self.model, process.Fresh(self.session, None)),
            "--tools",
            "",
            "--strict-mcp-config",
            "--disable-slash-commands",
            "--settings",
            json.dumps({"hooks": hooks}),
            QUESTION,
        ]


async def ask(
    question: Question,
    clock: Clock,
    terminal: Pseudoterminals,
    command: list[str],
    cwd: Path,
    environment: Mapping[str, str],
) -> Result:
    child = await terminal.start(command, cwd, environment)
    if isinstance(child, NeverStarted):
        return Result.UNCONFIRMED
    try:
        await wait_first(clock, (child.exit, question.finished), CHECK_SECONDS)
    finally:
        ending = await child.stop()
    if isinstance(ending, Unreaped):
        return Result.STILL_RUNNING
    return question.finished.result() if question.finished.done() else question.failure


class Route(Protocol):
    @property
    def through(self) -> wire.ThroughProxy: ...

    def close(self) -> Awaitable[None]: ...


async def check(
    clock: Clock,
    home: Home,
    environment: Mapping[str, str],
    terminal: Pseudoterminals,
    listen: Listen,
    claude: Path,
    account: Account,
    model: str,
) -> Result:
    question = Question(SessionId(dashed(clock)), model)
    posting: asyncio.Future[Posting] = asyncio.get_running_loop().create_future()

    def posted(event: str, body: bytes) -> Awaitable[Mapping[str, object]]:
        reply: asyncio.Future[Mapping[str, object]] = asyncio.get_running_loop().create_future()
        reply.set_result(question.posted(event, body))
        return reply

    posting.set_result(posted)
    async with AsyncExitStack() as held:
        listener = await listen(posting)
        _ = held.push_async_callback(listener.close)
        observed = Wire(clock, question.observe)
        try:
            # The parent records the outcome. Headers, answers and the temporary proxy credential stay here.
            proxy: Route = await serve_proxy(
                wire.UPSTREAM, observed.observe, observed.route, clock, environment, home.trust, lambda _: None
            )
        except Uninterceptable:
            return Result.UNCONFIRMED
        _ = held.push_async_callback(proxy.close)
        return await ask(
            question,
            clock,
            terminal,
            question.command(claude, listener.url),
            process.workdir(home.brain),
            {**process.environment(home.brain, proxy.through, environment), **process.entrypoint(account)},
        )
