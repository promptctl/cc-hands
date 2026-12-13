"""A session host holds its title decisions. Its current hub supplies only the naming judgment."""

import asyncio
import json
import re
from collections.abc import AsyncGenerator, Awaitable, Callable, Coroutine, Sequence
from contextlib import asynccontextmanager
from dataclasses import asdict, replace
from pathlib import Path
from typing import Protocol, cast, override

from hands.clock import Clock
from hands.core.session import Membership, Session, SessionId
from hands.sessions.audit import Record
from hands.sessions.channel import Ended, HostEnd
from hands.sessions.names import Finished, SessionNames
from hands.sessions.payload import Payload, Rejected
from hands.sessions.wide import annotate
from hands.voice.naming import CLOSING_SHOWN, NAME_TIMEOUT_SECONDS, AskName, NameContext, judge_name
from hands.voice.summary import Summariser, SummaryFailed

MAX_CONTEXT = 8192
MAX_REPLY = 256


class Wakes(Protocol):
    def wait(self) -> Awaitable[bool]: ...


class Sender(Protocol):
    def send(self, frame: str) -> Awaitable[None]: ...


class HostNames(SessionNames):
    def __init__(
        self, spool: Path, clock: Clock, live: Callable[[SessionId], Session | None],
        peers: Callable[[], Sequence[Membership]], changed: Callable[[], None], record: Record,
    ) -> None:
        super().__init__(spool, clock, live, changed)
        self.peers = peers
        self.record = record
        self.scope: str | None = None
        self.turns: dict[SessionId, Finished] = {}
        self.wake = asyncio.Event()
        self.request: tuple[str, asyncio.Future[str | None]] | None = None

    @override
    def finished(self, turn: Finished) -> None:
        if self.scope is None or turn.at_stop is None or not self.owns(turn):
            annotate(unnamed=turn.membership.id, reason="no negotiated naming link or live hook incarnation")
            return
        if len(self.turns) >= 64 and turn.membership.id not in self.turns:
            annotate(unnamed=turn.membership.id, reason="the naming queue is full")
            return
        self.turns[turn.membership.id] = replace(turn, closing=turn.closing[-CLOSING_SHOWN:])
        self.wake.set()

    @override
    def eligible(self, turn: Finished) -> bool:
        return self.scope is not None and turn.membership.id not in self.turns and self.owns(turn)

    def answer(self, fields: Payload) -> None:
        if fields.text("scope") != self.scope or self.request is None:
            return
        request, answer = self.request
        if fields.text("request") == request and not answer.done():
            reply = fields.optional_text("reply")
            answer.set_result(reply if reply is not None and len(reply) <= MAX_REPLY else None)

    @asynccontextmanager
    async def connected(self, scope: str, channel: HostEnd) -> AsyncGenerator[None]:
        wake: Wakes = self.wake
        sender: Sender = channel

        async def work() -> None:
            while True:
                await wake.wait()
                while self.turns:
                    turn = self.turns.pop(next(iter(self.turns)))
                    if not self.owns(turn):
                        continue
                    async def ask(context: NameContext) -> str:
                        if len(context.prompt()) > MAX_CONTEXT:
                            raise SummaryFailed("the naming context exceeds the host protocol limit")
                        request = self.clock.token(16)
                        result: asyncio.Future[str | None] = asyncio.get_running_loop().create_future()
                        self.request = request, result
                        try:
                            await sender.send(json.dumps({"kind": "judge_name", "scope": scope, "request": request,
                                                           "session_id": turn.membership.id, "context": asdict(context)}))
                            async with self.clock.timeout(NAME_TIMEOUT_SECONDS):
                                reply = await result
                        except (TimeoutError, Ended) as error:
                            raise SummaryFailed("the hub did not return a naming decision") from error
                        finally:
                            self.request = None
                        if reply is None:
                            raise SummaryFailed("the hub had no usable naming judgment")
                        return reply
                    name: AskName = ask
                    await judge_name(self.clock, turn, self, self.peers(), name, self.record, require_file=True)
                self.wake.clear()

        self.scope = scope
        try:
            async with asyncio.TaskGroup() as tasks:
                run: Coroutine[object, object, None] = work()
                worker = tasks.create_task(run)
                try:
                    yield
                finally:
                    self.scope = None
                    _ = worker.cancel()
        finally:
            self.turns.clear()
            self.wake.clear()
            self.request = None


def naming_request(fields: Payload, scope: str) -> tuple[str, NameContext]:
    request = fields.text("request")
    _ = fields.session_id()
    if fields.text("scope") != scope or not re.fullmatch(r"[a-f0-9]{32}", request):
        raise Rejected("invalid naming request for this host connection")
    body = Payload(fields.mapping("context"))
    peers = body.fields.get("beside")
    if not isinstance(peers, list):
        raise Rejected("peer names must be a list")
    beside: list[str] = []
    for peer in cast(list[object], peers):
        if not isinstance(peer, str):
            raise Rejected("each peer name must be text")
        beside.append(peer)
    context = NameContext(body.optional_text("before"), tuple(beside), body.text("closing"))
    if not context.closing or len(context.closing) > CLOSING_SHOWN or len(context.prompt()) > MAX_CONTEXT:
        raise Rejected("the host naming context exceeds its limits")
    return request, context


async def reply_to_name(
    name: Summariser | None, scope: str, request: str, context: NameContext,
    admitted: Callable[[], bool], send: Callable[[str], Awaitable[None]],
) -> None:
    reply = None
    if name is not None and admitted():
        try:
            result = await name(context.prompt())
            reply = result if len(result) <= MAX_REPLY else None
        except SummaryFailed:
            pass
    if admitted():
        try:
            await send(json.dumps({"kind": "name_decision", "scope": scope, "request": request, "reply": reply}))
        except Ended:
            pass
