"""Submission evidence for development terminals that have no hook-aware keyboard."""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from hands.clock import Clock
from hands.core.effects import Input, Submission, Submitted, Type
from hands.core.session import Session, SessionId
from hands.sessions.hookconfig import kept
from hands.sessions.terminals import Unconfirmed, Untyped


@dataclass(frozen=True)
class _Waiting:
    generation: int
    words: str
    started: float
    accepted: asyncio.Future[None]


class HookReceipts:
    """One outstanding submission per development session. The installed helper
    pairs its own write with the hook directly, before the hook enters the spool.
    """

    def __init__(self, clock: Clock, type_input: Callable[[Type[Input]], Awaitable[None]]) -> None:
        self._clock = clock
        self._type = type_input
        self._waiting: dict[SessionId, _Waiting] = {}

    def submitted(self, session: Session, effect: Submitted, at: float) -> None:
        waiting = self._waiting.get(effect.session)
        if (
            waiting is not None
            and session.generation == waiting.generation
            and at >= waiting.started
            and kept(effect.words) == waiting.words
            and not waiting.accepted.done()
        ):
            waiting.accepted.set_result(None)

    async def send(self, effect: Submission, session: Session) -> None:
        # [LAW:no-ambient-temporal-coupling] A hook can beat the writer's answer.
        if effect.session in self._waiting:
            raise Untyped("Wait for the previous submission in this terminal.")
        waiting = _Waiting(
            session.generation, kept(effect.input.typed), self._clock.now(), asyncio.get_running_loop().create_future()
        )
        self._waiting[effect.session] = waiting
        try:
            await self._type(effect)
            try:
                async with self._clock.timeout(5):
                    await waiting.accepted
            except TimeoutError as error:
                raise Unconfirmed("Claude did not confirm the submitted prompt.") from error
        finally:
            del self._waiting[effect.session]
