"""Submission evidence for development terminals that have no hook-aware keyboard."""

import asyncio
from asyncio import to_thread
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path

from hands.clock import Clock
from hands.core.effects import Input, Text, Type
from hands.core.events import Prompted
from hands.core.session import Session, SessionId
from hands.sessions.appended import Position
from hands.sessions.hookconfig import kept
from hands.sessions.spool import EVENTS
from hands.sessions.terminals import SubmitPrompt, Unconfirmed, Untyped


def _end(path: Path) -> Position:
    try:
        found = path.stat()
    except FileNotFoundError:
        return Position()
    except OSError as error:
        raise Untyped(f"Cannot check for earlier submissions in this terminal: {error}") from error
    return Position(found.st_size, (found.st_dev, found.st_ino))


@dataclass(frozen=True)
class _Waiting:
    generation: int
    words: str
    after: Position
    accepted: asyncio.Future[None]


class HookReceipts:
    """A development prompt is confirmed by a new record from the same run.
    The app's guarded keyboard pairs its own write with the hook before spooling.
    """

    def __init__(
        self,
        clock: Clock,
        spool: Path,
        live: Callable[[SessionId], Session | None],
        type_input: Callable[[Type[Input]], Awaitable[None]],
    ) -> None:
        self._clock = clock
        self._spool = spool
        self._live = live
        self._type = type_input
        self._waiting: dict[SessionId, _Waiting] = {}

    def submitted(self, prompt: Prompted, start: Position) -> None:
        waiting = self._waiting.get(prompt.session)
        session = self._live(prompt.session)
        if (
            waiting is not None
            and session is not None
            and session.generation == waiting.generation
            and waiting.after.file in (None, start.file)
            and start.offset >= waiting.after.offset
            and kept(prompt.text) == waiting.words
            and not waiting.accepted.done()
        ):
            waiting.accepted.set_result(None)

    async def prepare(self, effect: Type[Text]) -> SubmitPrompt:
        # [LAW:no-ambient-temporal-coupling] A reader may be several records
        # behind. Even two lines read together have distinct positions.
        after = await to_thread(_end, self._spool / f"{effect.session}{EVENTS}")

        async def send() -> None:
            session = self._live(effect.session)
            if session is None:
                raise Untyped("This session ended before the prompt was sent.")
            if effect.session in self._waiting:
                raise Untyped("Wait for the previous submission in this terminal.")
            waiting = _Waiting(
                session.generation, kept(effect.input.typed), after, asyncio.get_running_loop().create_future()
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

        return send
