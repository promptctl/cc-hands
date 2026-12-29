"""Confirm drafts through a paired Fritter receipt or new evidence in Claude's hook log or transcript."""

import asyncio
from asyncio import to_thread
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path

from hands.clock import Clock
from hands.core.effects import Fritter, Input, Text, Type
from hands.core.events import Prompted
from hands.core.session import Membership, Session, SessionId
from hands.core.turn import Asked
from hands.sessions.appended import Position, appended
from hands.sessions.hookconfig import kept
from hands.sessions.payload import Rejected
from hands.sessions.spool import EVENTS, Heard, parse_record
from hands.sessions.terminals import OrdinaryFritter, PromptWriter, SubmitPrompt, Unconfirmed, Untyped
from hands.sessions.transcript import edge_of, turn_record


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


def _matches(path: Path, line: bytes, member: Membership, words: str) -> bool:
    try:
        if path == member.transcript:
            record = turn_record(line)
            if record is None or record.optional_text("sessionId") != member.id:
                return False
            opening = edge_of(record, False)
            return isinstance(opening, Asked) and kept(opening.text) == words
        event = parse_record(path.parent, line)
        return (
            isinstance(event, Heard)
            and event.pid == member.pid
            and event.hook.session_id() == member.id
            and event.hook.text("hook_event_name") == "UserPromptSubmit"
            and kept(event.hook.text("prompt")) == words
        )
    except Rejected:
        return False


def _accepted(positions: dict[Path, Position], member: Membership, words: str) -> bool:
    for path, after in list(positions.items()):
        try:
            update = appended(path, after)
        except FileNotFoundError:
            continue
        except OSError:
            del positions[path]
            continue
        if update.restarted:
            del positions[path]
            continue
        if any(_matches(path, line, member, words) for line in update.lines):
            return True
        positions[path] = update.at
    return False


@dataclass(frozen=True)
class AppReceipts:
    clock: Clock
    spool: Path
    live: Callable[[SessionId], Session | None]
    type_input: Callable[[Type[Input]], Awaitable[None]]
    fritters: PromptWriter

    async def prepare(self, effect: Type[Text]) -> SubmitPrompt:
        if isinstance(effect.writer, Fritter):
            try:
                return await self.fritters.prepare(effect)
            except OrdinaryFritter:
                # Only discovery of the original protocol can switch the receipt source. Never retry a write.
                pass
        current = self.live(effect.session)
        if current is None:
            raise Untyped("This session ended before the prompt was sent.")
        member = current.membership
        words = kept(effect.input.typed)
        # Observe just this dispatch. The usual plugin's spool belongs to its own reader.
        events = member.ordinary.events if member.ordinary else self.spool / f"{member.id}{EVENTS}"
        positions = {path: await to_thread(_end, path) for path in (events, member.transcript)}

        async def send() -> None:
            await self.type_input(effect)
            try:
                async with self.clock.timeout(5):
                    while positions:
                        now = self.live(member.id)
                        if now is None or now.generation != current.generation or now.membership.pid != member.pid:
                            break
                        # Claude may write its first turn under a worktree. Follow a rename with the same file offset.
                        latest = now.membership
                        if latest.transcript != member.transcript and member.transcript in positions:
                            positions[latest.transcript] = positions.pop(member.transcript)
                        matched = await to_thread(_accepted, positions, latest, words)
                        after = self.live(member.id)
                        if matched and after is not None and after.generation == current.generation:
                            return
                        await self.clock.sleep(0.05)
            except TimeoutError:
                pass
            raise Unconfirmed("Claude did not confirm the submitted prompt.")

        return send
