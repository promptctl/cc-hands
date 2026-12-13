"""Client recognition settles the hub clip opened by the same call's physical press."""

import asyncio
from dataclasses import dataclass

from hands.voice.voiceturn import TurnId


@dataclass
class Gesture:
    turn: TurnId
    press: int
    words: asyncio.Future[str | None]
    clip: int | None = None
    released: bool = False


class ClientRecognition:
    def __init__(self) -> None:
        self._turns: dict[int, Gesture] = {}

    def pressed(self, turn: TurnId, press: int) -> None:
        # Bound pending decodes even if a peer keeps opening turns and never sends the words.
        if len(self._turns) >= 8:
            self.discard(next(iter(self._turns)))
        self._turns[turn] = Gesture(turn, press, asyncio.get_running_loop().create_future())

    def opened(self, turn: int, clip: int) -> None:
        if (gesture := self._turns.get(turn)) is not None:
            gesture.clip = clip

    def released(self, turn: TurnId) -> None:
        if (gesture := self._turns.get(turn)) is not None:
            gesture.released = True

    def ended(self, turn: TurnId) -> None:
        if (gesture := self._turns.get(turn)) is not None and not gesture.released:
            self.discard(turn)

    def discard(self, turn: int) -> None:
        gesture = self._turns.pop(turn, None)
        if gesture is not None and not gesture.words.done():
            gesture.words.set_result(None)

    def clear(self) -> None:
        for turn in tuple(self._turns):
            self.discard(turn)

    def completed(self, press: int, clip: int, text: str | None) -> None:
        for gesture in self._turns.values():
            if gesture.press == press and gesture.clip == clip and gesture.released and not gesture.words.done():
                gesture.words.set_result(text)
                return

    async def words(self, clip: int) -> str | None:
        gesture = next((entry for entry in self._turns.values() if entry.clip == clip), None)
        if gesture is None:
            return None
        try:
            return await gesture.words
        finally:
            self.discard(gesture.turn)
