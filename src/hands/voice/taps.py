"""Right Shift and right Command triple taps. A press can still become a shortcut until it is released."""

from dataclasses import dataclass, replace
from typing import Literal

from hands.voice.pushtotalk import (
    LONG_PRESS_SECONDS,
    CommandPressed,
    CommandReleased,
    Instant,
    KeyEvent,
    OtherInput,
    Pressed,
    Released,
    TapInterrupted,
)

# From the first press to the third.
TAP_SECONDS = 1.0
TAPS = 3

TapKey = Literal["right shift", "right command"]


@dataclass(frozen=True)
class Taps:
    """A run of presses of one key, with the last press pending until its release."""

    key: TapKey | None = None
    count: int = 0
    first: Instant = 0.0
    down: Instant | None = None


def counted(taps: Taps, event: KeyEvent) -> tuple[Taps, TapKey | None]:
    match event:
        case Pressed(at=at):
            return _pressed(taps, "right shift", at), None
        case CommandPressed(at=at):
            return _pressed(taps, "right command", at), None
        case Released(at=at):
            return _released(taps, "right shift", at)
        case CommandReleased(at=at):
            return _released(taps, "right command", at)
        case OtherInput() | TapInterrupted():
            return Taps(), None
        case _:
            return taps, None


def _pressed(taps: Taps, key: TapKey, at: Instant) -> Taps:
    if taps.key == key and taps.down is None and at - taps.first <= TAP_SECONDS:
        return Taps(key, taps.count + 1, taps.first, at)
    return Taps(key, 1, at, at)


def _released(taps: Taps, key: TapKey, at: Instant | None) -> tuple[Taps, TapKey | None]:
    if taps.key != key or taps.down is None:
        return Taps(), None
    # [LAW:no-ambient-temporal-coupling] Release can reach the loop before a delayed hold timer.
    if at is not None and at >= taps.down + LONG_PRESS_SECONDS:
        return Taps(), None
    if taps.count == TAPS:
        return Taps(), key
    return replace(taps, down=None), None
