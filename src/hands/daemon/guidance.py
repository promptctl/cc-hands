"""One screen and the action it offers in the serial Mac setup guide."""

from collections.abc import Callable
from dataclasses import dataclass

STOP_VOICE = "Stopping voice clears unsent drafts. Your project terminals stay open."


@dataclass(frozen=True)
class Page:
    title: str
    detail: str
    action: str
    advance: Callable[[], "Page"] | None = None
    alternative: tuple[str, Callable[[], "Page"]] | None = None
