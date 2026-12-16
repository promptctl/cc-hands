"""A local result and the actions available on it."""

from collections.abc import Callable
from dataclasses import dataclass

@dataclass(frozen=True)
class Page:
    title: str
    detail: str
    action: str
    advance: Callable[[], "Page"] | None = None
    alternative: tuple[str, Callable[[], "Page"]] | None = None
