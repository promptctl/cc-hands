"""A local result and the actions available on it."""

from collections.abc import Callable
from dataclasses import dataclass, field

@dataclass(frozen=True)
class Page:
    title: str
    detail: str
    action: str
    advance: Callable[[], "Page"] | None = None
    alternative: tuple[str, Callable[[], "Page"]] | None = None
    intent: object = field(default_factory=object, compare=False, repr=False, kw_only=True)
