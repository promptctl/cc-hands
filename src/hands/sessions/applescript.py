"""AppleScript, run for the text it answers: the port hands asks an app through by Apple events. One real adapter,
`hands.sessions.nsapplescript.NSAppleScripts`, which only a composition root builds; every other module is handed an
`AppleScript`."""

from collections.abc import Awaitable
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class ScriptError:
    """Why a script answered no text: the error it ran into, in AppleScript's own words, or a result that is not text,
    as `missing value` is."""

    message: str


class AppleScript(Protocol):
    def text(self, source: str) -> Awaitable[str | ScriptError]:
        """What the script `source` answers, as text, or why it answered none."""
        ...
