"""AppleScript, run in hands' own process for the text it answers: the port the screen asks the app in front which tab
it shows through. One real adapter, `hands.sessions.nsapplescript.NSAppleScripts`, which only a composition root builds;
every other module is handed an `AppleScript`."""

from collections.abc import Awaitable
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class ScriptError:
    """Why a script answered no text: the error it ran into, in AppleScript's own words, or a result with no text form,
    as `missing value` and a list have none."""

    message: str


class AppleScript(Protocol):
    # An Awaitable, not an `async def`: pyrefly's strict mode reads an awaited async method's type as partially unknown.
    def text(self, source: str) -> Awaitable[str | ScriptError]:
        """What the script `source` answers, as text, a number's or a boolean's as AppleScript writes it, or why it
        answered none."""
        ...
