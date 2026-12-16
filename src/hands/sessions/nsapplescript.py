"""AppleScript as NSAppleScript runs it: the one real adapter of `hands.sessions.applescript.AppleScript`."""

from collections.abc import Awaitable

from Foundation import NSAppleScript

from hands.sessions.applescript import ScriptError
from hands.threads import SerialThread


class NSAppleScripts:
    """Each script compiled once, on its first run, and every run on one thread of its own."""

    def __init__(self) -> None:
        # [LAW:no-shared-mutable-globals] NSAppleScript is not thread-safe: every script is compiled and run on this one
        # thread, which owns the compiled scripts, and which a stopping daemon never waits on. Compiled once, on the first
        # run: the first costs ~170 ms, the ones after it ~5 ms (measured with iTerm2 3.6).
        self._thread = SerialThread("AppleScript")
        self._compiled: dict[str, NSAppleScript] = {}

    def text(self, source: str) -> Awaitable[str | ScriptError]:
        return self._thread.settles(lambda: self._ran(source))

    def _ran(self, source: str) -> str | ScriptError:
        if source not in self._compiled:
            self._compiled[source] = NSAppleScript.alloc().initWithSource_(source)
        result, error = self._compiled[source].executeAndReturnError_(None)
        if result is None:
            return ScriptError(str(error.get("NSAppleScriptErrorMessage", error)) if error else "it gave no result")
        # [LAW:no-silent-failure] a result that is no text, as `missing value` is, is not read as text.
        if (text := result.stringValue()) is None:
            return ScriptError(f"its result is no text: {result.description()}")
        return text
