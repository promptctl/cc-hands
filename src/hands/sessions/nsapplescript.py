"""AppleScript as NSAppleScript runs it: the one real adapter of `hands.sessions.applescript.AppleScript`."""

from collections.abc import Awaitable, Callable

from Foundation import NSAppleScript

from hands.clock import Clock
from hands.sessions import wide
from hands.sessions.applescript import ScriptError
from hands.threads import SerialThread


class NSAppleScripts:
    """Each script compiled once, on its first run, and every run on one thread of its own, which writes the run's
    `applescript.run` event through `emit`, timed on `clock`."""

    def __init__(self, clock: Clock, emit: Callable[[wide.WideEvent], None]) -> None:
        # [LAW:no-shared-mutable-globals] NSAppleScript is not thread-safe: every script is compiled and run on this one
        # thread, which owns the compiled scripts, and which a stopping daemon never waits on. Compiled once, on the first
        # run: the first costs ~170 ms, the ones after it ~5 ms (measured with iTerm2 3.6).
        self._thread = SerialThread("AppleScript")
        self._compiled: dict[str, NSAppleScript] = {}
        self._clock = clock
        self._emit = emit

    def text(self, source: str) -> Awaitable[str | ScriptError]:
        # Begun here, on the loop, as a part of whatever unit of work is open where it is asked: the thread the script
        # runs on has none open.
        began = wide.begun(self._clock)
        return self._thread.settles(lambda: self._run(source, began))

    def _run(self, source: str, began: wide.Begun) -> str | ScriptError:
        """[LAW:nothing-unseen] the one `applescript.run` event each run writes, however it ends: the script, and whether
        this is its first run, the one that compiles it."""
        facts: dict[str, wide.Fact] = {"source": source, "first_run": source not in self._compiled}
        try:
            answered = self._ran(source)
        except BaseException as raised:
            wide.ended("applescript.run", self._emit, began, raised, **facts)
            raise
        failure = answered.message if isinstance(answered, ScriptError) else None
        wide.ended("applescript.run", self._emit, began, None, failure, **facts)
        return answered

    def _ran(self, source: str) -> str | ScriptError:
        # Apple's header has initWithSource: answer nil where it makes no script.
        if (script := self._compiled.get(source) or NSAppleScript.alloc().initWithSource_(source)) is None:
            return ScriptError("NSAppleScript made no script of it")
        self._compiled[source] = script
        result, error = script.executeAndReturnError_(None)
        if result is None:
            return ScriptError(str(error.get("NSAppleScriptErrorMessage", error)) if error else "it gave no result")
        # [LAW:no-silent-failure] a result with no text form, as `missing value` and a list have none, is not read as
        # text: stringValue gives none for it, where it gives a number's or a boolean's text.
        if (text := result.stringValue()) is None:
            return ScriptError(f"its result is no text: {result.description()}")
        return text
