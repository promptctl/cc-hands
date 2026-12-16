"""AppleScript as values: each script a test runs answers as the test says, and none is run
(hands.sessions.applescript.AppleScript). tests/applescriptcontract.py holds it to NSAppleScripts."""

from collections.abc import Awaitable, Mapping

from hands.sessions.applescript import ScriptError

# What NSAppleScripts answers a script whose result is `missing value`, as iTerm2's is asked the terminal of a window
# with no session: recorded on macOS 27.3.
MISSING_VALUE = ScriptError("its result is no text: <NSAppleEventDescriptor: 'msng'>")


class FakeAppleScript:
    """Scripts that answer as `answers` says, each by its source. A script it has no answer for is the test's mistake,
    raised as one, as fakechildren.ByArguments raises on arguments it has no answer for."""

    def __init__(self, answers: Mapping[str, str | ScriptError] | None = None) -> None:
        self.answers = dict(answers or {})

    def text(self, source: str) -> Awaitable[str | ScriptError]:
        if (answer := self.answers.get(source)) is None:
            raise AssertionError(f"the test has no answer for the script {source!r}: give it in `answers`")

        async def answered() -> str | ScriptError:
            return answer

        return answered()
