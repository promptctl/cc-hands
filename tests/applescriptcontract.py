"""What hands relies on of AppleScript, as one contract held to two parties: the fake (tests/fakeapplescript.py), in
`make check` (test_applescript_contract.py), and NSAppleScript through `hands.sessions.nsapplescript.NSAppleScripts`,
outside (test_applescript_contract_nsapplescript.py). The cases are written once, here, and each of those modules runs
them against its own `scripts`, so a claim the fake makes that NSAppleScript does not keep fails the outside run.

Every script here addresses no app, so no run asks the user's consent to send an app Apple events: what iTerm2 and
Terminal answer the scripts hands sends them is held to nothing here."""

from fakeapplescript import MISSING_VALUE

from hands.sessions.applescript import AppleScript, ScriptError

# A script whose result is text; one whose result is `missing value`; one that raises an error.
TEXT = 'return "/dev/ttys003"'
MISSING = "return missing value"
RAISING = 'error "the window has no session"'


class AppleScriptContract:
    async def test_a_result_that_is_text_is_that_text(self, scripts: AppleScript) -> None:
        assert await scripts.text(TEXT) == "/dev/ttys003"

    async def test_a_result_that_is_no_text_is_an_error_saying_what_it_is(self, scripts: AppleScript) -> None:
        assert await scripts.text(MISSING) == MISSING_VALUE

    async def test_an_error_the_script_raises_is_an_error_in_its_own_words(self, scripts: AppleScript) -> None:
        assert await scripts.text(RAISING) == ScriptError("the window has no session")
