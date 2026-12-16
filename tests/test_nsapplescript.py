"""NSAppleScripts held to the Mac's AppleScript: outside, as it runs AppleScript. Its answer to a `missing value` result
is the one tests/fakeapplescript.py records. Every script here addresses no app, so no run asks the user's consent to send
an app Apple events: what iTerm2 and Terminal answer the scripts hands sends them is held to nothing here."""

import pytest
from fakeapplescript import MISSING_VALUE

from hands.sessions.applescript import ScriptError
from hands.sessions.nsapplescript import NSAppleScripts
from hands.sessions.wide import WideEvent
from hands.virtualclock import VirtualClock

pytestmark = pytest.mark.outside

# A script whose result is text; one whose result is `missing value`; one that raises an error.
TEXT = 'return "/dev/ttys003"'
MISSING = "return missing value"
RAISING = 'error "the window has no session"'


@pytest.fixture
def events() -> list[WideEvent]:
    return []


@pytest.fixture
def scripts(events: list[WideEvent]) -> NSAppleScripts:
    return NSAppleScripts(VirtualClock(), events.append)


async def test_a_result_that_is_text_is_that_text(scripts: NSAppleScripts) -> None:
    assert await scripts.text(TEXT) == "/dev/ttys003"


async def test_a_result_that_is_no_text_is_an_error_saying_what_it_is(scripts: NSAppleScripts) -> None:
    assert await scripts.text(MISSING) == MISSING_VALUE


async def test_an_error_the_script_raises_is_an_error_in_its_own_words(scripts: NSAppleScripts) -> None:
    assert await scripts.text(RAISING) == ScriptError("the window has no session")


async def test_each_run_writes_its_event_saying_how_it_ended_and_whether_it_compiled_the_script(
    scripts: NSAppleScripts, events: list[WideEvent]
) -> None:
    for source in (TEXT, TEXT, RAISING):
        await scripts.text(source)
    assert [(event.event, event.outcome, event.error, event.facts) for event in events] == [
        ("applescript.run", "ok", None, {"source": TEXT, "first_run": True}),
        ("applescript.run", "ok", None, {"source": TEXT, "first_run": False}),
        ("applescript.run", "failed", "the window has no session", {"source": RAISING, "first_run": True}),
    ]
