"""The AppleScript contract (applescriptcontract.py) held to the fake: in `make check`."""

import pytest
from applescriptcontract import MISSING, RAISING, TEXT, AppleScriptContract
from fakeapplescript import MISSING_VALUE, FakeAppleScript

from hands.sessions.applescript import AppleScript, ScriptError


@pytest.fixture
def scripts() -> AppleScript:
    return FakeAppleScript(
        {TEXT: "/dev/ttys003", MISSING: MISSING_VALUE, RAISING: ScriptError("the window has no session")}
    )


class TestTheFake(AppleScriptContract):
    pass
