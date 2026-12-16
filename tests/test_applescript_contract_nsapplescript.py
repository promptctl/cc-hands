"""The AppleScript contract (applescriptcontract.py) held to NSAppleScript, through NSAppleScripts: outside, as it runs
the Mac's AppleScript."""

import pytest
from applescriptcontract import AppleScriptContract

from hands.sessions.applescript import AppleScript
from hands.sessions.nsapplescript import NSAppleScripts

pytestmark = pytest.mark.outside


@pytest.fixture
def scripts() -> AppleScript:
    return NSAppleScripts()


class TestNSAppleScripts(AppleScriptContract):
    pass
