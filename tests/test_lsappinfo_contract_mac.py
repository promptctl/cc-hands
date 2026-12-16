"""The lsappinfo contract (lsappinfocontract.py) held to the real lsappinfo of the Mac it runs on, with AppKit as the
second reader of LaunchServices: outside."""

import AppKit
import pytest
from conftest import spawned_on
from lsappinfocontract import LsappinfoContract

from hands.clock import SYSTEM
from hands.sessions.child import Children

pytestmark = pytest.mark.outside


class Mac:
    """The Mac's lsappinfo, and AppKit's names for its running apps."""

    def __init__(self) -> None:
        self.children: Children = spawned_on(SYSTEM)

    def known(self, pid: int) -> tuple[str | None, str | None] | None:
        app = AppKit.NSRunningApplication.runningApplicationWithProcessIdentifier_(pid)
        return None if app is None else (app.bundleIdentifier(), app.localizedName())


@pytest.fixture
def world() -> Mac:
    return Mac()


class TestTheMac(LsappinfoContract):
    pass
