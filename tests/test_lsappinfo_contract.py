"""The lsappinfo contract (lsappinfocontract.py) held to every recording of lsappinfo's answers (fakelsappinfo.py), with
the app each was recorded with in front as the second reader: in `make check`."""

import pytest
from fakechildren import FakeChildren
from fakelsappinfo import CHATGPT_IN_FRONT, ITERM2_IN_FRONT, LSAPPINFO, TERMINAL_IN_FRONT, InFront
from lsappinfocontract import LsappinfoContract

from hands.sessions.child import Children
from hands.virtualclock import VirtualClock


class Recorded:
    """lsappinfo as `recording` answered, and the app it was recorded with in front."""

    def __init__(self, recording: InFront) -> None:
        self.children: Children = FakeChildren(VirtualClock(), {LSAPPINFO: recording.lsappinfo})
        self._app = recording.app

    def known(self, pid: int) -> tuple[str | None, str | None] | None:
        return {self._app.pid: (self._app.bundle, self._app.name)}.get(pid)


class TestChatGPTInFront(LsappinfoContract):
    @pytest.fixture
    def world(self) -> Recorded:
        return Recorded(CHATGPT_IN_FRONT)


class TestITerm2InFront(LsappinfoContract):
    @pytest.fixture
    def world(self) -> Recorded:
        return Recorded(ITERM2_IN_FRONT)


class TestTerminalInFront(LsappinfoContract):
    @pytest.fixture
    def world(self) -> Recorded:
        return Recorded(TERMINAL_IN_FRONT)
