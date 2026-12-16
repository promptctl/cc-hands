"""What is in front, as LaunchServices reads it from lsappinfo's answers and the app in front's AppleScript. Each
lsappinfo answer here is the real tool's to the command it is keyed by, on the macOS release its name or test id names:
lsappinfocontract.py holds them to the real lsappinfo, and applescriptcontract.py holds the fake AppleScript to
NSAppleScript."""

import asyncio
import os
from collections.abc import Mapping
from pathlib import Path

import pytest
from fakeapplescript import MISSING_VALUE, FakeAppleScript
from fakechildren import NOT_THERE, ByArguments, FakeChildren, Hung, Program, exited
from lsappinfocontract import UNKNOWN, LsappinfoContract

from hands.core.front import FrontUnread
from hands.sessions.applescript import ScriptError
from hands.sessions.child import Children
from hands.sessions.launchservices import Launched, LaunchServices, launched, serial_of
from hands.sessions.screen import FrontApp, FrontTab
from hands.virtualclock import VirtualClock

LSAPPINFO = "/usr/bin/lsappinfo"

SERIAL = "ASN:0x0-0x3d03d:"


def test_the_app_in_front_is_the_serial_lsappinfo_names_and_none_is_when_it_names_none() -> None:
    assert serial_of(f"{SERIAL}\n") == SERIAL
    assert serial_of("\n") == FrontUnread("no app is in front: lsappinfo said ''")


@pytest.mark.parametrize(
    ("answer", "app"),
    [
        pytest.param(
            '"CFBundleIdentifier"="com.anthropic.claudefordesktop"\n"LSASN"=ASN:0x0-0x39039:\n"LSDisplayName"="Claude"\n"pid"=1407\n',
            Launched(1407, "com.anthropic.claudefordesktop", "Claude"),
            id="macOS 27.3",
        ),
        pytest.param(
            '"LSASN"=ASN:0x0-0x9009:\n"LSDisplayName"="universalaccessd"\n"pid"=1010\n',
            Launched(1010, None, "universalaccessd"),
            id="macOS 27.3, no bundle",
        ),
        pytest.param(
            '"CFBundleIdentifier"="local.probe.quote"\n"LSASN"=ASN:0x0-0x16ee6ed:\n"LSDisplayName"="Say "hi" now"\n"pid"=37574\n',
            Launched(37574, "local.probe.quote", 'Say "hi" now'),
            id="macOS 27.3, quotes in its name",
        ),
        pytest.param(
            '"pid"=339\n"CFBundleIdentifier"="com.apple.finder"\n"LSDisplayName"="Finder"\n',
            Launched(339, "com.apple.finder", "Finder"),
            id="macOS 15.8.3",
        ),
        pytest.param(
            '"pid"=331\n"CFBundleIdentifier"=[ NULL ] \n"LSDisplayName"="universalaccessd"\n',
            Launched(331, None, "universalaccessd"),
            id="macOS 15.8.3, no bundle",
        ),
        pytest.param(
            '"pid"=1035\n"CFBundleIdentifier"="local.probe.quote"\n"LSDisplayName"="Say "hi" now"\n',
            Launched(1035, "local.probe.quote", 'Say "hi" now'),
            id="macOS 15.8.3, quotes in its name",
        ),
    ],
)
def test_an_app_is_its_pid_bundle_and_name_and_one_with_no_bundle_is_still_named(answer: str, app: Launched) -> None:
    assert launched(SERIAL, answer) == app


@pytest.mark.parametrize(
    "gone",
    [
        pytest.param("", id="macOS 27.3"),
        pytest.param('"pid"=[ NULL ] \n"CFBundleIdentifier"=[ NULL ] \n"LSDisplayName"=[ NULL ] \n', id="macOS 15.8.3"),
    ],
)
def test_an_app_gone_since_it_was_named_in_front_is_left_unread(gone: str) -> None:
    # lsappinfo answers a serial it no longer knows with no value for any field asked, and exits 0.
    assert launched(SERIAL, gone) == FrontUnread(f"lsappinfo did not say which app {SERIAL} is: {gone!r}")


ASKED = ("info", "-only", "pid", "-only", "bundleid", "-only", "name")
# lsappinfo on macOS 27.3 with ChatGPT in front: what it answers `front`, the fields asked, with -long and without, and
# the fields asked of a serial no app has.
ON_27_3 = ByArguments(
    {
        ("front",): exited(0, f"{SERIAL}\n".encode()),
        (*ASKED, "-long", SERIAL): exited(
            0,
            b'"CFBundleIdentifier"="com.openai.codex"\n"LSASN"=ASN:0x0-0x3d03d:\n"LSDisplayName"="ChatGPT"\n"pid"=1434\n',
        ),
        (*ASKED, SERIAL): exited(
            0,
            b'"ChatGPT" ASN:0x0-0x3d03d: (in front) \n    bundleID="com.openai.codex"\n    bundle path=[ NULL ] \n    executable path=[ NULL ] \n    pid = 1434 !cgsConnection !signalled type=[ NULL ]  flavor=[ NULL ]  Version=[ NULL ]  Arch=!!none \n\n',
        ),
        (*ASKED, "-long", UNKNOWN): exited(0),
    }
)


class Recorded:
    """lsappinfo as ON_27_3 records it, and the app it was recorded with in front."""

    def __init__(self) -> None:
        self.children: Children = FakeChildren(VirtualClock(), {LSAPPINFO: ON_27_3})

    def known(self, pid: int) -> tuple[str | None, str | None] | None:
        return {1434: ("com.openai.codex", "ChatGPT")}.get(pid)


@pytest.fixture
def world() -> Recorded:
    return Recorded()


class TestTheRecording(LsappinfoContract):
    pass


ITERM2 = "ASN:0x0-0x40040:"
# lsappinfo on macOS 27.3, recorded 2026-12-15, with iTerm2 named in front: `front` answers the serial its fields' LSASN
# gives, as it did for Safari in front that day.
ITERM2_IN_FRONT = ByArguments(
    {
        ("front",): exited(0, f"{ITERM2}\n".encode()),
        (*ASKED, "-long", ITERM2): exited(
            0,
            b'"CFBundleIdentifier"="com.googlecode.iterm2"\n"LSASN"=ASN:0x0-0x40040:\n"LSDisplayName"="iTerm2"\n"pid"=1436\n',
        ),
    }
)
# The script iTerm2 is asked which terminal its front tab shows.
ITERM2_TAB = (
    'with timeout of 2 seconds\ntell application id "com.googlecode.iterm2" to tty of current session of current window\n'
    "end timeout"
)


def screen(lsappinfo: Program, scripts: Mapping[str, str | ScriptError] | None = None) -> LaunchServices:
    """The screen, read from `lsappinfo` and from apps whose scripts answer as `scripts` says: one asked a script it
    has no answer for fails the test."""
    return LaunchServices(FakeChildren(VirtualClock(), {LSAPPINFO: lsappinfo}), FakeAppleScript(scripts))


async def test_an_app_that_cannot_be_asked_which_tab_is_in_front_is_the_app_lsappinfo_names() -> None:
    assert await screen(ON_27_3).front() == FrontApp(1434, "ChatGPT")


async def test_an_app_that_can_be_asked_shows_the_terminal_its_front_tab_names(tmp_path: Path) -> None:
    # /dev/null stands for the terminal: a device on whatever Mac the test runs on.
    assert await screen(ITERM2_IN_FRONT, {ITERM2_TAB: "/dev/null"}).front() == FrontTab(
        "iTerm2", os.stat("/dev/null").st_rdev
    )
    # A terminal closed since the app named it shows nothing.
    assert await screen(ITERM2_IN_FRONT, {ITERM2_TAB: str(tmp_path / "ttys003")}).front() == FrontTab("iTerm2", None)


async def test_an_app_that_names_no_terminal_that_can_be_read_leaves_the_front_unread() -> None:
    answered: list[tuple[str | ScriptError, FrontUnread]] = [
        # A window with no session.
        (
            MISSING_VALUE,
            FrontUnread(
                "iTerm2 did not say which tab is in front: its result is no text: <NSAppleEventDescriptor: 'msng'>"
            ),
        ),
        # hands not allowed to ask.
        (
            ScriptError("Not authorized to send Apple events to iTerm2."),
            FrontUnread("iTerm2 did not say which tab is in front: Not authorized to send Apple events to iTerm2."),
        ),
        # A terminal that cannot be read.
        (
            "/dev/null/ttys003",
            FrontUnread(
                "the terminal iTerm2 named its front tab's could not be read: [Errno 20] Not a directory: '/dev/null/ttys003'"
            ),
        ),
    ]
    assert [await screen(ITERM2_IN_FRONT, {ITERM2_TAB: answer}).front() for answer, _ in answered] == [
        unread for _, unread in answered
    ]


async def test_an_app_gone_since_lsappinfo_named_it_in_front_leaves_the_front_unread() -> None:
    # lsappinfo on macOS 27.3 answers a serial no app has with nothing, and exits 0.
    gone = ByArguments({("front",): exited(0, f"{SERIAL}\n".encode()), (*ASKED, "-long", SERIAL): exited(0)})
    assert await screen(gone).front() == FrontUnread(f"lsappinfo did not say which app {SERIAL} is: ''")


async def test_an_lsappinfo_that_fails_leaves_the_front_unread_saying_which_run_and_how() -> None:
    refused = exited(1, err=b"lsappinfo: could not connect to launchservicesd\n")
    failing: list[tuple[Program, FrontUnread]] = [
        (refused, FrontUnread("/usr/bin/lsappinfo front exited 1: lsappinfo: could not connect to launchservicesd")),
        (NOT_THERE, FrontUnread("/usr/bin/lsappinfo front could not be started: No such file or directory")),
        (
            ByArguments({("front",): exited(0, f"{SERIAL}\n".encode()), (*ASKED, "-long", SERIAL): refused}),
            FrontUnread(
                f"/usr/bin/lsappinfo {' '.join(ASKED)} -long {SERIAL} exited 1: lsappinfo: could not connect to launchservicesd"
            ),
        ),
    ]
    assert [await screen(lsappinfo).front() for lsappinfo, _ in failing] == [unread for _, unread in failing]


async def test_an_lsappinfo_that_never_answers_is_given_up_on_at_two_seconds() -> None:
    clock = VirtualClock()
    front = asyncio.ensure_future(LaunchServices(FakeChildren(clock, {LSAPPINFO: Hung()}), FakeAppleScript()).front())
    await clock.sleeping(2.0)
    clock.advance(2.0)
    assert await front == FrontUnread("/usr/bin/lsappinfo front was killed with SIGKILL, because it ran past 2.0s")
