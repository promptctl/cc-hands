"""What lsappinfo's answers say is in front, read as lsappinfo writes them. Each answer here is the real tool's to the
command `launched` reads, on the macOS release its test id names. The real lsappinfo's test is
test_launchservices_lsappinfo.py."""

import pytest
from fakechildren import ByArguments, FakeChildren, exited

from hands.core.front import FrontUnread
from hands.sessions.launchservices import Launched, launched, launched_in_front, serial_of
from hands.virtualclock import VirtualClock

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
# lsappinfo on macOS 27.3 with ChatGPT in front: what it answers `front`, and the fields asked, with -long and without.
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
    }
)


async def test_the_app_in_front_is_read_from_lsappinfo_as_macos_27_3_answers() -> None:
    children = FakeChildren(VirtualClock(), {"/usr/bin/lsappinfo": ON_27_3})
    assert await launched_in_front(children) == Launched(1434, "com.openai.codex", "ChatGPT")
