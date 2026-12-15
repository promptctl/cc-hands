"""What lsappinfo's answers say is in front, read as lsappinfo writes them. Each answer to `-all info -only pid -only
bundleid -only name` here is the real tool's, on the macOS release its test id names. The real lsappinfo's test is
test_launchservices_lsappinfo.py."""

import pytest

from hands.core.front import FrontUnread
from hands.sessions.launchservices import Launched, launched, serial_of

SERIAL = "ASN:0x0-0x3d03d:"


def test_the_app_in_front_is_the_serial_lsappinfo_names_and_none_is_when_it_names_none() -> None:
    assert serial_of(f"{SERIAL}\n") == SERIAL
    assert serial_of("\n") == FrontUnread("no app is in front: lsappinfo said ''")


@pytest.mark.parametrize(
    ("answer", "app"),
    [
        pytest.param(
            '{ "CFBundleIdentifier"="com.openai.codex", "LSASN"=ASN:0x0-0x3d03d:, "LSDisplayName"="ChatGPT", "pid"=1434 }\n---\n',
            Launched(1434, "com.openai.codex", "ChatGPT"),
            id="macOS 27.3",
        ),
        pytest.param(
            '{ "LSASN"=ASN:0x0-0x9009:, "LSDisplayName"="universalaccessd", "pid"=1010 }\n---\n',
            Launched(1010, None, "universalaccessd"),
            id="macOS 27.3, no bundle",
        ),
        pytest.param(
            '"pid"=316\n"CFBundleIdentifier"="com.apple.finder"\n"LSDisplayName"="Finder"\n',
            Launched(316, "com.apple.finder", "Finder"),
            id="macOS 15.8.3",
        ),
        pytest.param(
            '"pid"=307\n"CFBundleIdentifier"=[ NULL ] \n"LSDisplayName"="universalaccessd"\n',
            Launched(307, None, "universalaccessd"),
            id="macOS 15.8.3, no bundle",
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
