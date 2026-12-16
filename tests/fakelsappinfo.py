"""lsappinfo as values: the real tool's answers to the commands hands' read of the screen runs
(hands.sessions.launchservices), each recorded on the macOS release its comment names, with the app in front it was
recorded with. lsappinfocontract.py holds every recording here to the real lsappinfo."""

from dataclasses import dataclass

from fakechildren import ByArguments, exited
from lsappinfocontract import UNKNOWN

from hands.sessions.launchservices import Launched

LSAPPINFO = "/usr/bin/lsappinfo"
# The fields hands asks of an app, before -long and the app's serial.
ASKED = ("info", "-only", "pid", "-only", "bundleid", "-only", "name")

# lsappinfo on macOS 27.3 answers the fields asked of a serial no app has with nothing, and exits 0.
NO_APP_ON_27_3 = {(*ASKED, "-long", UNKNOWN): exited(0)}


@dataclass(frozen=True)
class InFront:
    """lsappinfo as it answered with `app` in front."""

    lsappinfo: ByArguments
    app: Launched


CHATGPT = "ASN:0x0-0x3d03d:"
# lsappinfo on macOS 27.3 with ChatGPT in front: what it answers `front`, and the fields asked, with -long and without.
CHATGPT_IN_FRONT = InFront(
    ByArguments(
        {
            ("front",): exited(0, f"{CHATGPT}\n".encode()),
            (*ASKED, "-long", CHATGPT): exited(
                0,
                b'"CFBundleIdentifier"="com.openai.codex"\n"LSASN"=ASN:0x0-0x3d03d:\n"LSDisplayName"="ChatGPT"\n"pid"=1434\n',
            ),
            (*ASKED, CHATGPT): exited(
                0,
                b'"ChatGPT" ASN:0x0-0x3d03d: (in front) \n    bundleID="com.openai.codex"\n    bundle path=[ NULL ] \n    executable path=[ NULL ] \n    pid = 1434 !cgsConnection !signalled type=[ NULL ]  flavor=[ NULL ]  Version=[ NULL ]  Arch=!!none \n\n',
            ),
            **NO_APP_ON_27_3,
        }
    ),
    Launched(1434, "com.openai.codex", "ChatGPT"),
)

ITERM2 = "ASN:0x0-0x40040:"
# lsappinfo on macOS 27.3, recorded 2026-12-15, with iTerm2 in front: `front` answers the serial its fields' LSASN gives.
ITERM2_IN_FRONT = InFront(
    ByArguments(
        {
            ("front",): exited(0, f"{ITERM2}\n".encode()),
            (*ASKED, "-long", ITERM2): exited(
                0,
                b'"CFBundleIdentifier"="com.googlecode.iterm2"\n"LSASN"=ASN:0x0-0x40040:\n"LSDisplayName"="iTerm2"\n"pid"=1436\n',
            ),
            **NO_APP_ON_27_3,
        }
    ),
    Launched(1436, "com.googlecode.iterm2", "iTerm2"),
)

TERMINAL = "ASN:0x0-0x2757755:"
# lsappinfo on macOS 27.3, recorded 2026-12-15, with Terminal running behind the app in front, so as not to take the
# keyboard from the Mac's user: its fields as recorded, and `front` answering its serial in the form its LSASN gives.
TERMINAL_IN_FRONT = InFront(
    ByArguments(
        {
            ("front",): exited(0, f"{TERMINAL}\n".encode()),
            (*ASKED, "-long", TERMINAL): exited(
                0,
                b'"CFBundleIdentifier"="com.apple.Terminal"\n"LSASN"=ASN:0x0-0x2757755:\n"LSDisplayName"="Terminal"\n"pid"=77194\n',
            ),
            **NO_APP_ON_27_3,
        }
    ),
    Launched(77194, "com.apple.Terminal", "Terminal"),
)
