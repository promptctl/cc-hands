"""macOS privacy access for the installed application."""

import ctypes
from collections.abc import Callable
from dataclasses import dataclass
from enum import IntEnum, StrEnum
from typing import cast

from hands.daemon.guidance import Page
from hands.sessions.child import Children, Ran
from hands.sessions.screen import ITERM2_BUNDLE
from hands.sessions.waitstatus import Exited
from hands.voice import eventtap


class Authorization(IntEnum):
    UNDETERMINED = 0
    RESTRICTED = 1
    DENIED = 2
    AUTHORIZED = 3


class ITermAutomation(StrEnum):
    ALLOWED = "allowed"
    DENIED = "denied"
    NEEDS_CONSENT = "needs consent"
    NOT_RUNNING = "not running"
    UNKNOWN = "unknown"

    @classmethod
    def from_status(cls, status: int) -> "ITermAutomation":
        # [LAW:parse-dont-validate] Apple Events preflight distinguishes refusal from
        # errAEEventWouldRequireUserConsent and procNotFound.
        return {0: cls.ALLOWED, -1743: cls.DENIED, -1744: cls.NEEDS_CONSENT, -600: cls.NOT_RUNNING}.get(
            status, cls.UNKNOWN
        )


class Pane(StrEnum):
    MICROPHONE = "com.apple.settings.PrivacySecurity.extension?Privacy_Microphone"
    KEY = "com.apple.settings.PrivacySecurity.extension?Privacy_ListenEvent"
    AUTOMATION = "com.apple.settings.PrivacySecurity.extension?Privacy_Automation"
    SOUND = "com.apple.Sound-Settings.extension"


@dataclass(frozen=True)
class Permissions:
    microphone: Callable[[], Authorization]
    request_microphone: Callable[[], None]
    keyboard: Callable[[], bool]
    request_keyboard: Callable[[], None]
    iterm_automation: Callable[[], ITermAutomation]
    request_iterm_automation: Callable[[], None]

    @classmethod
    def installed(cls) -> "Permissions":
        # [LAW:effects-at-boundaries] Both requests originate in this application, including the
        # keyboard request through PyObjC. Never delegate permission requests to a command.
        app = ctypes.CDLL(None)
        app.HandsBundleID.restype = ctypes.c_char_p
        if app.HandsBundleID() != b"com.promptctl.hands":
            raise OSError("Open Hands in Applications to grant access.")
        app.HandsMicStatus.restype = ctypes.c_int
        microphone = cast(Callable[[], int], app.HandsMicStatus)
        app.HandsAskMic.restype = None
        app.HandsAutomationStatus.argtypes = [ctypes.c_char_p]
        app.HandsAutomationStatus.restype = ctypes.c_int
        automation = cast(Callable[[bytes], int], app.HandsAutomationStatus)
        app.HandsAskAutomation.argtypes = [ctypes.c_char_p]
        app.HandsAskAutomation.restype = None
        request_automation = cast(Callable[[bytes], None], app.HandsAskAutomation)
        iterm = ITERM2_BUNDLE.encode()
        return cls(
            lambda: Authorization(microphone()),
            cast(Callable[[], None], app.HandsAskMic),
            eventtap.granted,
            eventtap.ask,
            lambda: ITermAutomation.from_status(automation(iterm)),
            lambda: request_automation(iterm),
        )


@dataclass(frozen=True)
class Setup:
    children: Children
    access: Permissions

    def open_settings(self, pane: Pane) -> bool:
        result = self.children.run_blocking("/usr/bin/open", f"x-apple.systempreferences:{pane}", limit=10)
        return isinstance(result, Ran) and result.ending == Exited(0)

    def settings(self, pane: Pane) -> Page:
        opened = self.open_settings(pane)
        location = {
            Pane.MICROPHONE: "Privacy & Security → Microphone",
            Pane.KEY: "Privacy & Security → Input Monitoring",
            Pane.AUTOMATION: "Privacy & Security → Automation",
            Pane.SOUND: "Sound → Input and Output",
        }[pane]
        return Page(
            "Return here after changing settings" if opened else "Open System Settings",
            f"Choose {location}. "
            + (
                "Select your devices and check the volume."
                if pane == Pane.SOUND
                else "Enable Hands. Reopen it if asked."
            ),
            "Check again",
        )
