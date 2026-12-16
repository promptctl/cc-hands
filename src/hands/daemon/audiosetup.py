"""Local microphone and keyboard access in the installed application."""

import ctypes
from collections.abc import Callable
from dataclasses import dataclass
from enum import IntEnum, StrEnum
from typing import cast

from hands.daemon.guidance import Page
from hands.sessions.child import Children, Ran
from hands.sessions.waitstatus import Exited
from hands.voice import eventtap


class Authorization(IntEnum):
    UNDETERMINED = 0
    RESTRICTED = 1
    DENIED = 2
    AUTHORIZED = 3


class Pane(StrEnum):
    MICROPHONE = "com.apple.settings.PrivacySecurity.extension?Privacy_Microphone"
    KEY = "com.apple.settings.PrivacySecurity.extension?Privacy_ListenEvent"
    SOUND = "com.apple.Sound-Settings.extension"


@dataclass(frozen=True)
class Permissions:
    microphone: Callable[[], Authorization]
    request_microphone: Callable[[], None]
    keyboard: Callable[[], bool]
    request_keyboard: Callable[[], None]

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
        return cls(
            lambda: Authorization(microphone()),
            cast(Callable[[], None], app.HandsAskMic),
            eventtap.granted,
            eventtap.ask,
        )


@dataclass(frozen=True)
class Setup:
    children: Children
    access: Permissions

    def settings(self, pane: Pane) -> Page:
        result = self.children.run_blocking("/usr/bin/open", f"x-apple.systempreferences:{pane}", limit=10)
        opened = isinstance(result, Ran) and result.ending == Exited(0)
        location = {
            Pane.MICROPHONE: "Privacy & Security → Microphone",
            Pane.KEY: "Privacy & Security → Input Monitoring",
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
