"""Local microphone and keyboard access in the installed application's setup window."""

import asyncio
import ctypes
from collections.abc import Callable, Coroutine
from dataclasses import dataclass
from enum import IntEnum, StrEnum
from pathlib import Path
from typing import cast

from hands.client.media import Devices, Hardware
from hands.clock import Clock
from hands.daemon import cli, config, loopback
from hands.daemon.guidance import Page
from hands.daemon.loopback import Retry, Route, supervised
from hands.sessions import wide
from hands.sessions.child import Children, Ran
from hands.sessions.files import replace_whole
from hands.sessions.home import Home
from hands.sessions.payload import Rejected
from hands.sessions.waitstatus import Exited
from hands.voice import coreaudio, eventtap, portaudio, talkkey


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
class Start:
    route: Route


@dataclass(frozen=True)
class Heard:
    route: Route


@dataclass(frozen=True)
class Setup:
    home: Home
    checkpoint: Path
    desk: Path
    children: Children
    record: Callable[[wide.WideEvent], None]
    access: Permissions
    route: Callable[[], Route]
    check: Callable[[Route], None]
    review: Callable[[], Page]
    proceed: Callable[[], Page] | None = None

    def resume(self) -> Page:
        return Page(
            "Finish your voice check",
            "Continue to check microphone and talk key access for Hands. You can also review your sign-in and Terminal setup.",
            "Continue",
            self.page,
            ("Review setup", self.back),
        )

    def back(self) -> Page:
        return self.navigate(self.review, "")

    def begin(self) -> Page:
        return self.navigate(self.page, "voice")

    def navigate(self, visit: Callable[[], Page], location: str) -> Page:
        with cli.during_setup(self.children.clock, self.home, self.record) as owner:
            if owner:
                return self.busy(lambda: self.navigate(visit, location))
            # The checkpoint is just a place to return after macOS asks to quit and reopen.
            replace_whole(self.checkpoint, location, 0o600)
        return visit()

    def busy(self, retry: Callable[[], Page]) -> Page:
        return Page("Hands is busy", "Wait for voice or the other setup window to finish.", "Try again", retry)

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
            self.page,
        )

    def permission(self, pane: Pane, requested: bool) -> Page:
        if pane == Pane.MICROPHONE:
            name = "Microphone"
            detail = (
                "Hands uses the microphone for spoken requests. This check plays your voice back locally. "
                "It keeps the sample in memory only and discards it after playback."
            )
        else:
            name = "Input Monitoring"
            detail = (
                "Hands needs Input Monitoring to hear right Shift in any app. It checks for other keys to tell "
                "typing from a hold. It doesn’t save keystrokes or what you type."
            )
        if requested:
            return Page(
                f"Check {name} for Hands",
                f"{detail}\n\nAllow Hands in Privacy & Security. If macOS asks you to quit, reopen Hands from Applications. "
                "You can also close setup and return later.",
                "Check again",
                lambda: self.page(recheck=pane),
                ("Open Settings", lambda: self.settings(pane)),
            )
        return Page(
            f"Allow {name} for Hands",
            f"{detail}\n\nChoose Hands when macOS asks. You can decline and reopen Hands later.",
            f"Request {name}",
            lambda: self.page(pane),
        )

    def page(self, action: Pane | Start | Heard | None = None, *, recheck: Pane | None = None) -> Page:
        clock = self.children.clock
        with wide.unit("setup.audio", self.record, wide.begun(clock)):
            try:
                with cli.during_setup(clock, self.home, self.record) as owner:
                    if owner:
                        return self.busy(self.page)
                    wide.annotate(stage="microphone")
                    status = self.access.microphone()
                    if status == Authorization.UNDETERMINED and action == Pane.MICROPHONE:
                        self.access.request_microphone()
                        status = self.access.microphone()
                    if status != Authorization.AUTHORIZED:
                        return self.permission(
                            Pane.MICROPHONE,
                            status != Authorization.UNDETERMINED or Pane.MICROPHONE in (action, recheck),
                        )
                    wide.annotate(stage="keyboard")
                    if not self.access.keyboard():
                        if action == Pane.KEY:
                            self.access.request_keyboard()
                        if not self.access.keyboard():
                            return self.permission(Pane.KEY, Pane.KEY in (action, recheck))
                    wide.annotate(stage="devices")
                    current = self.route()
                    if isinstance(action, (Start, Heard)) and current != action.route:
                        raise Retry("Your audio devices changed. Check them before trying again.")
                    if isinstance(action, Start):
                        return self.listen(current)
                    if not isinstance(action, Heard):
                        return Page(
                            "Hear your own voice",
                            f"Microphone   {current.microphone.name}\nOutput   {current.speaker.name}\n\n"
                            "Start the check and hold right Shift alone. At “Speak now”, say a few words and release. "
                            "Hands plays them back and discards the recording. Nothing goes to Claude.\n\n"
                            "After setup, Hands transcribes speech on this Mac. Claude receives the words and session "
                            "context it needs. Run hands recall to review recent exchanges.\n\n"
                            f"Hands saves audio in {self.home.clips.relative_to(self.home.root)} and history in "
                            f"{self.home.audit.relative_to(self.home.root)} under\n{self.home.root}",
                            "Start check",
                            lambda: self.page(Start(current)),
                            ("Sound settings", lambda: self.settings(Pane.SOUND)),
                        )
                    wide.annotate(stage="confirmed")
            except Retry as error:
                return self.retry(str(error))
            except (OSError, RuntimeError, Rejected, ValueError) as error:
                wide.annotate(reason=type(error).__name__)
                return self.retry("Check access to Hands settings and the selected sound devices.")
        if self.proceed:
            return self.proceed()
        return Page(
            "Voice check complete",
            "You confirmed the playback. The recording has been discarded.",
            "Check again",
            self.page,
            ("Review setup", self.back),
        )

    def listen(self, route: Route) -> Page:
        wide.annotate(stage="ownership")
        claim = cli.during_setup(self.children.clock, talkkey.DeskAudio(self.desk), self.record)
        with claim as busy, talkkey.ownership(self.desk) as owned:
            if busy or not owned:
                resource = "audio" if busy else "right Shift"
                return self.retry(f"Another Hands installation is using {resource}. Stop it normally and try again.")
            wide.annotate(stage="recording")
            self.check(route)
        wide.annotate(stage="played")
        # Return is bound to the primary button. A stray key must never confirm playback.
        return Page(
            "Did you hear yourself?",
            f"Confirm only if you heard your phrase clearly on {route.speaker.name}. "
            "The check recording has already been discarded. To change devices, try again.",
            "Try again",
            self.page,
            ("I heard myself", lambda: self.page(Heard(route))),
        )

    def retry(self, reason: str) -> Page:
        wide.fail(reason)
        return Page(
            "Voice check incomplete",
            reason,
            "Try again",
            self.page,
            ("Sound settings", lambda: self.settings(Pane.SOUND)),
        )


def devices(
    clock: Clock,
    route: Route,
    active: Callable[[], bool],
    open_audio: Callable[[], portaudio.Lists] = cli.open_portaudio,
) -> Devices:
    """Select the exact PortAudio endpoints before a single sample can be played."""
    audio = open_audio()

    def index(name: str, channels: portaudio.Channels) -> int:
        matches = [i for i, device in portaudio.named(audio, channels) if device == name]
        if len(matches) != 1:
            raise Retry("Choose a connected device with a unique name in Sound settings.")
        return matches[0]

    try:
        return Devices(
            clock,
            cast(Hardware, audio),
            microphone=index(route.microphone.name, "maxInputChannels"),
            speaker=index(route.speaker.name, "maxOutputChannels"),
            active=active,
        )
    except BaseException:
        audio.terminate()
        raise


def setup(
    home: Home,
    checkpoint: Path,
    children: Children,
    record: Callable[[wide.WideEvent], None],
    progress: loopback.Progress,
    review: Callable[[], Page],
    proceed: Callable[[], Page] | None = None,
) -> Setup:
    app = ctypes.CDLL(None)
    app.HandsChecking.restype = ctypes.c_bool
    checking = cast(Callable[[], bool], app.HandsChecking)
    clock = children.clock

    def route() -> Route:
        return loopback.selected(
            config.load(home).config.devices,
            coreaudio.hardware(),
            lambda device, output: coreaudio.endpoint(device, output=output),
            coreaudio.muted,
        )

    def current() -> Route:
        work: Coroutine[object, object, Route] = supervised(clock, checking, progress, lambda _: route())
        return asyncio.run(work)

    def check(expected: Route) -> None:
        def run(operation: loopback.Operation) -> None:
            trial = loopback.Trial(
                clock,
                route,
                lambda chosen, active: devices(clock, chosen, active),
                operation.report,
            )
            trial.check(expected, operation)

        work: Coroutine[object, object, None] = supervised(clock, checking, progress, run)
        asyncio.run(work)

    return Setup(
        home,
        checkpoint,
        home.root,
        children,
        record,
        Permissions.installed(),
        current,
        check,
        review,
        proceed,
    )
