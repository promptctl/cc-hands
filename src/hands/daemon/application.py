"""The voice service status and actions presented by the resident Mac app."""

import threading
from collections.abc import Awaitable, Callable
from concurrent.futures import Executor, Future
from dataclasses import dataclass, field
from enum import IntEnum
from typing import TypeGuard

from hands.daemon import account, audiosetup, indicator, service
from hands.daemon.connectphone import Code
from hands.daemon.diagnostics import Inspection
from hands.daemon.guidance import Page
from hands.daemon.operations import Cancellation
from hands.daemon.starting import Remedy
from hands.sessions import audit, heartbeat, wide
from hands.voice import talkkey

# The follow-up window, in the listening modes it opens in: off and the wake word (`hands.voice.desk`).
_ANSWER = "After Hands asks you something, you can just answer for five seconds."


class Action(IntEnum):
    OPEN = 0
    POLL = 3
    SHOW = 4
    TERMINAL = 5
    QUIT = 6
    HELP = 7
    PHONE = 8
    SAVE_KEY = 9
    DISMISS = 10
    CHOOSE = 11
    MINI_PLAYER = 12


@dataclass(frozen=True)
class Menu:
    title: str
    detail: str
    terminal: bool = False


@dataclass(frozen=True)
class Checking:
    result: Future[Page]
    stop: Callable[[], None]

    @classmethod
    def start(cls, worker: Executor, request: Callable[[], Awaitable[Page]]) -> "Checking":
        # [LAW:no-ambient-temporal-coupling] Quit drains the worker after the HTTP request unwinds.
        stop = Cancellation()
        return cls(worker.submit(stop.run, request), stop.stop)


class Checks:
    """[LAW:no-ambient-temporal-coupling] A slow check cannot stall the live hand.
    Only the serial guide consumes a result. Quit may withdraw it from another thread.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pending: Checking | None = None
        self._closed = False

    def begin(self, owner: service.Observed, start: Callable[[service.Observed], Checking]) -> None:
        with self._lock:
            if not self._closed and self._pending is None:
                self._pending = start(owner)

    def take(self) -> Page | None:
        with self._lock:
            pending = self._pending
            if pending is None or not pending.result.done():
                return None
            self._pending = None
            return pending.result.result()

    def cancel(self, *, closing: bool = False) -> None:
        with self._lock:
            self._closed |= closing
            pending, self._pending = self._pending, None
        if pending is not None:
            pending.stop()


@dataclass
class Application:
    voice: service.Service
    signed: account.Setup
    audio: audiosetup.Setup
    checks: Checks
    connection: Callable[[], Page]
    publish: Callable[[Menu | None], None]
    stop_checks: Callable[[], None]
    phone: Callable[[service.Observed, str | None], Checking]
    menu: Menu | None = field(default=None, init=False)
    side: talkkey.Side = talkkey.Side.RIGHT

    def show(self, menu: Menu | None) -> None:
        # [LAW:one-source-of-truth] None clears voice status. AppKit owns the hand.
        if self.menu != menu:
            self.menu = menu
            self.publish(menu)

    def phone_page(self, current: Inspection, state: service.State, click: Callable[[], Page] | None = None) -> Page:
        if not self.current(current.owner, state):
            self.checks.cancel()
            return self.display(state)
        if click is not None:
            self.checks.cancel()
            return click()
        result = self.checks.take() or current
        if isinstance(result, Code) and self.signed.clock.wall() >= result.expires:
            return Inspection(
                "The code has expired", "Check whether your phone paired or get a new code.",
                "Connect phone", self.connect_phone, ("Back to Hands", self.status), owner=current.owner,
            )
        return result

    @staticmethod
    def available(state: service.State) -> TypeGuard[service.Observed]:
        return (
            isinstance(state, service.Observed) and isinstance(state.verdict, heartbeat.Up)
            and state.verdict.status.lifecycle == "running" and not state.expired
        )

    def current(self, owner: service.Observed, state: service.State) -> bool:
        return (
            self.available(state) and owner.same_run(state)
            and heartbeat.last_said(owner.verdict) == heartbeat.last_said(state.verdict)
        )

    def connect_phone(self, revoke: str | None = None) -> Page:
        state = self.voice.read()
        if not self.available(state):
            return self.display(state)
        self.checks.begin(state, lambda owner: self.phone(owner, revoke))
        return Inspection(
            "Disconnecting phone…" if revoke else "Preparing a private code…",
            "Voice stays available. You can return to Hands and choose Connect phone again.",
            "Back to Hands", self.status, owner=state,
        )

    def start(self) -> Page:
        return self.display(self.launch())

    def launch(self) -> service.State:
        with wide.unit("app.start", self.signed.record, wide.begun(self.signed.clock)):
            outcome = self.voice.start()
            if isinstance(outcome, Remedy):
                wide.fail(outcome.name)
            else:
                wide.annotate(result=type(outcome).__name__)
            return outcome

    def status(self) -> Page:
        return self.display(self.voice.read())

    def display(self, state: service.State) -> Page:
        if not self.available(state):
            self.checks.cancel()
        if isinstance(state, heartbeat.Unreadable):
            self.show(Menu("⚠︎ Hands", "Can’t read voice status"))
            return Page(
                "Can’t read voice status",
                "Check access to the Hands data folder. You can still choose Quit Hands from the menu.",
                "Check again",
                self.status,
            )
        if isinstance(state, Remedy):
            self.show(Menu("⚠︎ Hands", "Hands.app · Voice stopped"))
            return self.failed(state)
        if isinstance(state, service.Starting) or (
            isinstance(state.verdict, heartbeat.Up) and state.verdict.status.lifecycle == "starting"
        ):
            self.show(Menu("Hands…", "Starting voice…"))
            return Page(
                "Starting voice",
                "Hands is checking the speech files, your Claude connection and the talk key. "
                "You can close Settings and follow progress in the menu bar.",
                "Check again",
                self.status,
            )
        verdict = state.verdict
        shown = indicator.show(None, verdict, self.signed.clock.wall())
        if state.expired:
            self.show(Menu("⚠︎ Sign in", "Your Claude sign-in expired"))
            return Page(
                "Your Claude sign-in expired",
                "Open Account to sign in again or switch accounts. Your last request won’t be repeated.",
                "",
            )
        if isinstance(verdict, heartbeat.Unresponsive):
            self.show(Menu(shown.title, "Voice stopped responding"))
            return Page(
                "Voice stopped responding",
                "Choose Quit Hands in the menu bar, then reopen Hands in Applications.",
                "Check again",
                self.status,
            )
        writer = verdict.status.writer
        mode = writer.mode if isinstance(writer, heartbeat.Run) else "off"
        side = self.side
        match mode:
            case "off":
                label, tip = "Push-to-talk", f"Hold {side} Shift on its own. {_ANSWER}"
            case "wake word":
                label, tip = "Wake word", f"Say your wake word before each request. {_ANSWER} Triple-tap {side} Command to turn it off."
            case "conversation":
                label, tip = "Conversation", f"Speak without a wake word. Triple-tap {side} Shift to turn conversation off."
        phone = writer.at_phone if isinstance(writer, heartbeat.Run) else None
        title = shown.title if mode == "off" else f"{shown.title} {label}"
        if phone is not None:
            title = f"{shown.title} Phone"
            label = "Phone · Wake word" if phone == "wake word" else "Phone · Hold to talk"
            tip = (
                "Say your wake word or hold the button." if phone == "wake word"
                else "Hold the button while you speak."
            )
        if shown.degraded or state.history_gap:
            if state.history_gap and not any(item.kind == heartbeat.HISTORY_GAP.kind for item in shown.degraded):
                title += f" · {heartbeat.HISTORY_GAP.brief}"
            self.show(Menu(title, "Check Hands", True))
            detail = heartbeat.describe(verdict, self.signed.clock.wall())
            if state.history_gap:
                detail = f"History incomplete. {audit.RECOVERY}\n\n{detail}"
            return Page("Check Hands", detail, "Check again", self.status)
        listening = isinstance(writer, heartbeat.Run) and writer.listening
        self.show(Menu(title, f"Listening · {label}" if listening else label, True))
        if phone is not None:
            return Page(
                "Listening on your phone" if listening else "Talk on your phone",
                f"{tip} Replies to your phone play there.\n\nClose the tab to return to the Mac. "
                "Your Mac keeps its listening setting. Choose Connect phone to disconnect and revoke access.",
                "Check again", self.status,
            )
        return Page(
            "Hands is listening" if listening else "Hands is ready",
            f"{label} · {tip}\n\n"
            f"To talk by key, hold {side} Shift. When 🎙 appears, ask “Which sessions are open?” "
            "Release the key to hear the answer.\n\n"
            "⌘Q closes Settings. Hands stays in the menu bar. Choose Quit Hands there to stop it.",
            "Check again",
            self.status,
        )

    def failed(self, reason: Remedy) -> Page:
        match reason:
            case Remedy.ACCOUNT:
                detail = "Open Account to sign in again or choose another account."
            case Remedy.ACCOUNT_UNAVAILABLE:
                detail = "Claude Code didn’t answer. Check Account or try starting voice again."
            case Remedy.INSTALLATION:
                detail = "Check the Hands installation and the Claude Code connection."
            case Remedy.ACCESS:
                detail = "Check the microphone in Audio and Input Monitoring in Talk key."
            case Remedy.SPEECH:
                detail = "Open Downloads to repair the speech files. Hands keeps the working copies."
            case Remedy.WAKE:
                detail = "Reinstall Hands.pkg to restore Hey Hands. If you chose a custom wake word, restore its model first."
            case Remedy.BUSY:
                detail = "Another Hands process is using this folder. Quit it normally and try again."
            case Remedy.AUDIO:
                detail = "Check your microphone and speakers in Audio."
            case Remedy.KEY:
                detail = "Check Input Monitoring in Talk key."
            case Remedy.PORT:
                home = self.signed.home
                detail = f"Check whether another app is using port {home.phone_port} or {home.hub_port}."
            case Remedy.START:
                detail = "Voice stopped unexpectedly. Your project sessions stay open. Try starting voice again."
        return Page("Voice couldn’t start", detail, "")

    def quit(self) -> bool:
        with wide.unit("app.quit", self.signed.record, wide.begun(self.signed.clock)):
            ended = self.voice.quit()
            if ended:
                self.checks.cancel(closing=True)
                self.stop_checks()
            wide.annotate(stopped=ended)
            if not ended:
                wide.fail("service did not exit")
            return ended
