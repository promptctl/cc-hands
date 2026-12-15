"""The installed app's single hand, from the last setup check to Quit Hands."""

import threading
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass, field, replace
from enum import IntEnum

from hands.daemon import account, audiosetup, cli, indicator, service
from hands.daemon.guidance import Page
from hands.daemon.starting import Remedy
from hands.sessions import audit, heartbeat, wide
from hands.sessions.files import replace_whole


class Action(IntEnum):
    OPEN = 0
    NEXT = 1
    OTHER = 2
    POLL = 3
    SHOW = 4
    TERMINAL = 5
    QUIT = 6


@dataclass(frozen=True)
class Menu:
    title: str
    detail: str
    terminal: bool = False


@dataclass(frozen=True)
class Checking:
    result: Future[Page]
    stop: Callable[[], None]


class Terminal:
    """[LAW:no-ambient-temporal-coupling] A slow login shell cannot stall the live hand.
    Only the serial guide consumes a result. Quit may withdraw it from another thread.
    """

    def __init__(self, start: Callable[[], Checking]) -> None:
        self.start = start
        self._lock = threading.Lock()
        self._pending: Checking | None = None
        self._closed = False

    def begin(self) -> None:
        with self._lock:
            if not self._closed and self._pending is None:
                self._pending = self.start()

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
    first: Callable[[], Page]
    repair_speech: Callable[[], Page]
    terminal: Terminal
    connection: Callable[[], Page]
    publish: Callable[[Menu | None], None]
    stop_checks: Callable[[], None]
    menu: Menu | None = field(default=None, init=False)

    def show(self, menu: Menu | None) -> None:
        # [LAW:no-ambient-temporal-coupling] Remove the hand as soon as the service
        # stops. A sign-in or Terminal check can take much longer than the stop.
        if self.menu != menu:
            self.menu = menu
            self.publish(menu)

    def visit(self, current: Page | None, action: Action) -> Page:
        match action:
            case Action.OPEN:
                return self.open()
            case Action.SHOW | Action.POLL:
                before = self.menu
                status = self.status()
                if self.menu and self.menu.terminal and (finished := self.terminal.take()):
                    return finished
                if action == Action.POLL and current and before == self.menu:
                    return current
                return status
            case Action.TERMINAL:
                self.terminal.begin()
                return Page(
                    "Checking Terminal",
                    "You can keep using voice while Hands checks the connection.",
                    "Back to Hands",
                    self.status,
                )
            case Action.OTHER:
                if current is None or current.alternative is None:
                    raise ValueError("This choice is no longer available. Check again.")
                return current.alternative[1]()
            case Action.NEXT:
                return current.advance() if current and current.advance else self.open()
            case Action.QUIT:
                raise ValueError("Quit belongs to the controller.")

    def open(self) -> Page:
        """Cold launch is the only automatic start. An open window never retries a failed launch."""
        if self.voice.active:
            return self.status()
        if busy := self.signed.active():
            return replace(busy, advance=self.open)
        checkpoint = self.signed.checkpoint
        if checkpoint.is_file() and not checkpoint.is_symlink():
            state = checkpoint.read_bytes()
            if state == b"ready":
                return self.start()
            if state == b"renew":
                return self.renewal().page()
        return self.signed.resume(self.first, self.audio.resume)

    def confirmed(self) -> Page:
        """Called only by the affirmative hearing button, after the check has released the desk."""
        return self.save("ready", self.start, self.confirmed)

    def save(self, state: str, then: Callable[[], Page], retry: Callable[[], Page]) -> Page:
        with cli.during_setup(self.signed.clock, self.signed.home, self.signed.record) as busy:
            if busy:
                return Page("Hands is busy", "Finish the other Hands session first.", "Try again", retry)
            replace_whole(self.signed.checkpoint, state, 0o600)
        return then()

    def start(self) -> Page:
        if self.voice.active:
            return self.status()
        if busy := self.signed.active():
            return replace(busy, advance=self.open)
        if self.audio.access.microphone() != audiosetup.Authorization.AUTHORIZED or not self.audio.access.keyboard():
            return self.audio.begin()
        with wide.unit("app.start", self.signed.record, wide.begun(self.signed.clock)):
            outcome = self.voice.start()
            if isinstance(outcome, Remedy):
                wide.fail(outcome.name)
            else:
                wide.annotate(result=type(outcome).__name__)
            return self.display(outcome)

    def renewal(self) -> account.Setup:
        return replace(self.signed, renewing=True, proceed=self.start)

    def renew(self, offered: service.Observed) -> Page:
        with wide.unit("app.renew", self.signed.record, wide.begun(self.signed.clock)):
            stopped = self.voice.stop_expired(offered)
            wide.annotate(stopped=stopped)
        if not stopped:
            return self.status()
        self.show(None)
        return self.login()

    def check_account(self) -> Page:
        return self.save("renew", lambda: self.renewal().page(), self.check_account)

    def login(self) -> Page:
        return self.save("renew", lambda: self.renewal().page(account.ResumeLogin()), self.login)

    def review(self) -> Page:
        if not self.voice.stop_for_setup():
            return self.status()
        self.show(None)
        # The user can leave an optional Terminal repair without losing a working
        # voice setup. Reopening starts voice with the same private login.
        return self.connection()

    def status(self) -> Page:
        return self.display(self.voice.read())

    def display(self, state: service.State) -> Page:
        if isinstance(state, (Remedy, heartbeat.Unreadable, service.Starting)) or state.expired:
            self.terminal.cancel()
        if isinstance(state, heartbeat.Unreadable):
            self.show(Menu("⚠︎ Hands", "Can’t read voice status"))
            return Page(
                "Can’t read voice status",
                "Check access to the Hands data folder. You can still choose Quit Hands from the menu.",
                "Check again",
                self.status,
            )
        if isinstance(state, Remedy):
            self.show(None)
            return self.failed(state)
        if isinstance(state, service.Starting) or (
            isinstance(state.verdict, heartbeat.Up) and state.verdict.status.lifecycle == "starting"
        ):
            self.show(Menu("Hands…", "Starting voice…"))
            return Page(
                "Starting voice",
                "Hands is checking the speech files, your Claude connection and the talk key. "
                "You can close this window. The hand will appear when voice is ready.",
                "Check again",
                self.status,
            )
        verdict = state.verdict
        shown = indicator.show(None, verdict, self.signed.clock.wall())
        if state.expired:
            self.show(Menu("⚠︎ Sign in", "Your Claude sign-in expired"))
            return Page(
                "Your Claude sign-in expired",
                "Stop voice to sign in again. Your project sessions will stay open. Your last request won’t be repeated.",
                "Check again",
                self.status,
                ("Stop voice to sign in", lambda: self.renew(state)),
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
        match mode:
            case "off":
                label, tip = "Push-to-talk", "Hold right Shift on its own."
            case "wake word":
                label, tip = "Wake word", "Say your wake word before each request. Triple-tap right Command to turn it off."
            case "conversation":
                label, tip = "Conversation", "Speak without a wake word. Triple-tap right Shift to turn conversation off."
        title = shown.title if mode == "off" else f"{shown.title} {label}"
        if shown.degraded:
            self.show(Menu(title, "Check Hands", True))
            detail = heartbeat.describe(verdict, self.signed.clock.wall())
            if any(item.kind == heartbeat.HISTORY_GAP.kind for item in shown.degraded):
                detail = f"{audit.RECOVERY}\n\n{detail}"
            return Page("Check Hands", detail, "Check again", self.status)
        listening = isinstance(writer, heartbeat.Run) and writer.listening
        self.show(Menu(title, f"Listening · {label}" if listening else label, True))
        return Page(
            "Hands is listening" if listening else "Hands is ready",
            f"{label} · {tip} You can also follow up for five seconds after each reply.\n\n"
            "To talk by key, hold right Shift. When 🎙 appears, ask “Which sessions are open?” "
            "Release the key to hear the answer.\n\n"
            "Choose Quit Hands from the hand in the menu bar to stop listening.",
            "Check again",
            self.status,
        )

    def failed(self, reason: Remedy) -> Page:
        match reason:
            case Remedy.ACCOUNT:
                return Page(
                    "Check your Hands sign-in",
                    "Hands couldn’t use its Claude account. Your Terminal login is separate.",
                    "Check sign-in",
                    self.check_account,
                )
            case Remedy.ACCOUNT_UNAVAILABLE:
                return Page(
                    "Couldn’t check the Hands account",
                    "Claude Code didn’t answer the sign-in check. Your saved login is unchanged.",
                    "Try again",
                    self.start,
                    ("Check sign-in", self.check_account),
                )
            case Remedy.INSTALLATION:
                return Page(
                    "Check the Hands installation",
                    "Hands couldn’t use its Terminal tools or saved settings. Review setup to check the connection.",
                    "Review setup",
                    self.audio.back,
                )
            case Remedy.ACCESS:
                return Page(
                    "Hands needs access",
                    "Check Microphone and Input Monitoring for Hands.",
                    "Check permissions",
                    self.audio.begin,
                )
            case Remedy.SPEECH:
                return Page(
                    "Repair local speech",
                    "A speech file is missing or damaged. Hands will keep working files.",
                    "Repair speech",
                    self.repair_speech,
                )
            case Remedy.WAKE:
                return Page(
                    "The wake word couldn’t load",
                    "Voice is stopped. Reinstall Hands.pkg to restore Hey Hands. If you chose a custom wake word, "
                    "restore its model first.",
                    "Try again",
                    self.start,
                )
            case Remedy.BUSY:
                detail = "Another Hands process is using this folder. Quit it normally and try again."
            case Remedy.AUDIO:
                detail = "Another Hands installation is using audio. Quit it normally or finish its voice check."
            case Remedy.KEY:
                detail = "Another Hands or Hands Client has right Shift. Disconnect the client or quit the other installation."
            case Remedy.PORT:
                detail = "A network port needed by Hands is busy. Quit the other Hands installation or free ports 47616 and 47617."
            case Remedy.START:
                detail = "Voice stopped unexpectedly. Check your sound devices and settings. Your project sessions stay open."
        return Page("Voice couldn’t start", detail, "Try again", self.start, ("Review setup", self.audio.back))

    def quit(self) -> bool:
        with wide.unit("app.quit", self.signed.record, wide.begun(self.signed.clock)):
            self.terminal.cancel(closing=True)
            self.stop_checks()
            ended = self.voice.quit()
            wide.annotate(stopped=ended)
            if not ended:
                wide.fail("service did not exit")
            return ended
