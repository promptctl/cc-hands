"""The installed app's single hand, from the last setup check to Quit Hands."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from enum import IntEnum

from hands.daemon import account, audiosetup, cli, indicator, service
from hands.daemon.guidance import Page
from hands.daemon.starting import Remedy
from hands.sessions import heartbeat, wide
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


@dataclass
class Application:
    voice: service.Service
    signed: account.Setup
    audio: audiosetup.Setup
    first: Callable[[], Page]
    repair_speech: Callable[[], Page]
    terminal: Callable[[], Page]
    menu: Menu | None = None

    def visit(self, current: Page | None, action: Action) -> Page:
        match action:
            case Action.OPEN:
                return self.open()
            case Action.SHOW | Action.POLL:
                before = self.menu
                status = self.status()
                if action == Action.POLL and current and before == self.menu:
                    return current
                return status
            case Action.TERMINAL:
                return self.terminal()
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
        self.menu = None
        return self.login()

    def login(self) -> Page:
        return self.save("renew", lambda: self.renewal().page(account.ResumeLogin()), self.login)

    def status(self) -> Page:
        return self.display(self.voice.read())

    def display(self, state: service.State) -> Page:
        if isinstance(state, Remedy):
            self.menu = None
            return self.failed(state)
        if isinstance(state, service.Starting) or (
            isinstance(state.verdict, heartbeat.Up) and state.verdict.status.lifecycle == "starting"
        ):
            self.menu = Menu("Hands…", "Starting voice…")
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
            self.menu = Menu("⚠︎ Sign in", "Your Claude sign-in expired")
            return Page(
                "Your Claude sign-in expired",
                "Stop voice to sign in again. Your project sessions will stay open. Your last request won’t be repeated.",
                "Check again",
                self.status,
                ("Stop voice to sign in", lambda: self.renew(state)),
            )
        if isinstance(verdict, heartbeat.Unresponsive):
            self.menu = Menu(shown.title, "Voice stopped responding")
            return Page(
                "Voice stopped responding",
                "Choose Quit Hands in the menu bar, then reopen Hands in Applications.",
                "Check again",
                self.status,
            )
        if shown.degraded:
            self.menu = Menu(shown.title, "Check Hands", True)
            return Page(
                "Check Hands", heartbeat.describe(verdict, self.signed.clock.wall()), "Check again", self.status
            )
        listening = isinstance(verdict.status.writer, heartbeat.Run) and verdict.status.writer.listening
        self.menu = Menu(shown.title, "Listening" if listening else "Ready to talk", True)
        return Page(
            "Hands is listening" if listening else "Hands is ready",
            "Close this window and hold right Shift on its own. When 🎙 appears, ask “Which sessions are open?” "
            "Release the key to hear the answer. It’s fine if you haven’t opened a project yet.\n\n"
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
                    self.login,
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
            ended = self.voice.quit()
            wide.annotate(stopped=ended)
            if not ended:
                wide.fail("service did not exit")
            return ended
