"""The voice service status and actions presented by the resident Mac app."""

import threading
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass, field, replace
from enum import IntEnum
from typing import TypeGuard

from hands.daemon import account, audiosetup, cli, indicator, readiness, service
from hands.daemon.connectphone import Code
from hands.daemon.diagnostics import Inspection
from hands.daemon.guidance import STOP_VOICE, Page
from hands.daemon.starting import Remedy
from hands.sessions import audit, heartbeat, wide
from hands.sessions.files import replace_whole
from hands.voice import talkkey


class Action(IntEnum):
    OPEN = 0
    NEXT = 1
    OTHER = 2
    POLL = 3
    SHOW = 4
    TERMINAL = 5
    QUIT = 6
    CHECK = 7
    PHONE = 8
    SAVE_KEY = 9
    DISMISS = 10


@dataclass(frozen=True)
class Menu:
    title: str
    detail: str
    terminal: bool = False


@dataclass(frozen=True)
class Checking:
    result: Future[Page]
    stop: Callable[[], None]


class Checks:
    """[LAW:no-ambient-temporal-coupling] A slow check cannot stall the live hand.
    Only the serial guide consumes a result. Quit may withdraw it from another thread.
    """

    def __init__(self, start: Callable[[service.Observed], Checking]) -> None:
        self.start = start
        self._lock = threading.Lock()
        self._pending: Checking | None = None
        self._closed = False

    def begin(self, owner: service.Observed, start: Callable[[service.Observed], Checking] | None = None) -> None:
        with self._lock:
            if not self._closed and self._pending is None:
                self._pending = (start or self.start)(owner)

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
    checks: Checks
    connection: Callable[[], Page]
    publish: Callable[[Menu | None], None]
    stop_checks: Callable[[], None]
    projects: Callable[[service.Observed], Checking]
    phone: Callable[[service.Observed, str | None], Checking]
    terminal: Callable[[], readiness.Finding]
    menu: Menu | None = field(default=None, init=False)

    def show(self, menu: Menu | None) -> None:
        # [LAW:one-source-of-truth] None clears voice status. AppKit owns the hand.
        if self.menu != menu:
            self.menu = menu
            self.publish(menu)

    def visit(self, current: Page | None, action: Action) -> Page:
        # A service that hasn't been asked to start has no failure to report.
        if current and action in (Action.SHOW, Action.POLL, Action.CHECK) and not self.voice.active:
            return current
        if action in (Action.CHECK, Action.PHONE, Action.SHOW, Action.TERMINAL, Action.NEXT, Action.OTHER):
            self.checks.cancel()
        if action in (Action.NEXT, Action.OTHER):
            if self.menu and not self.voice.active:
                self.show(None)
            if isinstance(current, Inspection):
                state = self.voice.read()
                if not self.current(current.owner, state):
                    return self.display(state)
        match action:
            case Action.PHONE:
                return self.connect_phone()
            case Action.CHECK:
                return self.check_setup()
            case Action.OPEN:
                return self.open()
            case Action.SHOW | Action.POLL:
                before = self.menu
                state = self.voice.read()
                status = self.display(state)
                if action == Action.POLL and isinstance(current, Inspection):
                    if not self.current(current.owner, state):
                        self.checks.cancel()
                        return status
                    result = self.checks.take() or current
                    if isinstance(result, Code) and self.signed.clock.wall() >= result.expires:
                        return Inspection(
                            "The code has expired", "Check whether your phone paired or get a new code.",
                            "Connect phone", self.connect_phone, ("Back to Hands", self.status), owner=current.owner,
                        )
                    return result
                if self.menu and self.menu.terminal and (finished := self.checks.take()):
                    return finished
                if action == Action.POLL and current and before == self.menu:
                    return current
                return status
            case Action.TERMINAL:
                state = self.voice.read()
                if not self.available(state):
                    return self.display(state)
                self.checks.begin(state)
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
            case Action.QUIT | Action.SAVE_KEY | Action.DISMISS:
                raise ValueError("Quit belongs to the controller.")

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

    def check_setup(self) -> Page:
        state = self.voice.read()
        status = self.display(state)
        if not self.available(state):
            return status
        mic = self.audio.access.microphone() == audiosetup.Authorization.AUTHORIZED
        key = self.audio.access.keyboard()
        access = (
            f"Microphone · {'allowed' if mic else 'needs access'}\n"
            f"Input Monitoring · {'allowed' if key else 'needs access'}"
        )
        if not mic or not key:
            return self.offer_playback(
                state, "Check permissions · Hands.app", f"{access}\n\nRestore access and try a local recording.",
                ("Check projects", self.check_projects),
            )
        if state.history_gap:
            access += f"\n\nHistory incomplete. {audit.RECOVERY}"
        return Inspection(
            "Check setup · Hands.app",
            f"{access}\n\nTry right Shift, local playback or a spoken reply from Claude. "
            "For a missing session or disputed send, check projects before trying again.",
            "Check voice", lambda: self.sound(state, access),
            ("Check projects", self.check_projects), owner=state,
        )

    def check_projects(self) -> Page:
        state = self.voice.read()
        if not self.available(state):
            return self.display(state)
        self.checks.begin(state, self.projects)
        return Inspection(
            "Checking projects · Hands.app",
            "Voice is still running. Hands won’t type into your terminals.",
            "Back to Hands", self.status, owner=state,
        )

    def sound(self, owner: service.Observed, access: str) -> Page:
        return self.offer_playback(
            owner, "Check voice · Hands.app",
            f"{access}\n\nCheck right Shift and play your words back locally. "
            "Nothing goes to Claude during local playback. "
            "Confirm what you heard or reopen Hands to resume voice.\n\n"
            "To test Claude separately, ask a new question by voice. Your words and session context go to Claude.",
            ("Try Claude", lambda: self.ask(owner)),
        )

    def offer_playback(
        self, owner: service.Observed, title: str, detail: str, alternative: tuple[str, Callable[[], Page]],
    ) -> Inspection:
        return Inspection(
            title, f"{detail}\n\n{STOP_VOICE}", "Stop for local check", lambda: self.playback(owner),
            alternative, owner=owner,
        )

    def playback(self, owner: service.Observed) -> Page:
        if not self.voice.stop_for_setup(owner):
            return self.status()
        self.show(None)
        # This is an optional check. Keep the completed installation ready if the window closes.
        return self.audio.page()

    def ask(self, owner: service.Observed) -> Page:
        since = self.signed.clock.now()
        return Inspection(
            "Try a spoken reply",
            "Hold right Shift by itself. When 🎙 appears, say “Which sessions are open?” "
            "Release the key, listen for the answer, then check the result.",
            "Check result", lambda: self.answer(owner, since),
            ("Back", self.check_setup), owner=owner,
        )

    def answer(self, owner: service.Observed, since: float) -> Page:
        state = self.voice.read()
        if not self.available(state) or not self.current(owner, state):
            return self.display(state)
        writer = state.verdict.status.writer
        turn = writer.desk_turn if isinstance(writer, heartbeat.Run) else None
        finding = readiness.reply(turn if turn and turn.opened > since else None)
        if isinstance(finding, readiness.Ready):
            return self.offer_playback(
                state, "Did you hear Claude’s answer?",
                "Claude answered a new right Shift question. If it was silent or cut short, try the local playback check.",
                ("I heard the answer", self.status),
            )
        return Inspection(
            finding.step, f"{finding.said}\n\nHold right Shift to ask a fresh question, then check again.",
            "Check again", lambda: self.answer(state, since),
            ("Back", self.check_setup), owner=state,
        )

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
                # A checkpoint remembers the hearing check, not the commands in a new login.
                connection = self.terminal()
                if not isinstance(connection, readiness.Ready):
                    return Page(
                        "Check the Terminal connection", connection.detail,
                        "Review setup", self.connection, ("Check again", self.open),
                    )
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
        return replace(self.signed, renewing=True, proceed=self.open)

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

    def review(self, offered: service.Observed) -> Page:
        if not self.voice.stop_for_setup(offered):
            return self.status()
        self.show(None)
        return self.connection()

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
                f"Stop voice to sign in again. {STOP_VOICE} Your last request won’t be repeated.",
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
        side = talkkey.side(self.signed.home.root)
        match mode:
            case "off":
                label, tip = "Push-to-talk", f"Hold {side} Shift on its own."
            case "wake word":
                label, tip = "Wake word", f"Say your wake word before each request. Triple-tap {side} Command to turn it off."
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
            f"{label} · {tip} You can also follow up for five seconds after each reply.\n\n"
            f"To talk by key, hold {side} Shift. When 🎙 appears, ask “Which sessions are open?” "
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
                detail = "Finish the local microphone test and try again."
            case Remedy.KEY:
                detail = "Finish the talk key test and try again."
            case Remedy.PORT:
                home = self.signed.home
                detail = f"Check whether another app is using port {home.phone_port} or {home.hub_port}."
            case Remedy.START:
                detail = "Voice stopped unexpectedly. Check your sound devices and settings. Your project sessions stay open."
        if reason == Remedy.START:
            return Page("Voice couldn’t start", detail, "Try again", self.start, ("Check local audio", self.audio.page))
        return Page("Voice couldn’t start", detail, "Try again", self.start, ("Review setup", self.audio.back))

    def quit(self) -> bool:
        with wide.unit("app.quit", self.signed.record, wide.begun(self.signed.clock)):
            self.checks.cancel(closing=True)
            self.stop_checks()
            ended = self.voice.quit()
            wide.annotate(stopped=ended)
            if not ended:
                wide.fail("service did not exit")
            return ended
