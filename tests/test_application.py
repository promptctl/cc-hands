"""Operate the installed guide's controls with a disposable login, audio callbacks and a supervised voice process."""

import asyncio
import socket
import threading
from collections.abc import Awaitable
from concurrent.futures import Future
from dataclasses import dataclass, replace
from datetime import timedelta
from pathlib import Path
from typing import cast

import pytest
from claudelogin import auth_status
from conftest import executable
from fakechildren import exited
from fakeprocesses import processes
from faketerminals import FakeFritters
from test_account_setup import Mac
from test_audio_setup import Desk, click
from test_discovery import Account as Projects
from test_terminal_setup import Account
from test_threads import Untimed

from hands.brain import process
from hands.daemon import audiosetup, connectphone, diagnostics, discovery, readiness, service
from hands.daemon.application import Action, Application, Checking, Checks, Menu
from hands.daemon.cli import check_port, checklist, recording_health
from hands.daemon.guidance import Page
from hands.daemon.run import Startup, local_audio
from hands.daemon.starting import CannotStart, Remedy
from hands.sessions import audit, heartbeat
from hands.sessions.otlp import Exports
from hands.sessions.waitstatus import Exited
from hands.threads import tell
from hands.voice.devicechoice import Choices, Off
from hands.voice.listening import LISTENING_MODES, ListeningMode, PhoneListeningMode
from hands.voice.pairing import VALID_FOR, Invitation, Pairing


def test_the_guide_gets_the_supervisors_error_and_cannot_submit_work_after_shutdown() -> None:
    loop = Untimed()
    worker = threading.Thread(target=loop.run_forever)
    worker.start()

    async def blocked() -> None:
        assert asyncio.get_running_loop() is loop
        raise OSError("could not launch")

    def fails() -> Awaitable[None]:
        return blocked()

    try:
        with pytest.raises(OSError, match="could not launch"):
            service.on_supervisor(loop, fails)
    finally:
        assert tell(loop, loop.stop)
        worker.join()
        loop.close()
    with pytest.raises(RuntimeError, match="supervisor is closed"):
        service.on_supervisor(loop, fails)


@dataclass
class Voice:
    pid: int
    stops: int = 0
    result: Exited | None = None
    stuck: bool = False

    def ended(self) -> Exited | None:
        return self.result

    def stop(self) -> bool:
        self.stops += 1
        if self.stuck:
            return False
        self.result = Exited(0)
        return True


class MacApp:
    def __init__(self, root: Path) -> None:
        self.mac = Mac(root)
        self.desk = Desk(root)
        self.started: list[Voice] = []
        self.checked = Future[Page]()
        self.cancelled = False
        self.checks_closed = threading.Event()
        self.published: list[Menu | None] = []
        self.holder: int | None = None
        self.beat: heartbeat.Verdict = heartbeat.NeverRan(self.mac.home.status)
        self.app = self.launch()

    def launch(self) -> Application:
        def spawn() -> Voice:
            child = Voice(100 + len(self.started))
            self.started.append(child)
            self.holder = child.pid
            return child

        def speech() -> Page:
            return Page("Local speech", "", "Download")

        signed = replace(self.mac.guide(), proceed=speech)
        service_handle = service.Service(spawn, lambda: self.holder, lambda: self.beat)
        audio = replace(self.desk.setup(), checkpoint=signed.checkpoint, review=speech, proceed=lambda: app.confirmed())

        def cancel() -> None:
            self.cancelled = True

        app = Application(
            service_handle,
            signed,
            audio,
            lambda: Page("Welcome", "", "Start"),
            speech,
            Checks(lambda _: Checking(self.checked, cancel)),
            lambda: Page("Connect Terminal", "", "Connect"),
            self.published.append,
            self.checks_closed.set,
            lambda _: Checking(self.checked, cancel),
            lambda _owner, _revoke: Checking(self.checked, cancel),
            lambda: readiness.Ready("Terminal connected", "Use a new window."),
        )
        return app

    def report(
        self, *, expired: bool = False, listening: bool = False, starting: bool = False,
        mode: ListeningMode = "off", at_phone: PhoneListeningMode | None = None,
    ) -> None:
        now = self.mac.clock.wall()
        self.beat = heartbeat.Up(
            heartbeat.Status(
                self.started[-1].pid,
                now,
                now,
                timedelta(seconds=2),
                "starting" if starting else "running",
                0,
                None,
                heartbeat.Run(None, listening, (heartbeat.LOGIN_EXPIRED,) if expired else (), mode, at_phone=at_phone),
            )
        )

    def finish(self) -> None:
        first = self.app.audio.begin()
        assert not self.started
        page = click(first, "Start check")
        assert not self.started
        assert self.launch().open().title == "Finish your voice check"
        assert click(page, "I heard myself").title == "Starting voice"
        assert self.app.signed.checkpoint.read_bytes() == b"ready"


def test_idle_menu_actions_preserve_the_users_place_before_voice_starts(tmp_path: Path) -> None:
    fixture = MacApp(tmp_path)
    app = fixture.app
    page = app.visit(None, Action.OPEN)
    for action in (Action.POLL, Action.SHOW, Action.CHECK):
        assert app.visit(page, action) is page
    assert not fixture.started
    assert not fixture.mac.requests
    assert app.quit()


def test_a_single_hand_follows_only_the_claimed_child_and_no_project_is_normal(tmp_path: Path) -> None:
    fixture = MacApp(tmp_path)
    app = fixture.app
    fixture.finish()
    [voice] = fixture.started
    fixture.report(starting=True)
    assert app.open().title == "Starting voice"
    assert app.menu
    assert "✋" not in app.menu.title
    fixture.report()
    fixture.holder = 828
    assert app.status().title == "Starting voice"
    fixture.holder = voice.pid
    ready = app.open()
    assert ready.title == "Hands is ready"
    assert app.menu
    assert app.menu.title == "✋"
    visible = app.visit(ready, Action.TERMINAL)
    assert app.visit(visible, Action.POLL) == visible
    fixture.report(listening=True)
    assert app.visit(visible, Action.POLL).title == "Hands is listening"
    assert app.menu
    assert app.menu.title == "✋ 🎙"
    fixture.checked.set_result(Page("Terminal", "", "Back", app.status))
    assert app.visit(visible, Action.POLL).title == "Terminal"
    assert len(fixture.started) == 1
    assert not fixture.mac.requests
    assert not fixture.mac.children.asked
    assert app.quit()
    assert voice.stops == 1
    fixture.holder = None
    assert app.start().title == "Voice couldn’t start"
    assert len(fixture.started) == 1
    relaunched = fixture.launch()
    assert relaunched.open().title == "Starting voice"
    assert relaunched.open().title == "Starting voice"  # old listening heartbeat
    fixture.report()
    assert relaunched.open().title == "Hands is ready"
    assert not fixture.mac.children.asked
    assert len(fixture.started) == 2


@pytest.mark.parametrize(
    ("code", "action"),
    [
        (Remedy.KEY, "Try again"),
        (Remedy.AUDIO, "Try again"),
        (Remedy.PORT, "Try again"),
        (Remedy.SPEECH, "Repair speech"),
        (Remedy.WAKE, "Try again"),
        (Remedy.ACCESS, "Check permissions"),
        (Remedy.ACCOUNT, "Check sign-in"),
        (Remedy.ACCOUNT_UNAVAILABLE, "Try again"),
        (Remedy.INSTALLATION, "Review setup"),
        (1, "Try again"),
    ],
)
def test_failure_offers_recovery_without_restart_loop(tmp_path: Path, code: int, action: str) -> None:
    fixture = MacApp(tmp_path)
    fixture.finish()
    [voice] = fixture.started
    fixture.report()
    voice.result = Exited(code)
    fixture.holder = None
    failed = fixture.app.status()
    assert failed.action == action
    if code == Remedy.WAKE:
        assert "Hey Hands" in failed.detail
    assert fixture.app.menu
    assert "Voice stopped" in fixture.app.menu.detail
    assert fixture.app.visit(failed, Action.CHECK).action == action
    assert fixture.app.visit(failed, Action.POLL).action == action
    assert len(fixture.started) == 1
    if action == "Try again":
        assert click(failed, action).title == "Starting voice"
        assert len(fixture.started) == 2
    if action == "Repair speech":
        assert click(failed, action).title == "Local speech"


@pytest.mark.outside
def test_busy_port_probe_leaves_the_other_listener_working_and_allows_a_retry() -> None:
    host = "127.0.0.1"
    with socket.socket() as owner:
        owner.bind((host, 0))
        owner.listen()
        port = cast(tuple[str, int], owner.getsockname())[1]
        with pytest.raises(CannotStart) as blocked:
            check_port(host, port)
        assert blocked.value.remedy == Remedy.PORT
        with socket.create_connection((host, port), timeout=3) as client, owner.accept()[0] as server:
            client.sendall(b"x")
            assert server.recv(1) == b"x"
            client.shutdown(socket.SHUT_WR)
            assert not server.recv(1)
    check_port(host, port)


def test_a_missing_history_record_reaches_the_hand_even_after_the_next_write_works(tmp_path: Path) -> None:
    fixture = MacApp(tmp_path)
    fixture.finish()
    fixture.report()
    assert isinstance(fixture.beat, heartbeat.Up)
    status = fixture.beat.status
    assert isinstance(status.writer, heartbeat.Run)
    location = fixture.mac.home.audit
    writer = audit.AuditLog(location, fixture.mac.clock.wall)
    exports = Exports(writer.record, fixture.mac.clock)
    assert not recording_health(writer, exports)
    obstruction = audit.segment(location, 0)
    obstruction.mkdir()
    exports.record(audit.Transcribed("private phrase"))
    obstruction.rmdir()
    exports.record(audit.Transcribed("the next question"))

    live = replace(status.writer, listening=True, degraded=recording_health(writer, exports))
    encoded = heartbeat.encode(replace(status, writer=live))
    assert "private phrase" not in encoded
    fixture.beat = heartbeat.Up(heartbeat.parse(encoded.encode()))
    page = fixture.app.status()
    assert fixture.app.menu
    assert "history incomplete" in fixture.app.menu.title
    assert "🎙" in fixture.app.menu.title
    assert "folder access" in page.detail
    assert "project terminal" in page.detail
    inspection = fixture.app.visit(page, Action.CHECK)
    assert "History incomplete" in inspection.detail
    assert "project terminal" in inspection.detail
    assert len(fixture.started) == 1
    local = click(click(inspection, "Check voice"), "Stop for local check")
    fixture.holder = None
    _ = click(click(local, "Start check"), "I heard myself")
    fixture.report()
    assert "History incomplete" in fixture.app.status().detail
    assert "History incomplete" in fixture.app.visit(None, Action.CHECK).detail
    current = fixture.app.voice.read()
    assert isinstance(current, service.Observed)
    assert "incomplete" in diagnostics.last_send(location, current.history_gap)


def test_deliberately_disabled_devices_are_distinct_from_a_missing_microphone(tmp_path: Path) -> None:
    fixture = MacApp(tmp_path)
    fixture.finish()
    fixture.report()
    assert isinstance(fixture.beat, heartbeat.Up)
    status = fixture.beat.status
    assert isinstance(status.writer, heartbeat.Run)
    off = local_audio(Choices(input=Off(), output=Off()))
    fixture.beat = heartbeat.Up(replace(status, writer=replace(status.writer, degraded=off)))
    page = fixture.app.status()
    assert "microphone" in page.detail
    assert "speaker" in page.detail
    assert fixture.app.menu
    assert "✋" not in fixture.app.menu.title
    assert not local_audio(Choices())


def test_reopen_checks_this_builds_terminal_before_starting_voice(tmp_path: Path) -> None:
    fixture = MacApp(tmp_path)
    fixture.finish()
    assert fixture.app.quit()
    fixture.holder = None
    app = fixture.launch()
    app.terminal = lambda: readiness.Missing("Terminal", "Earlier plugin", "Review setup")
    repair = app.open()
    assert "Earlier plugin" in repair.detail
    assert click(repair, "Review setup").title == "Connect Terminal"
    assert len(fixture.started) == 1
    assert fixture.launch().open().title == "Starting voice"
    assert len(fixture.started) == 2
    assert not fixture.mac.children.asked


def test_reopen_rechecks_access_without_running_another_account_probe(tmp_path: Path) -> None:
    fixture = MacApp(tmp_path)
    fixture.finish()
    assert fixture.app.quit()
    fixture.holder = None
    fixture.desk.microphone = audiosetup.Authorization.DENIED
    assert fixture.launch().open().action == "Check again"
    assert fixture.launch().open().title == "Finish your voice check"
    assert len(fixture.started) == 1
    assert not fixture.mac.children.asked


def test_renewal_is_bound_to_the_expired_run_and_to_the_newly_offered_console_identity(tmp_path: Path) -> None:
    fixture = MacApp(tmp_path)
    fixture.mac.home.brain.mkdir(parents=True, exist_ok=True)
    process.select_billing(fixture.mac.home.brain, "console")
    app = fixture.app
    fixture.finish()
    fixture.report(expired=True)
    [original] = fixture.started
    offered = app.open()
    assert offered.title == "Your Claude sign-in expired"
    assert "unsent drafts" in offered.detail
    fixture.mac.clock.advance(3)
    fixture.report(expired=True)
    new_offer = click(offered, "Stop voice to sign in")
    assert not original.stops
    assert new_offer.title == offered.title
    fixture.holder = original.pid
    login = click(new_offer, "Stop voice to sign in")
    fixture.holder = None
    assert original.stops == 1
    assert "Console" in login.detail
    assert app.signed.checkpoint.read_bytes() == b"renew"
    terminal = click(login, "Open sign-in")
    assert app.signed.checkpoint.read_bytes() == b"renew"
    fixture.mac.signed_in("api_key")
    account = click(terminal, "Check sign-in")
    second = auth_status(True, "api_key").replace("brain@example.com", "second@example.com")
    fixture.mac.children.programs[str(fixture.mac.path)] = exited(0, second.encode())
    changed = click(account, "Ask Claude")
    assert "second@example.com" in changed.detail
    assert not fixture.mac.requests
    assert len(fixture.started) == 1
    answered = click(changed, "Ask Claude")
    assert len(fixture.mac.requests) == 1
    assert app.signed.checkpoint.read_bytes() == b"ready"
    assert click(answered, "Continue").title == "Starting voice"
    fixture.report()
    assert click(offered, "Stop voice to sign in").title == "Hands is ready"
    assert len(fixture.started) == 2
    assert not fixture.started[-1].stops


@pytest.mark.parametrize("end", ["quit", "expiry", "exit"])
def test_the_terminal_check_cannot_outlive_its_service(tmp_path: Path, end: str) -> None:
    fixture = MacApp(tmp_path)
    fixture.finish()
    app = fixture.app
    fixture.report()
    pending = app.visit(app.open(), Action.TERMINAL)
    assert not fixture.checked.done()
    if end == "quit":
        assert app.quit()
        assert fixture.checks_closed.is_set()
    else:
        if end == "exit":
            fixture.started[-1].result = Exited(1)
        else:
            fixture.report(expired=True)
        page = app.visit(pending, Action.POLL)
        assert page.title == ("Voice couldn’t start" if end == "exit" else "Your Claude sign-in expired")
    assert fixture.cancelled
    fixture.checked.set_result(Page("Late", "", "Back"))
    assert not app.checks.take()


def test_broken_status_and_connection_review_leave_a_way_forward(tmp_path: Path) -> None:
    fixture = MacApp(tmp_path)
    fixture.finish()
    app = fixture.app
    fixture.beat = heartbeat.Unreadable(fixture.mac.home.status, "broken")
    checking = app.status()
    assert checking.title == "Can’t read voice status"
    assert app.menu
    assert "✋" not in app.menu.title
    fixture.report()
    assert click(checking, "Check again").title == "Hands is ready"
    seen: list[Menu | None] = []
    account = Account(tmp_path)
    command = executable(account.login.command, "native")
    account.login = replace(account.login, shell="/bin/bash")

    def review() -> Page:
        seen.append(fixture.published[-1])
        return replace(account.guide(), proceed=lambda: Page("Check plugins", "", "Connect")).page()

    app.connection = review
    pending = app.visit(checking, Action.TERMINAL)
    owner = app.voice.read()
    assert isinstance(owner, service.Observed)
    fixture.checked.set_result(
        Page("Check your Terminal connection", "", "Back", app.status, ("Stop voice and review setup", lambda: app.review(owner)))
    )
    failed = app.visit(pending, Action.POLL)
    offered = click(failed, "Stop voice and review setup")
    assert offered.action == "Set up Terminal"
    assert ".bash_profile" in offered.detail
    assert seen == [None]
    assert not app.menu
    assert fixture.started[0].stops == 1
    fixture.holder = None
    reopened = fixture.launch()
    assert reopened.open().title == "Starting voice"
    assert len(fixture.started) == 2
    fixture.report()
    reopened.connection = review
    assert reopened.open().title == "Hands is ready"
    current = reopened.voice.read()
    assert isinstance(current, service.Observed)
    new_offer = reopened.review(current)
    account.existing(command)
    assert click(click(new_offer, "Set up Terminal"), "Continue").title == "Check plugins"
    assert not fixture.mac.requests
    assert not fixture.mac.children.asked


def test_an_unreaped_child_prevents_replacement_and_login(tmp_path: Path) -> None:
    fixture = MacApp(tmp_path)
    fixture.finish()
    fixture.report(expired=True)
    fixture.started[-1].stuck = True
    app = fixture.app
    assert click(app.open(), "Stop voice to sign in").title == "Your Claude sign-in expired"
    assert app.start().title == "Your Claude sign-in expired"
    assert len(fixture.started) == 1
    assert not fixture.mac.children.asked
    assert not app.quit()
    fixture.started[-1].stuck = False
    assert app.quit()


@pytest.mark.parametrize("phone_first", [True, False])
def test_the_packaged_pipeline_waits_for_both_the_key_and_the_actual_phone_listener(phone_first: bool) -> None:
    ready = Startup(desk=True, packaged=True)
    order = (ready.phone, ready.hearing) if phone_first else (ready.hearing, ready.phone)
    ready.started.set()
    assert ready.state == "starting"
    order[0].set()
    assert ready.state == "starting"
    order[1].set()
    assert ready.state == "running"


def test_the_hand_shows_what_opens_a_turn_and_how_to_turn_it_off(tmp_path: Path) -> None:
    fixture = MacApp(tmp_path)
    fixture.finish()
    app = fixture.app
    fixture.report(mode="wake word")
    assert "right Command" in app.status().detail
    assert app.menu == Menu("✋ Wake word", "Wake word", True)
    fixture.report(mode="conversation", listening=True)
    assert "without a wake word" in app.status().detail
    assert app.menu == Menu("✋ 🎙 Conversation", "Listening · Conversation", True)
    fixture.report()
    assert "five seconds" in app.status().detail
    assert app.menu == Menu("✋", "Push-to-talk", True)


@pytest.mark.parametrize("fault", ["mic", "key", "shortcut", "silence", "mute", "missing"])
def test_check_setup_hands_the_desk_back_to_one_service_after_repair(tmp_path: Path, fault: str) -> None:
    fixture = MacApp(tmp_path)
    fixture.finish()
    app = fixture.app
    fixture.report()
    desk = fixture.desk
    if fault == "mic":
        desk.microphone = audiosetup.Authorization.DENIED
    elif fault == "key":
        desk.keyboard = False
    else:
        desk.fault = fault
    first = app.visit(app.status(), Action.CHECK)
    assert "Hands.app" in first.title
    voice = first if fault in ("mic", "key") else click(first, "Check voice")
    if fault in ("mic", "key"):
        assert "needs access" in voice.detail
    assert not fixture.started[0].stops
    assert "clears unsent drafts" in voice.detail
    assert "terminals stay open" in voice.detail
    local = click(voice, "Stop for local check")
    assert not app.menu
    assert fixture.started[0].stops == 1
    assert app.signed.checkpoint.read_bytes() == b"ready"
    fixture.holder = None
    if fault in ("mic", "key"):
        if fault == "key":
            desk.fault = "refuse"
            local = click(local, "Request Input Monitoring")
        opened = click(local, "Open Settings")
        assert ("Privacy_Microphone" if fault == "mic" else "Privacy_ListenEvent") in desk.children.asked[-1].argv[-1]
        desk.microphone = audiosetup.Authorization.AUTHORIZED
        desk.keyboard = True
        retry = click(opened, "Check again")
    else:
        if fault in ("shortcut", "silence"):
            local = click(local, "Start check")
        assert {"shortcut": "shortcut", "silence": "sound", "mute": "Unmute", "missing": "microphone"}[fault] in local.detail
        desk.fault = ""
        retry = click(local, "Try again")
    heard = click(retry, "Start check")
    assert len(fixture.started) == 1
    assert click(heard, "I heard myself").title == "Starting voice"
    assert len(fixture.started) == 2
    fixture.report(listening=True)
    assert app.open().title == "Hands is listening"
    assert app.menu
    assert "🎙" in app.menu.title


def test_an_optional_playback_check_can_be_closed_and_cannot_stop_a_replacement_run(tmp_path: Path) -> None:
    fixture = MacApp(tmp_path)
    fixture.finish()
    fixture.report()
    app = fixture.app
    old = click(app.visit(None, Action.CHECK), "Check voice")
    fixture.mac.clock.advance(1)
    fixture.report()
    assert click(old, "Stop for local check").title == "Hands is ready"
    assert not fixture.started[0].stops
    fresh = click(app.visit(None, Action.CHECK), "Check voice")
    assert click(fresh, "Stop for local check").action == "Start check"
    fixture.holder = None
    assert fixture.launch().open().title == "Starting voice"
    assert len(fixture.started) == 2


@pytest.mark.parametrize("heard", [True, False])
def test_check_setup_needs_a_new_model_reply_and_explicit_hearing(tmp_path: Path, heard: bool) -> None:
    fixture = MacApp(tmp_path)
    fixture.finish()
    app = fixture.app
    fixture.report()
    assert isinstance(fixture.beat, heartbeat.Up)
    status = fixture.beat.status
    writer = status.writer
    assert isinstance(writer, heartbeat.Run)

    def report(turn: heartbeat.DeskTurn, *, listening: bool = False) -> None:
        encoded = heartbeat.encode(replace(status, writer=replace(writer, listening=listening, desk_turn=turn)))
        fixture.beat = heartbeat.Up(heartbeat.parse(encoded.encode()))

    old = heartbeat.DeskTurn(1, fixture.mac.clock.now(), "answered")
    fixture.mac.clock.advance(1)
    prompt = click(click(app.visit(None, Action.CHECK), "Check voice"), "Try Claude")
    report(old)
    waiting = click(prompt, "Check result")
    assert "No right Shift" in waiting.detail
    fixture.mac.clock.advance(1)
    fresh = heartbeat.DeskTurn(2, fixture.mac.clock.now())
    report(fresh, listening=True)
    assert app.visit(waiting, Action.POLL) is waiting
    assert app.menu
    assert "🎙" in app.menu.title
    assert "No complete reply" in click(waiting, "Check again").detail
    report(replace(fresh, outcome="offline"))
    failure = click(waiting, "Check again")
    assert "internet" in failure.detail
    report(heartbeat.DeskTurn(3, fixture.mac.clock.now(), "interrupted"))
    assert "interrupted" in click(failure, "Check again").detail
    report(heartbeat.DeskTurn(4, fixture.mac.clock.now(), "answered"))
    answer = click(failure, "Check again")
    assert answer.title == "Did you hear Claude’s answer?"
    assert "clears unsent drafts" in answer.detail
    assert not fixture.started[0].stops
    if heard:
        assert click(answer, "I heard the answer").title == "Hands is ready"
        assert not fixture.started[0].stops
    else:
        assert click(answer, "Stop for local check").action == "Start check"
        assert fixture.started[0].stops == 1
    assert not fixture.mac.requests
    assert len(fixture.started) == 1


@pytest.mark.parametrize("interrupt", ["quit", "exit", "back", "expiry", "restart"])
def test_a_slow_project_check_cannot_replace_the_next_guide_page(tmp_path: Path, interrupt: str) -> None:
    fixture = MacApp(tmp_path)
    fixture.finish()
    app = fixture.app
    fixture.report()
    pending = click(app.visit(None, Action.CHECK), "Check projects")
    fixture.report(listening=True)
    assert app.visit(pending, Action.POLL) is pending
    assert app.menu
    assert "🎙" in app.menu.title
    if interrupt == "quit":
        assert app.quit()
    elif interrupt == "back":
        assert app.visit(pending, Action.NEXT).title == "Hands is listening"
    else:
        if interrupt == "exit":
            fixture.started[-1].result = Exited(Remedy.KEY)
        else:
            fixture.mac.clock.advance(1)
            fixture.report(expired=interrupt == "expiry")
        recovered = app.visit(pending, Action.POLL)
        assert recovered.title == {
            "exit": "Voice couldn’t start", "expiry": "Your Claude sign-in expired", "restart": "Hands is ready",
        }[interrupt]
    assert fixture.cancelled
    fixture.checked.set_result(Page("Late", "", "Back"))
    assert not app.checks.take()


def test_check_projects_and_the_packaged_cli_use_the_ordinary_login_without_claiming_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    projects = Projects(tmp_path)
    projects.hands = ("command", str(tmp_path / "development/hands"))
    fixture = MacApp(tmp_path)
    fixture.finish()
    fixture.report()
    app = fixture.app
    owner = app.voice.read()
    assert isinstance(owner, service.Observed)
    table = processes()
    terminals = FakeFritters()
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SHELL", "/bin/zsh")
    def bundled(_home: object, _app: Path) -> discovery.Catalog:
        return projects.catalog

    monkeypatch.setattr(type(projects.catalog), "bundled", staticmethod(bundled))

    def report() -> Page:
        return diagnostics.projects(owner, projects.setup, table, terminals.inspect, lambda: False, app.check_projects, lambda: app.review(owner))

    def verbose() -> str:
        return checklist(readiness.app_check(projects, table, projects.home, projects.machine, fixture.beat, terminals.inspect), True)

    assert "test terminal" in report().detail
    assert "test terminal" in verbose()
    assert "No right Shift" in verbose()
    # Simulate the existing, separately consented setup. The check itself must never open a window.
    projects.catalog.publish()
    discovery.Pair(projects.catalog).install()
    assert "Project Terminal…" in report().detail
    review = report()
    assert review.alternative
    assert review.alternative[0] == "Stop voice and review setup"
    assert "No sessions open" in review.detail
    assert "hands recall" in report().detail
    assert "Project Terminal…" in verbose()
    assert "Input Monitoring" in verbose()
    assert "No sessions open" in verbose()
    settings = projects.config / "settings.json"
    _ = settings.write_text('{"enabledPlugins":{"hands@cc-hands":false}}')
    disabled = report()
    assert "disabled" in disabled.detail
    assert "disabled" in verbose()
    assert "unsent drafts" in disabled.detail
    assert disabled.alternative
    assert disabled.alternative[0] == "Stop voice and review setup"
    settings.unlink()
    assert "Project Terminal…" in report().detail
    assert not projects.edits
    assert not any(asked.argv[0] == "/usr/bin/open" for asked in projects.asked)
    assert not fixture.started[0].stops


@pytest.mark.parametrize("change", ["restart", "expired"])
def test_a_stale_terminal_repair_cannot_take_voice_or_supersede_renewal(tmp_path: Path, change: str) -> None:
    fixture = MacApp(tmp_path)
    fixture.finish()
    fixture.report()
    app = fixture.app

    def project(owner: service.Observed) -> Checking:
        offered = Page("Repair Terminal", "", "Stop voice and review setup", lambda: app.review(owner))
        fixture.checked.set_result(offered)
        return Checking(fixture.checked, lambda: None)

    app.checks = Checks(project)
    pending = app.visit(app.open(), Action.TERMINAL)
    repair = app.visit(pending, Action.POLL)
    if change == "restart":
        fixture.mac.clock.advance(1)
    fixture.report(expired=change == "expired")
    shown = click(repair, "Stop voice and review setup")
    assert shown.title == ("Hands is ready" if change == "restart" else "Your Claude sign-in expired")
    assert not fixture.started[0].stops


@pytest.mark.parametrize("action", ["hide", "expire", "replace", "late", "revoke", "back", "switch"])
def test_phone_code_and_disconnect_belong_to_the_offering_run(tmp_path: Path, action: str) -> None:
    fixture = MacApp(tmp_path)
    fixture.finish()
    fixture.report()
    app = fixture.app
    phone = Pairing(fixture.mac.clock)
    other = ("https://192.168.1.20",) if action == "switch" else ()
    invite = phone.invite("https://phone.example.test", *other)
    assert isinstance(invite, Invitation)
    actions: list[str | None] = []

    def start(_owner: service.Observed, revoke: str | None) -> Checking:
        actions.append(revoke)
        return Checking(fixture.checked, fixture.checks_closed.set)

    app.phone = start
    pending = app.visit(app.open(), Action.PHONE)
    assert isinstance(pending, diagnostics.Inspection)
    assert actions == [None]
    if action == "back":
        assert app.visit(pending, Action.NEXT).title == "Hands is ready"
        assert fixture.checks_closed.is_set()
        return
    page = connectphone.page(pending.owner, invite, app.status, app.connect_phone, app.connect_phone)
    fixture.checked.set_result(page)
    if action == "late":
        fixture.mac.clock.advance(2)
        fixture.report()
        assert app.visit(pending, Action.POLL).title == "Hands is ready"
        return
    shown = app.visit(pending, Action.POLL)
    assert isinstance(shown, connectphone.Code)
    assert invite.code not in repr(shown)
    assert shown.image not in repr(shown).encode()
    assert invite.link not in str(fixture.published)
    if action == "switch":
        second = app.visit(shown, Action.NEXT)
        assert isinstance(second, connectphone.Code)
        assert second.image == connectphone.qr(invite.links[1])
        assert app.visit(second, Action.OTHER).title == "Disconnecting phone…"
        assert actions == [None, invite.reference]
    elif action == "hide":
        assert app.visit(shown, Action.NEXT).title == "Hands is ready"
        assert phone.current == invite
    elif action == "expire":
        fixture.mac.clock.advance(VALID_FOR.total_seconds())
        assert app.visit(shown, Action.POLL).title == "The code has expired"
    elif action == "replace":
        fixture.mac.clock.advance(2)
        fixture.report()
        assert app.visit(shown, Action.OTHER).title == "Hands is ready"
        assert actions == [None]
    else:
        assert app.visit(shown, Action.OTHER).title == "Disconnecting phone…"
        assert actions == [None, invite.reference]


def test_withdrawing_a_guide_request_before_start_or_while_waiting_leaves_the_supervisor_available() -> None:
    loop = Untimed()
    entered = threading.Event()
    retired = threading.Event()
    visits: list[str] = []

    async def slow() -> None:
        visits.append("started")
        entered.set()
        try:
            await asyncio.Future[None]()
        finally:
            retired.set()

    def request() -> Awaitable[None]:
        return slow()

    # Before the supervisor takes its first callback there is no coroutine to abandon.
    first = service.submit(loop, request)
    assert first.cancel()
    held = service.submit(loop, request)
    worker = threading.Thread(target=loop.run_forever)
    worker.start()
    try:
        assert entered.wait()
        assert held.cancel()
        assert retired.wait()

        def next_page() -> Awaitable[str]:
            ready = loop.create_future()
            ready.set_result("ready")
            return ready

        assert service.on_supervisor(loop, next_page) == "ready"
        assert visits == ["started"]
    finally:
        assert tell(loop, loop.stop)
        worker.join()
        loop.close()


@pytest.mark.parametrize("mode", LISTENING_MODES)
def test_the_hand_follows_the_microphone_and_returns_to_the_prior_mac_mode(tmp_path: Path, mode: ListeningMode) -> None:
    fixture = MacApp(tmp_path)
    fixture.finish()
    app = fixture.app
    fixture.report(mode=mode)
    before = app.status()
    mac_menu = app.menu
    fixture.report(mode=mode, at_phone="off")
    assert "Replies to your phone play there" in app.status().detail
    assert app.menu == Menu("✋ Phone", "Phone · Hold to talk", True)
    fixture.report(mode=mode, at_phone="wake word", listening=True)
    assert app.status().title == "Listening on your phone"
    assert app.menu == Menu("✋ 🎙 Phone", "Listening · Phone · Wake word", True)
    fixture.report(mode=mode)
    assert app.status().detail == before.detail
    assert app.menu == mac_menu
