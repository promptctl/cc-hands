"""Operate the installed guide's controls with a disposable login, audio callbacks and a supervised voice process."""

import asyncio
import threading
from collections.abc import Awaitable
from dataclasses import dataclass, replace
from datetime import timedelta
from pathlib import Path

import pytest
from claudelogin import auth_status
from fakechildren import exited
from test_account_setup import Mac
from test_audio_setup import Desk, click
from test_threads import Untimed

from hands.brain import process
from hands.daemon import audiosetup, service
from hands.daemon.application import Action, Application
from hands.daemon.guidance import Page
from hands.daemon.run import Startup
from hands.daemon.starting import Remedy
from hands.sessions import heartbeat
from hands.sessions.waitstatus import Exited
from hands.threads import tell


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
        audio = replace(self.desk.setup(), checkpoint=signed.checkpoint, proceed=lambda: app.confirmed())
        app = Application(
            service_handle,
            signed,
            audio,
            lambda: Page("Welcome", "", "Start"),
            speech,
            lambda: Page("Terminal", "", "Back", app.status),
        )
        return app

    def report(self, *, expired: bool = False, listening: bool = False, starting: bool = False) -> None:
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
                heartbeat.Run(None, listening, (heartbeat.LOGIN_EXPIRED,) if expired else ()),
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
        (Remedy.ACCESS, "Check permissions"),
        (Remedy.ACCOUNT, "Check sign-in"),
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
    assert not fixture.app.menu
    assert len(fixture.started) == 1
    if action == "Try again":
        assert click(failed, action).title == "Starting voice"
        assert len(fixture.started) == 2
    if action == "Repair speech":
        assert click(failed, action).title == "Local speech"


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
