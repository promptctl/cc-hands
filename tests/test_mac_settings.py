"""Use the real controller with a disposable Mac, fake devices and no application process."""

import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from test_application import MacApp
from test_speech_setup import Mac

from hands.daemon.application import Action
from hands.daemon.guidance import Page
from hands.daemon.settings import FIRST_BUTTON, Pane, Settings


def test_returning_to_settings_after_an_incomplete_setup_keeps_the_chosen_pane(tmp_path: Path) -> None:
    mac = MacApp(tmp_path)
    _ = mac.app.signed.checkpoint.write_bytes(b"voice")
    mac.desk.keyboard = False
    with ThreadPoolExecutor(max_workers=1) as work:
        window = Settings(mac.app, Mac(tmp_path).guide(), work)
        home = window.visit(Action.OPEN)
        assert not window.facts.keyboard and window.facts.microphone
        assert not mac.started and not mac.mac.requests and not mac.desk.permissions
        key = next(i for i, item in enumerate(home.buttons) if item.label == "Talk key")
        _ = window.visit(FIRST_BUTTON + key)
        mac.desk.keyboard = True
        _ = window.visit(Action.SHOW)
        assert window.pane == Pane.KEY and window.facts.keyboard
        assert not mac.started and not mac.mac.requests and not mac.desk.permissions


def test_a_late_transfer_cannot_replace_the_selected_pane(tmp_path: Path) -> None:
    mac = MacApp(tmp_path)
    entered, release = threading.Event(), threading.Event()

    def download() -> Page:
        entered.set()
        _ = release.wait()
        return Page("Installed", "Ready for speech", "")

    with ThreadPoolExecutor(max_workers=1) as work:
        window = Settings(mac.app, Mac(tmp_path).guide(), work)
        window.work(Pane.DOWNLOADS, download)
        try:
            _ = entered.wait()
            account = window.visit(Pane.ACCOUNT)
            assert window.visit(Action.SHOW).title == account.title
        finally:
            release.set()
        _ = window.jobs[Pane.DOWNLOADS].result()
        assert window.visit(Action.POLL).title == account.title
        assert window.pane == Pane.ACCOUNT
        assert window.visit(Pane.DOWNLOADS).title == "Installed"
        assert not mac.mac.requests


def test_a_limit_keeps_the_identity_and_same_plan_switch_available(tmp_path: Path) -> None:
    from claudelogin import auth_status
    from fakechildren import FakeChildren, exited

    from hands.brain.check import Result
    from hands.daemon import identity

    mac = MacApp(tmp_path)
    login = mac.mac
    login.signed_in()
    setup = mac.app.signed
    auth = FakeChildren(login.clock, {str(login.path): exited(0)})
    first = identity.change(setup, auth, "claudeai")
    assert first.user and "brain@example.com" in first.title
    assert not login.requests
    login.result = Result.LIMIT
    limited = identity.test_connection(setup, first.user)
    with ThreadPoolExecutor(max_workers=1) as work:
        window = Settings(mac.app, Mac(tmp_path).guide(), work)
        window.account = limited
        account = window.visit(Pane.ACCOUNT)
        assert "usage limit" in account.detail.lower() and "brain@example.com" in account.title
        assert {"Switch account", "Sign out"} <= {item.label for item in account.buttons}
        _ = window.visit(Action.SHOW)
        assert len(login.requests) == 1
    changed = auth_status(True).replace("brain@example.com", "different@example.com")
    login.children.programs[str(login.path)] = exited(0, changed.encode())
    second = identity.change(setup, auth, "claudeai")
    assert second.user and second.user.email == "different@example.com"
    assert identity.status(login.guide()).user == second.user
    assert all(call.env and call.env["CLAUDE_CONFIG_DIR"] == str(login.home.brain) for call in auth.asked)
    auth.programs[str(login.path)] = exited(1)
    cancelled = identity.change(setup, auth, "claudeai")
    assert cancelled.user == second.user and "didn’t finish" in cancelled.detail
    auth.programs[str(login.path)] = exited(0)
    login.signed_out()
    assert identity.change(setup, auth, None).user is None
    assert auth.asked[-1].argv[1:] == ("auth", "logout")


def test_paste_replace_and_remove_a_key_leave_the_browser_login_selected(tmp_path: Path) -> None:
    from claudelogin import auth_status
    from fakechildren import exited

    from hands.brain import apikey, configdir, process
    from hands.daemon import identity
    from hands.sessions.payload import Payload

    mac = MacApp(tmp_path)
    login = mac.mac
    login.signed_in()
    setup = mac.app.signed
    brain = login.home.brain
    process.select_billing(brain, "claudeai")
    with ThreadPoolExecutor(max_workers=1) as work:
        window = Settings(mac.app, Mac(tmp_path).guide(), work)
        account = window.visit(Pane.ACCOUNT)
        open_field = next(button for button in account.buttons if button.label == "API key…")
        open_field.run()
        form = window.panel()
        assert form.key_field
        form.buttons[0].run()
        assert not window.panel().key_field and not apikey.selected(brain)
        status = auth_status(True, "api_key").replace("/login managed key", apikey.SOURCE)
        login.children.programs[str(login.path)] = exited(0, status.encode())
        for key in ("example-first-key-0000000001", "example-replacement-0000000002"):
            window.edit_key()
            _ = window.visit(Action.SAVE_KEY, key)
            _ = window.jobs[Pane.ACCOUNT].result()
            saved = window.visit(Action.POLL)
            assert saved.title == "API key" and key.encode() not in saved.render(Pane.ACCOUNT)
            state = Payload.parse((brain / configdir.SETTINGS).read_bytes())
            assert state.mapping("env")[apikey.SOURCE] == key
            assert not configdir.unanswered(configdir.read(brain, setup.release, setup.parties.machine))
            assert process.selected_billing(brain) == "claudeai"
        login.children.programs[str(login.path)] = exited(0, auth_status(True).encode())
        restored = identity.use_key(setup, None)
        assert restored.user and restored.user.method == "claude.ai"
        assert not apikey.selected(brain) and not login.requests
