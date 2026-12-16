"""Use the real controller with a disposable Mac, fake devices and no application process."""

import threading
from collections.abc import Awaitable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import override

import pytest
from test_application import MacApp
from test_speech_setup import Mac

from hands.brain.pinned import Write
from hands.daemon.application import Action
from hands.daemon.guidance import Page
from hands.daemon.panels import FIRST_BUTTON, Pane
from hands.daemon.settings import Settings


def test_returning_to_settings_after_an_incomplete_setup_keeps_the_chosen_pane(tmp_path: Path) -> None:
    mac = MacApp(tmp_path)
    _ = (mac.mac.home.root / "setup-speech").write_bytes(b"voice")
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
        assert "Installed" in window.visit(Pane.DOWNLOADS).detail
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
    mismatch = identity.change(setup, auth, "console")
    assert mismatch.user is None and "different login method" in mismatch.detail
    skipped = identity.test_connection(setup, first.user)
    assert "No test prompt" in skipped.detail and len(login.requests) == 1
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


def test_bad_key_paste_leaves_voice_and_the_form_open(tmp_path: Path) -> None:
    mac = MacApp(tmp_path)
    mac.mac.signed_in()
    _ = mac.app.voice.start()
    with ThreadPoolExecutor(max_workers=1) as work:
        window = Settings(mac.app, Mac(tmp_path).guide(), work)
        account = window.visit(Pane.ACCOUNT)
        next(button for button in account.buttons if button.label == "API key…").run()
        _ = window.visit(Action.SAVE_KEY, "one-key another-key")
        form = window.visit(Action.POLL)
        assert form.key_field and "without spaces" in form.detail
        assert Pane.ACCOUNT not in window.jobs
        assert mac.app.voice.active and mac.started[0].stops == 0


class GatedDownload(Mac):
    def __init__(self, root: Path) -> None:
        super().__init__(root)
        self.entered = threading.Event()
        self.release = threading.Event()

    @override
    def fetch(self, url: str, write: Write) -> Awaitable[None]:
        if url == "Speaker":
            self.entered.set()
            _ = self.release.wait()
        return super().fetch(url, write)


def test_switch_account_while_speech_is_paused_then_resume_after_reopening(tmp_path: Path) -> None:
    from claudelogin import auth_status
    from fakechildren import FakeChildren, exited

    from hands.brain.check import Result
    from hands.daemon import identity

    mac = MacApp(tmp_path)
    login = mac.mac
    login.signed_in()
    auth = FakeChildren(login.clock, {str(login.path): exited(0)})
    first = identity.change(mac.app.signed, auth, "claudeai")
    assert first.user
    login.result = Result.LIMIT
    limited = identity.test_connection(mac.app.signed, first.user)
    files = GatedDownload(tmp_path)

    with ThreadPoolExecutor(max_workers=2) as work:
        window = Settings(mac.app, files.guide(), work, lambda _: auth)
        window.account = limited
        start = window.visit(Pane.DOWNLOADS)
        assert window.files.remaining == 16 and not files.downloads
        assert all(not kept for _, _, kept in window.files.extras)
        start.buttons[0].run()
        try:
            assert files.entered.wait()
            window.panel().buttons[0].run()
            account = window.visit(Pane.ACCOUNT)
            assert "usage limit" in account.detail.lower()
            assert window.visit(Action.SHOW).title == account.title
            assert window.files.remaining == 8
            changed = auth_status(True).replace("brain@example.com", "other@example.com")
            login.children.programs[str(login.path)] = exited(0, changed.encode())
            next(action for action in account.buttons if action.label == "Switch account").run()
            _ = window.jobs[Pane.ACCOUNT].result()
            assert "other@example.com" in window.visit(Action.POLL).title
            paused = window.visit(Pane.DOWNLOADS)
            assert paused.buttons[0].label == "Resume"
            paused.buttons[0].run()
            files.release.set()
            _ = window.jobs[Pane.DOWNLOADS].result()
            assert "Local speech is ready" in window.visit(Action.POLL).detail
            assert window.files.remaining == 0 and files.downloads == ["English", "Speaker"]
            next(action for action in window.visit(Pane.HOME).buttons if action.label == "Start voice").run()
            assert len(mac.started) == 1
        finally:
            files.release.set()
            _ = window.shutdown()


def test_quitting_hands_while_paused_keeps_completed_files(tmp_path: Path) -> None:

    mac = MacApp(tmp_path)
    files = GatedDownload(tmp_path)

    with ThreadPoolExecutor(max_workers=1) as work:
        window = Settings(mac.app, files.guide(), work)
        window.visit(Pane.DOWNLOADS).buttons[0].run()
        try:
            assert files.entered.wait()
            window.panel().buttons[0].run()
        finally:
            files.release.set()
            _ = window.shutdown()
        assert window.jobs[Pane.DOWNLOADS].result().title == "Download cancelled"
        reopened = Settings(mac.app, files.guide(), work)
        assert reopened.files.remaining == reopened.files.installed == 8


def test_repair_asks_before_replacing_just_the_bad_file(tmp_path: Path) -> None:
    files = Mac(tmp_path)
    mac = MacApp(tmp_path)
    for asset in files.assets:
        asset.path.parent.mkdir(parents=True, exist_ok=True)
        _ = asset.path.write_bytes(files.data[asset.component])
    _ = files.assets[0].path.write_bytes(b"bad file")
    with ThreadPoolExecutor(max_workers=1) as work:
        window = Settings(mac.app, files.guide(), work)
        window.visit(Pane.DOWNLOADS).buttons[0].run()
        _ = window.jobs[Pane.DOWNLOADS].result()
        offer = window.visit(Action.POLL)
        assert not files.downloads and "English" in offer.detail
        assert "Repair" in offer.buttons[0].label
        offer.buttons[0].run()
        _ = window.jobs[Pane.DOWNLOADS].result()
        assert "Local speech is ready" in window.visit(Action.POLL).detail
        assert files.downloads == ["English"]


def test_removing_an_extra_does_not_stop_voice_or_remove_the_selection(tmp_path: Path) -> None:
    from hands.voice import voicechoice

    mac = MacApp(tmp_path)
    files = Mac(tmp_path)
    _ = mac.app.voice.start()
    with ThreadPoolExecutor(max_workers=1) as work:
        window = Settings(mac.app, files.guide(), work)
        voice, asset, _ = window.files.extras[0]
        asset.path.parent.mkdir(parents=True, exist_ok=True)
        _ = asset.path.write_bytes(bytes(asset.size))
        voicechoice.keep(files.home, voice)
        window.refresh()
        window.show_extras()
        window.visit(Pane.DOWNLOADS).buttons[1].run()
        _ = window.jobs[Pane.DOWNLOADS].result()
        assert "current voice" in window.visit(Action.POLL).detail
        assert window.files.extras[0][2]
        voicechoice.keep(files.home, voicechoice.DEFAULT)
        window.panel().buttons[1].run()
        _ = window.jobs[Pane.DOWNLOADS].result()
        window.collect()
        assert not window.files.extras[0][2]
        assert mac.app.voice.active and mac.started[0].stops == 0


@pytest.mark.parametrize("account_first", [True, False])
@pytest.mark.parametrize("sign_out", [True, False])
def test_pending_start_uses_the_final_identity_in_either_order(
    tmp_path: Path, account_first: bool, sign_out: bool
) -> None:
    from concurrent.futures import Future

    from hands.daemon import identity
    from hands.daemon.downloads import Transfer

    mac = MacApp(tmp_path)
    mac.mac.signed_in()
    setup = mac.app.signed
    _ = identity.prepare(setup)
    files = Mac(tmp_path)
    for asset in files.assets:
        asset.path.parent.mkdir(parents=True, exist_ok=True)
        _ = asset.path.write_bytes(files.data[asset.component])
    with ThreadPoolExecutor(max_workers=1) as work:
        window = Settings(mac.app, files.guide(), work)
        window.account = identity.status(setup)
        assert window.account.user
        if sign_out:
            mac.mac.signed_out()
        window.transfer = Transfer()
        auth, transfer = Future[Page](), Future[Page]()
        window.jobs.update({Pane.ACCOUNT: auth, Pane.DOWNLOADS: transfer})
        window.start()
        results = [(auth, identity.status(setup)), (transfer, Page("Ready", "", ""))]
        if not account_first:
            results.reverse()
        for job, result in results:
            assert not mac.started
            job.set_result(result)
            window.collect()
        assert len(mac.started) == (0 if sign_out else 1)


def test_input_monitoring_recovers_in_place_without_mic_or_recording(tmp_path: Path) -> None:
    from fakechildren import exited

    from hands.daemon import desktop

    mac = MacApp(tmp_path)
    desk = mac.desk
    desk.keyboard = False
    desk.fault = "refuse"
    desk.children.programs["/usr/bin/open"] = exited(1)
    with ThreadPoolExecutor(max_workers=1) as work:
        window = Settings(mac.app, Mac(tmp_path).guide(), work)
        key = window.visit(Pane.KEY)
        assert "No access" in key.title and "Hold" not in key.detail
        key.buttons[0].run()
        assert desk.permissions == ["key"] and not desk.attempts
        window.panel().buttons[0].run()
        _ = window.jobs[Pane.KEY].result()
        failed = window.visit(Action.POLL)
        assert "Privacy & Security → Input Monitoring" in failed.detail
        assert "Applications" in failed.detail
        assert "Privacy_ListenEvent" in desk.children.asked[-1].argv[1]
        _ = window.visit(Action.SHOW)
        next(item for item in window.panel().buttons if item.label == "Restart Hands").run()
        assert window.restart and window.shutdown()
        desk.children.programs["/usr/bin/open"] = exited(0)
        desktop.reopen(desk.children, Path("/Applications/Hands.app/Contents/MacOS/Hands"), window.pane)
        assert desk.children.asked[-1].argv == (
            "/usr/bin/open", "-n", "/Applications/Hands.app", "--args", "--settings", str(int(Pane.KEY))
        )
        desk.keyboard = True
        reopened = Settings(mac.launch(), Mac(tmp_path).guide(), work)
        reopened.select(Pane.KEY)
        assert "Hold right Shift" in reopened.visit(Action.OPEN).detail
        assert desk.permissions == ["key"] and not desk.attempts
        desk.keyboard = False
        assert "No access" in reopened.visit(Action.SHOW).title
        assert "Hold" not in reopened.panel().detail


def test_delayed_microphone_grant_while_talk_key_is_off(tmp_path: Path) -> None:
    from dataclasses import replace

    from hands.daemon import soundsettings
    from hands.daemon.audiosetup import Authorization
    from hands.daemon.soundsettings import Endpoint, System

    mac = MacApp(tmp_path)
    desk = mac.desk
    desk.keyboard = False
    desk.microphone = Authorization.UNDETERMINED
    devices = System(Endpoint("Mic", "Mic", ("Mic",)), Endpoint(None, "No output", ()), False)
    io = replace(soundsettings.installed(desk.home, desk.clock), scan=lambda: devices)
    with ThreadPoolExecutor(max_workers=1) as work:
        window = Settings(mac.app, Mac(tmp_path).guide(), work, audio=io)
        initial = window.visit(Pane.AUDIO)
        next(button for button in initial.buttons if button.label == "Open System Settings").run()
        _ = window.jobs[Pane.AUDIO].result()
        assert not desk.permissions
        next(button for button in window.visit(Action.POLL).buttons if button.label == "Request Microphone").run()
        assert desk.permissions == ["mic"] and not desk.attempts
        desk.microphone = Authorization.DENIED
        assert "No access" in window.visit(Action.SHOW).detail
        desk.microphone = Authorization.AUTHORIZED
        assert "Allowed" in window.visit(Action.SHOW).detail
        assert desk.permissions == ["mic"] and not desk.attempts


def test_rebinding_keys_replaces_the_running_tap_and_persists(tmp_path: Path) -> None:
    from hands.daemon import identity

    mac = MacApp(tmp_path)
    files = Mac(tmp_path)
    mac.mac.signed_in()
    _ = identity.prepare(mac.app.signed)
    for asset in files.assets:
        asset.path.parent.mkdir(parents=True, exist_ok=True)
        _ = asset.path.write_bytes(files.data[asset.component])
    with ThreadPoolExecutor(max_workers=1) as work:
        window = Settings(mac.app, files.guide(), work)
        window.account = identity.status(mac.app.signed)
        window.start()
        mac.holder = None
        window.visit(Pane.KEY).buttons[0].run()
        assert len(mac.started) == 2 and mac.started[0].stops == 1
        assert "Hold left Shift" in window.panel().detail
        assert "left Command" in Settings(mac.launch(), files.guide(), work).visit(Pane.KEY).detail


async def test_first_question_and_project_reply_after_taking_help(tmp_path: Path) -> None:
    await project_reply(tmp_path, help_first=True)


async def test_first_question_and_project_reply_after_skipping_help(tmp_path: Path) -> None:
    await project_reply(tmp_path, help_first=False)


async def project_reply(tmp_path: Path, *, help_first: bool) -> None:
    from fakechildren import FakeChildren, exited
    from test_draft_review import CORRECTED, QUESTION, SHOP, Conversation, call, start
    from test_draft_submission import apply, confirm
    from test_playback import ended, spoken

    from hands.daemon.panels import Panel

    mac = MacApp(tmp_path)
    files = Mac(tmp_path)
    login = mac.mac
    auth = FakeChildren(login.clock, {str(login.path): exited(1)})
    mac.desk.keyboard = False
    with ThreadPoolExecutor(max_workers=2) as work:
        window = Settings(mac.app, files.guide(), work, lambda _: auth)

        def choose(panel: Panel, label: str) -> Panel:
            index = next(i for i, item in enumerate(panel.buttons) if item.label.startswith(label))
            return window.visit(FIRST_BUTTON + index)

        first = window.visit(Action.OPEN)
        home = first if help_first else choose(first, "Home")
        _ = choose(choose(home, "Downloads"), "Download ")
        _ = window.jobs[Pane.DOWNLOADS].result()
        assert "Local speech is ready" in window.visit(Action.POLL).detail
        _ = choose(window.visit(Pane.ACCOUNT), "Sign in to Claude")
        _ = window.jobs[Pane.ACCOUNT].result()
        retry = window.visit(Action.POLL)
        assert "didn’t finish" in retry.detail and not mac.started
        login.signed_in()
        auth.programs[str(login.path)] = exited(0)
        _ = choose(retry, "Sign in to Claude")
        _ = window.jobs[Pane.ACCOUNT].result()
        assert "brain@example.com" in window.visit(Action.POLL).title
        _ = choose(window.visit(Pane.KEY), "Request Input Monitoring")
        _ = choose(window.visit(Pane.HOME), "Start voice")
        mac.report()
        assert window.visit(Action.POLL).title == "Hands is ready"
        window.dismiss()
        mac.report(listening=True)
        _ = window.visit(Action.POLL)
        assert mac.app.menu and "🎙" in mac.app.menu.title
        assert not login.requests and mac.desk.permissions == ["key"]

        desk = Conversation(tmp_path)
        assert "No sessions" in str((await call(desk, "session_overview", include_quiet=True))["says"])
        await start(desk)
        assert "Shop" in str((await call(desk, "session_overview", include_quiet=True))["says"])
        for discard in (True, False):
            staged = await call(desk, "stage_draft", session="Shop", text=QUESTION, resolutions=[])
            assert staged["says"] == f"Draft for Shop: {QUESTION}"
            edited = await call(desk, "amend_draft", original="the tests", text="just the unit tests", resolutions=[])
            assert edited["says"] == f"New draft for Shop: {CORRECTED}"
            assert not desk.writes
            if discard:
                _ = await call(desk, "discard_draft")
                assert not desk.sessions.pending_drafts
        receipt = confirm(desk)
        sent = await apply(desk, receipt)
        assert sent.message == "Sent the draft to Shop."
        assert desk.terminal.recipients == [SHOP]
        assert desk.shop.fritter and CORRECTED in desk.terminal.read[desk.shop.fritter]
        desk.replies[SHOP] = "Use make unit. No tests were run."
        result = await call(desk, "follow_session", which="listed", name="Shop")
        assert result["text"] == desk.replies[SHOP]
        line = str(result["text"])
        desk.player.handed(spoken(line))
        desk.player.played(ended(line))
        assert mac.app.voice.active and not mac.started[0].stops
        assert window.shutdown() and mac.started[0].stops == 1


@pytest.mark.parametrize("stage", ["voice", "ready"])
def test_739_reuses_login_speech_and_preferences_without_repeating_old_checks(tmp_path: Path, stage: str) -> None:
    from hands.daemon import identity
    from hands.voice import talkkey, voicechoice

    mac = MacApp(tmp_path)
    home = mac.mac.home
    mac.mac.signed_in()
    _ = identity.prepare(mac.app.signed)
    _ = (home.root / "setup-speech").write_text(stage)
    files = Mac(tmp_path)
    for asset in files.assets:
        asset.path.parent.mkdir(parents=True, exist_ok=True)
        _ = asset.path.write_bytes(files.data[asset.component])
    selected = voicechoice.Voice("alba")
    voicechoice.keep(home, selected)
    talkkey.select(home.root, talkkey.Side.LEFT)
    mac.desk.keyboard = stage == "ready"
    with ThreadPoolExecutor(max_workers=2) as work:
        app = mac.launch()
        window = Settings(app, files.guide(), work)
        _ = window.visit(Action.OPEN)
        assert window.pane == Pane.HOME
        _ = window.jobs[Pane.ACCOUNT].result()
        _ = window.visit(Action.POLL)
        assert window.account and window.account.user and "brain@example.com" in window.account.title
        assert app.voice.active == (stage == "ready")
        if stage == "voice":
            _ = window.visit(Pane.KEY)
            mac.desk.keyboard = True
            assert "Hold left Shift" in window.visit(Action.SHOW).detail
            next(button for button in window.visit(Pane.HOME).buttons if button.label == "Start voice").run()
        mac.report()
        assert "left Shift" in window.visit(Action.POLL).detail
        assert voicechoice.chosen(app.signed.home) == selected
        assert not mac.mac.requests and not mac.desk.permissions and not files.downloads
        assert window.shutdown()


def test_cancel_while_preparing_never_opens_browser_and_allows_retry(tmp_path: Path) -> None:
    from dataclasses import replace

    from fakechildren import FakeChildren, exited

    mac = MacApp(tmp_path)
    account = mac.mac
    auth = FakeChildren(account.clock, {str(account.path): exited(0)})
    entered, release = threading.Event(), threading.Event()

    def fetch(url: str, write: Write) -> Awaitable[None]:
        entered.set()
        _ = release.wait()
        return account.fetch(url, write)

    mac.app.signed = replace(mac.app.signed, source=replace(mac.app.signed.source, fetch=fetch))
    with ThreadPoolExecutor(max_workers=1) as work:
        window = Settings(mac.app, Mac(tmp_path).guide(), work, lambda _: auth)
        window.visit(Pane.ACCOUNT).buttons[0].run()
        try:
            _ = entered.wait()
            progress = window.panel()
            assert progress.title == "Preparing Claude Code"
            assert [item.label for item in progress.buttons] == ["Cancel"]
            progress.buttons[0].run()
        finally:
            release.set()
        _ = window.jobs[Pane.ACCOUNT].result()
        retry = window.visit(Action.POLL)
        assert "cancelled" in retry.detail and not auth.asked
        account.signed_in()
        retry.buttons[0].run()
        _ = window.jobs[Pane.ACCOUNT].result()
        assert "brain@example.com" in window.visit(Action.POLL).title and len(auth.asked) == 1


def test_bad_private_account_file_does_not_prevent_opening_settings(tmp_path: Path) -> None:
    from hands.brain import configdir

    mac = MacApp(tmp_path)
    brain = mac.mac.home.brain
    brain.mkdir(parents=True, exist_ok=True)
    settings = brain / configdir.SETTINGS
    _ = settings.write_text('{"env":42}')
    with ThreadPoolExecutor(max_workers=1) as work:
        window = Settings(mac.app, Mac(tmp_path).guide(), work)
        _ = window.visit(Action.OPEN)
        assert "Speech" in window.visit(Pane.DOWNLOADS).title
        problem = window.visit(Pane.ACCOUNT)
        assert str(settings) in problem.detail
        _ = settings.write_text("{}")
        problem.buttons[0].run()
        _ = window.jobs[Pane.ACCOUNT].result()
        assert window.visit(Action.POLL).title == "Claude Code needed"


def test_restore_a_missing_preferred_voice_during_a_conversation(tmp_path: Path) -> None:
    from dataclasses import replace

    from hands.daemon.panels import Button, Panel
    from hands.voice import voicechoice

    mac = MacApp(tmp_path)
    files = Mac(tmp_path)
    with ThreadPoolExecutor(max_workers=1) as work:
        window = Settings(mac.app, files.guide(), work)
        voice, asset, _ = window.files.extras[0]
        voicechoice.keep(files.home, voice)
        window.sound.pick("Voice")
        link = Button("Downloads", lambda: None)
        access = Panel("Allowed", "")
        missing = window.sound.panel(access, True, window.files, True, link)
        assert "unavailable" in missing.detail and voicechoice.spoken(voicechoice.DEFAULT) in missing.detail
        restored = replace(window.files, extras=((voice, asset, True),))
        choices = window.sound.panel(access, True, restored, True, link)
        assert f"Use {voicechoice.spoken(voice)}" in [item.label for item in choices.buttons]
