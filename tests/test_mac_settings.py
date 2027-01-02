"""Use the real controller with a disposable Mac, fake devices and no application process."""

import asyncio
import json
import threading
from collections.abc import Awaitable, Callable
from concurrent.futures import Executor, Future, ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import cast, override

import pytest
from fakeprocesses import Running
from faketerminals import FakeFritters
from test_application import MacApp
from test_discovery import Account as TerminalAccount
from test_speech_setup import Mac

from hands.brain.pinned import Write
from hands.core.session import Membership, SessionId
from hands.daemon.application import Action
from hands.daemon.audiosetup import ITermAutomation
from hands.daemon.operations import Operation
from hands.daemon.panels import Pane, Panel
from hands.daemon.playerlink import PlayerLink, Update
from hands.daemon.settings import Settings
from hands.daemon.speech import Sink
from hands.sessions.membership import record_hook
from hands.sessions.processes import ControllingTerminal


def action_id(window: Settings, panel: Panel, label: str) -> str:
    buttons = cast(list[dict[str, str]], json.loads(panel.render(window.pane, window.buttons))["buttons"])
    return next(button["id"] for button in buttons if button["label"].startswith(label))


def test_returning_to_settings_after_an_incomplete_setup_keeps_the_chosen_pane(tmp_path: Path) -> None:
    mac = MacApp(tmp_path)
    _ = (mac.mac.home.root / "setup-speech").write_bytes(b"voice")
    mac.desk.keyboard = False
    with ThreadPoolExecutor(max_workers=1) as work:
        window = Settings(mac.app, Mac(tmp_path).guide(), work)
        home = window.visit(Action.OPEN)
        assert not window.resident.access.keyboard
        assert window.resident.access.microphone
        assert not mac.started
        assert not mac.mac.requests
        assert not mac.desk.permissions
        _ = window.visit(Action.CHOOSE, action_id(window, home, "Talk key"))
        mac.desk.keyboard = True
        _ = window.visit(Action.SHOW)
        assert window.pane == Pane.KEY
        assert window.resident.access.keyboard
        assert not mac.started
        assert not mac.mac.requests
        assert not mac.desk.permissions


class Manual(Executor):
    """Release one accepted operation at a time, in the order specified by a test."""

    def __init__(self) -> None:
        self.queue: list[Callable[[], None]] = []

    @override
    def submit[T, **P](self, fn: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs) -> Future[T]:
        result = Future[T]()

        def run() -> None:
            if result.set_running_or_notify_cancel():
                try:
                    result.set_result(fn(*args, **kwargs))
                except Exception as error:
                    result.set_exception(error)

        self.queue.append(run)
        return result

    def run(self, index: int = 0) -> None:
        self.queue.pop(index)()


def test_a_published_downloads_link_survives_new_progress_text(tmp_path: Path) -> None:
    mac = MacApp(tmp_path)
    window = Settings(mac.app, Mac(tmp_path).guide(), Manual())
    library = window.resident.library
    library.files = replace(library.files, remaining=14_000_000)
    before = window.visit(Action.POLL)
    open_downloads = action_id(window, before, "Downloads")
    assert next(button.note for button in before.buttons if button.label == "Downloads") == "14 MB needed for speech"

    library.files = replace(library.files, remaining=6_000_000)
    after = window.visit(Action.POLL)
    assert next(button.note for button in after.buttons if button.label == "Downloads") == "6 MB needed for speech"
    assert window.visit(Action.CHOOSE, open_downloads).title == "Speech for this Mac"
    assert window.pane == Pane.DOWNLOADS


def test_an_old_download_click_cannot_accept_a_new_amount_with_the_same_label(tmp_path: Path) -> None:
    mac = MacApp(tmp_path)
    window = Settings(mac.app, Mac(tmp_path).guide(), Manual())
    library = window.resident.library
    _ = window.visit(Pane.DOWNLOADS)
    library.files = replace(library.files, remaining=1_100_000)
    original = window.visit(Action.POLL)
    consent = action_id(window, original, "Download 2 MB")

    library.files = replace(library.files, remaining=1_200_000)
    updated = window.visit(Action.POLL)
    revised = action_id(window, updated, "Download 2 MB")
    assert revised != consent
    _ = window.visit(Action.CHOOSE, consent)
    assert library.required.current is None
    _ = window.visit(Action.CHOOSE, revised)
    assert library.required.current is not None


def test_a_talk_key_click_from_before_voice_started_cannot_restart_it(tmp_path: Path) -> None:
    mac = MacApp(tmp_path)
    files = Mac(tmp_path)
    configured(mac, files)
    work = Manual()
    window = Settings(mac.app, files.guide(), work)
    _ = window.visit(Action.OPEN)
    before = window.visit(Pane.KEY)
    click = action_id(window, before, "Use left keys")
    assert not mac.app.voice.active

    work.run()
    running = window.visit(Action.POLL)
    assert mac.app.voice.active
    assert next(button.note for button in running.buttons if button.label == "Use left keys") == (
        "Restarts voice and clears drafts"
    )
    after = window.visit(Action.CHOOSE, click)
    assert "Hold right Shift" in after.detail
    assert len(mac.started) == 1
    assert mac.started[0].stops == 0


def test_a_sign_out_click_from_before_voice_started_cannot_interrupt_it(tmp_path: Path) -> None:
    mac = MacApp(tmp_path)
    files = Mac(tmp_path)
    configured(mac, files)
    files.assets[0].path.unlink()
    work = Manual()
    window = Settings(mac.app, files.guide(), work)
    _ = window.visit(Action.OPEN)
    downloads = window.visit(Pane.DOWNLOADS)
    _ = window.visit(Action.CHOOSE, action_id(window, downloads, "Download "))
    work.run()  # Let the account inspection finish while speech is still downloading.
    _ = window.visit(Action.POLL)
    account = window.visit(Pane.ACCOUNT)
    click = action_id(window, account, "Sign out")
    assert not mac.app.voice.active

    work.run()
    running = window.visit(Action.POLL)
    assert "Changing accounts stops the current conversation" in running.detail
    assert mac.app.voice.active
    after = window.visit(Action.CHOOSE, click)
    assert "Sign out" in [button.label for button in after.buttons]
    assert not window.resident.accounts.work.busy
    assert mac.started[0].stops == 0


def finish[T](work: Operation[T]) -> None:
    assert work.pending
    _ = work.pending.result()


def test_settings_shows_projects_before_connection_and_rechecks_iterm2_access(tmp_path: Path) -> None:
    mac = MacApp(tmp_path)
    terminal = TerminalAccount(tmp_path)
    mac.app.connection = terminal.setup.page
    mac.desk.iterm = ITermAutomation.from_status(-1744)
    fritters = FakeFritters()
    signed = mac.app.signed
    mac.app.signed = replace(signed, parties=replace(signed.parties, inspect_prompt=fritters.inspect))
    table = mac.mac.processes
    project = tmp_path / "Shop"
    opened = Running(
        4001, cwd=project, path=terminal.command, terminal=ControllingTerminal(5, foreground=True),
        environment={"CLAUDE_CONFIG_DIR": str(terminal.config)}, stdin=5, stdout=5,
    )
    table.add(opened)
    work = Manual()
    window = Settings(mac.app, Mac(tmp_path).guide(), work)

    def settled() -> Panel:
        panel = window.visit(Action.POLL)
        while work.queue:
            work.run()
            panel = window.visit(Action.POLL)
        return panel

    def click(panel: Panel, label: str) -> Panel:
        return window.visit(Action.CHOOSE, action_id(window, panel, label))

    pending = window.visit(Action.TERMINAL)
    assert "Checking for open Claude Code projects" in pending.results
    before = settled()
    assert "Shop · Open, connection needed" in before.results
    assert "Prompt ready" not in before.results
    assert "iTerm2 Automation needs consent" in before.detail
    assert not mac.desk.permissions
    _ = click(before, "Request iTerm2 access")
    assert mac.desk.permissions == ["automation"]

    mac.desk.iterm = ITermAutomation.from_status(-1743)
    _ = click(before, "Refresh projects")
    denied = settled()
    assert "iTerm2 Automation denied" in denied.detail
    assert "Privacy & Security → Automation" in denied.detail
    assert str(terminal.catalog.folder) in denied.detail

    _ = click(denied, "Open Automation settings")
    before = settled()
    assert mac.desk.children.asked[-1].argv[-1].endswith("?Privacy_Automation")
    assert "Shop · Open, connection needed" in before.results
    assert before.title == "Connect Claude Code"
    _ = click(before, "Connect sessions")
    connected = settled()
    assert "/reload-plugins" in connected.detail
    plugin_checks = len(terminal.asked)

    member = Membership(SessionId("shop"), opened.pid, project, project / "transcript.jsonl", None)
    now = signed.clock.wall().timestamp()
    record_hook(table, signed.home, "UserPromptSubmit", member, now)
    _ = click(connected, "Refresh projects")
    visible = settled()
    assert "Shop · Visible" in visible.results
    assert "connection needed" not in visible.results
    assert "Prompt ready" not in visible.results
    assert "iTerm2 Automation denied" in visible.detail

    table.end(opened.pid)
    table.add(replace(opened, pid=4002))
    socket = tmp_path / "shop.sock"
    fritters.listening[socket] = 4002
    record_hook(table, signed.home, "SessionStart", replace(member, pid=4002, fritter=socket), now)
    _ = click(visible, "Refresh projects")
    ready = settled()
    assert "Shop · Connected · Prompt ready" in ready.results
    assert "Start voice in Home" in ready.results
    assert "iTerm2 Automation denied" in ready.detail

    # Complete both reads while macOS still denies access, before Settings collects them.
    _ = click(ready, "Refresh projects")
    work.run()
    work.run()
    mac.desk.iterm = ITermAutomation.from_status(0)
    _ = click(ready, "Refresh projects")
    recovered = settled()
    assert recovered.results == ready.results
    assert "iTerm2 Automation allowed" in recovered.detail
    assert "Automation denied" not in recovered.detail
    assert all(button.label != "Open Automation settings" for button in recovered.buttons)
    assert len(terminal.asked) == plugin_checks
    assert not fritters.read
    assert mac.desk.permissions == ["automation"]


def test_a_late_transfer_cannot_replace_the_selected_pane(tmp_path: Path) -> None:
    mac = MacApp(tmp_path)
    work = Manual()
    window = Settings(mac.app, Mac(tmp_path).guide(), work)
    window.visit(Pane.DOWNLOADS).buttons[0].run()
    account = window.visit(Pane.ACCOUNT)
    window.dismiss()
    work.run()
    assert window.visit(Action.POLL).title == account.title
    assert window.visit(Action.SHOW).title == account.title
    assert window.pane == Pane.ACCOUNT
    assert "Local speech is ready" in window.visit(Pane.DOWNLOADS).detail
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
    assert first.user
    assert "brain@example.com" in first.title
    assert not login.requests
    login.result = Result.LIMIT
    limited = identity.check_connection(setup, first.user)
    assert isinstance(limited, identity.Identity)
    with ThreadPoolExecutor(max_workers=1) as work:
        window = Settings(mac.app, Mac(tmp_path).guide(), work)
        window.resident.accounts.current = limited
        account = window.visit(Pane.ACCOUNT)
        assert "usage limit" in account.detail.lower()
        assert "brain@example.com" in account.title
        assert {"Switch account", "Sign out"} <= {item.label for item in account.buttons}
        _ = window.visit(Action.SHOW)
        assert len(login.requests) == 1
    changed = auth_status(True).replace("brain@example.com", "different@example.com")
    login.children.programs[str(login.path)] = exited(0, changed.encode())
    mismatch = identity.change(setup, auth, "console")
    assert mismatch.user is None
    assert "different login method" in mismatch.detail
    skipped = identity.check_connection(setup, first.user)
    assert "No test prompt" in skipped.detail
    assert len(login.requests) == 1
    second = identity.change(setup, auth, "claudeai")
    assert second.user
    assert second.user.email == "different@example.com"
    assert identity.status(login.guide()).user == second.user
    assert all(call.env and call.env["CLAUDE_CONFIG_DIR"] == str(login.home.brain) for call in auth.asked)
    auth.programs[str(login.path)] = exited(1)
    cancelled = identity.change(setup, auth, "claudeai")
    assert cancelled.user == second.user
    assert "didn’t finish" in cancelled.detail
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
        assert not window.panel().key_field
        assert not apikey.selected(brain)
        status = auth_status(True, "api_key").replace("/login managed key", apikey.SOURCE)
        login.children.programs[str(login.path)] = exited(0, status.encode())
        for key in ("example-first-key-0000000001", "example-replacement-0000000002"):
            window.resident.accounts.edit_key()
            _ = window.visit(Action.SAVE_KEY, key)
            finish(window.resident.accounts.work)
            saved = window.visit(Action.POLL)
            assert saved.title == "API key"
            assert key.encode() not in saved.render(Pane.ACCOUNT, window.buttons)
            state = Payload.parse((brain / configdir.SETTINGS).read_bytes())
            assert state.mapping("env")[apikey.SOURCE] == key
            assert not configdir.unanswered(configdir.read(brain, setup.release, setup.parties.machine))
            assert process.selected_billing(brain) == "claudeai"
        login.children.programs[str(login.path)] = exited(0, auth_status(True).encode())
        restored = identity.use_key(setup, None)
        assert restored.user
        assert restored.user.method == "claude.ai"
        assert not apikey.selected(brain)
        assert not login.requests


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
        assert form.key_field
        assert "without spaces" in form.detail
        assert not window.resident.accounts.work.busy
        assert mac.app.voice.active
        assert mac.started[0].stops == 0


class GatedDownload(Mac):
    def __init__(self, root: Path) -> None:
        super().__init__(root)
        self.entered = threading.Event()
        self.closed = threading.Event()
        self.offsets: list[int] = []

    @override
    def fetch(self, url: str, write: Write) -> Awaitable[None]:
        async def blocked(sink: Sink) -> None:
            self.offsets.append(sink.received)
            if sink.received:
                sink(self.data[url][sink.received:])
                return
            self.downloads.append(url)
            sink(self.data[url][:3])
            self.entered.set()
            try:
                await asyncio.Future[None]()
            finally:
                self.closed.set()

        if url == "Speaker":
            assert isinstance(write, Sink)
            return blocked(write)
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
    limited = identity.check_connection(mac.app.signed, first.user)
    assert isinstance(limited, identity.Identity)
    files = GatedDownload(tmp_path)

    with ThreadPoolExecutor(max_workers=2) as work:
        window = Settings(mac.app, files.guide(), work, lambda _: auth)
        window.resident.accounts.current = limited
        start = window.visit(Pane.DOWNLOADS)
        assert window.resident.library.files.remaining == 16
        assert not files.downloads
        assert all(not kept for _, _, kept in window.resident.library.files.extras)
        start.buttons[0].run()
        try:
            assert files.entered.wait()
            window.panel().buttons[0].run()
            account = window.visit(Pane.ACCOUNT)
            assert "usage limit" in account.detail.lower()
            assert window.visit(Action.SHOW).title == account.title
            assert window.resident.library.files.remaining == 8
            changed = auth_status(True).replace("brain@example.com", "other@example.com")
            login.children.programs[str(login.path)] = exited(0, changed.encode())
            next(action for action in account.buttons if action.label == "Switch account").run()
            finish(window.resident.accounts.work)
            finish(window.resident.library.required.work)
            assert files.closed.is_set()
            assert "other@example.com" in window.visit(Action.POLL).title
            paused = window.visit(Pane.DOWNLOADS)
            assert paused.buttons[0].label == "Resume"
            paused.buttons[0].run()
            finish(window.resident.library.required.work)
            assert "Local speech is ready" in window.visit(Action.POLL).detail
            assert files.offsets == [0, 3]
            assert window.resident.library.files.remaining == 0
            assert files.downloads == ["English", "Speaker"]
            next(action for action in window.visit(Pane.HOME).buttons if action.label == "Start voice").run()
            assert len(mac.started) == 1
        finally:
            _ = window.resident.shutdown()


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
            _ = window.resident.shutdown()
        finish(window.resident.library.required.work)
        assert files.closed.is_set()
        reopened = Settings(mac.app, files.guide(), work)
        assert reopened.resident.library.files.remaining == reopened.resident.library.files.installed == 8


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
        finish(window.resident.library.required.work)
        offer = window.visit(Action.POLL)
        assert not files.downloads
        assert "English" in offer.detail
        assert "Repair" in offer.buttons[0].label
        offer.buttons[0].run()
        finish(window.resident.library.required.work)
        assert "Local speech is ready" in window.visit(Action.POLL).detail
        assert files.downloads == ["English"]


def test_removing_an_extra_does_not_stop_voice_or_remove_the_selection(tmp_path: Path) -> None:
    from hands.voice import voicechoice

    mac = MacApp(tmp_path)
    files = Mac(tmp_path)
    _ = mac.app.voice.start()
    with ThreadPoolExecutor(max_workers=1) as work:
        window = Settings(mac.app, files.guide(), work)
        voice, asset, _ = window.resident.library.files.extras[0]
        asset.path.parent.mkdir(parents=True, exist_ok=True)
        _ = asset.path.write_bytes(bytes(asset.size))
        voicechoice.keep(files.home, voice)
        window.resident.refresh()
        window.resident.library.toggle()
        window.visit(Pane.DOWNLOADS).buttons[1].run()
        finish(window.resident.library.optional.work)
        assert "current voice" in window.visit(Action.POLL).detail
        assert window.resident.library.files.extras[0][2]
        voicechoice.keep(files.home, voicechoice.DEFAULT)
        with voicechoice.voice_files(files.home):
            window.panel().buttons[1].run()
            assert window.resident.library.optional.work.pending
            _ = window.resident.library.optional.work.pending.exception()
            assert "in use" in window.visit(Action.POLL).detail
            assert window.resident.library.files.extras[0][2]
        window.panel().buttons[1].run()
        finish(window.resident.library.optional.work)
        _ = window.visit(Action.POLL)
        assert not window.resident.library.files.extras[0][2]
        assert mac.app.voice.active
        assert mac.started[0].stops == 0


@pytest.mark.parametrize("account_first", [True, False])
@pytest.mark.parametrize("sign_out", [True, False])
def test_pending_start_uses_the_final_identity_in_either_order(
    tmp_path: Path, account_first: bool, sign_out: bool
) -> None:
    from hands.daemon import identity

    mac = MacApp(tmp_path)
    mac.mac.signed_in()
    _ = identity.prepare(mac.app.signed)
    files = Mac(tmp_path)
    for asset in files.assets:
        asset.path.parent.mkdir(parents=True, exist_ok=True)
        _ = asset.path.write_bytes(files.data[asset.component])
    work = Manual()
    window = Settings(mac.app, files.guide(), work)
    if sign_out:
        mac.mac.signed_out()
    _ = window.visit(Action.OPEN)
    window.visit(Pane.DOWNLOADS).buttons[0].run()
    assert not mac.started
    work.run(0 if account_first else 1)
    _ = window.visit(Action.POLL)
    assert not mac.started
    work.run()
    _ = window.visit(Action.POLL)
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
        assert "No access" in key.title
        assert "Hold" not in key.detail
        key.buttons[0].run()
        assert desk.permissions == ["key"]
        assert not desk.attempts
        window.panel().buttons[0].run()
        finish(window.resident.access.key.work)
        failed = window.visit(Action.POLL)
        assert "Privacy & Security → Input Monitoring" in failed.detail
        assert "Applications" in failed.detail
        assert "Privacy_ListenEvent" in desk.children.asked[-1].argv[1]
        _ = window.visit(Action.SHOW)
        next(item for item in window.panel().buttons if item.label == "Restart Hands").run()
        assert window.restart
        assert window.resident.shutdown()
        desk.children.programs["/usr/bin/open"] = exited(0)
        desktop.reopen(desk.children, Path("/Applications/Hands.app/Contents/MacOS/Hands"), window.pane)
        assert desk.children.asked[-1].argv == (
            "/usr/bin/open", "-n", "/Applications/Hands.app", "--args", "--settings", str(int(Pane.KEY))
        )
        desk.keyboard = True
        reopened = Settings(mac.launch(), Mac(tmp_path).guide(), work)
        reopened.select(Pane.KEY)
        assert "Hold right Shift" in reopened.visit(Action.OPEN).detail
        assert desk.permissions == ["key"]
        assert not desk.attempts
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
        finish(window.resident.access.input.work)
        assert not desk.permissions
        next(button for button in window.visit(Action.POLL).buttons if button.label == "Request Microphone").run()
        assert desk.permissions == ["mic"]
        assert not desk.attempts
        desk.microphone = Authorization.DENIED
        assert "No access" in window.visit(Action.SHOW).detail
        desk.microphone = Authorization.AUTHORIZED
        assert "Allowed" in window.visit(Action.SHOW).detail
        assert desk.permissions == ["mic"]
        assert not desk.attempts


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
        window.resident.accounts.current = identity.status(mac.app.signed)
        window.resident.start()
        mac.holder = None
        window.visit(Pane.KEY).buttons[0].run()
        assert len(mac.started) == 2
        assert mac.started[0].stops == 1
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
            return window.visit(Action.CHOOSE, action_id(window, panel, label))

        first = window.visit(Action.OPEN)
        home = first if help_first else choose(first, "Home")
        _ = choose(choose(home, "Downloads"), "Download ")
        finish(window.resident.library.required.work)
        assert "Local speech is ready" in window.visit(Action.POLL).detail
        _ = choose(window.visit(Pane.ACCOUNT), "Sign in to Claude")
        finish(window.resident.accounts.work)
        retry = window.visit(Action.POLL)
        assert "didn’t finish" in retry.detail
        assert not mac.started
        login.signed_in()
        auth.programs[str(login.path)] = exited(0)
        _ = choose(retry, "Sign in to Claude")
        finish(window.resident.accounts.work)
        assert "brain@example.com" in window.visit(Action.POLL).title
        _ = choose(window.visit(Pane.KEY), "Request Input Monitoring")
        _ = choose(window.visit(Pane.HOME), "Start voice")
        mac.report()
        assert window.visit(Action.POLL).title == "Hands is ready"
        window.dismiss()
        mac.report(listening=True)
        _ = window.visit(Action.POLL)
        assert mac.app.menu
        assert "🎙" in mac.app.menu.title
        assert not login.requests
        assert mac.desk.permissions == ["key"]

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
        assert desk.shop.fritter
        assert CORRECTED in desk.terminal.read[desk.shop.fritter]
        desk.replies[SHOP] = "Use make unit. No tests were run."
        result = await call(desk, "follow_session", which="listed", name="Shop")
        assert result["text"] == desk.replies[SHOP]
        line = str(result["text"])
        desk.player.handed(spoken(line))
        desk.player.played(ended(line))
        assert mac.app.voice.active
        assert not mac.started[0].stops
        assert window.resident.shutdown()
        assert mac.started[0].stops == 1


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
        finish(window.resident.accounts.work)
        _ = window.visit(Action.POLL)
        assert window.resident.accounts.current
        assert window.resident.accounts.current.user
        assert "brain@example.com" in window.resident.accounts.current.title
        assert app.voice.active == (stage == "ready")
        if stage == "voice":
            _ = window.visit(Pane.KEY)
            mac.desk.keyboard = True
            assert "Hold left Shift" in window.visit(Action.SHOW).detail
            next(button for button in window.visit(Pane.HOME).buttons if button.label == "Start voice").run()
        mac.report()
        assert "left Shift" in window.visit(Action.POLL).detail
        assert voicechoice.chosen(app.signed.home) == selected
        assert not mac.mac.requests
        assert not mac.desk.permissions
        assert not files.downloads
        assert window.resident.shutdown()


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
        finish(window.resident.accounts.work)
        retry = window.visit(Action.POLL)
        assert "cancelled" in retry.detail
        assert not auth.asked
        account.signed_in()
        retry.buttons[0].run()
        finish(window.resident.accounts.work)
        assert "brain@example.com" in window.visit(Action.POLL).title
        assert len(auth.asked) == 1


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
        finish(window.resident.accounts.work)
        assert window.visit(Action.POLL).title == "Claude Code needed"


def test_restore_a_missing_preferred_voice_during_a_conversation(tmp_path: Path) -> None:
    from dataclasses import replace

    from hands.daemon.panels import Button, Panel
    from hands.voice import voicechoice

    mac = MacApp(tmp_path)
    files = Mac(tmp_path)
    with ThreadPoolExecutor(max_workers=1) as work:
        window = Settings(mac.app, files.guide(), work)
        voice, asset, _ = window.resident.library.files.extras[0]
        voicechoice.keep(files.home, voice)
        window.resident.sound.refresh()
        window.resident.sound.pick("Voice")
        link = Button("open-downloads", "Downloads", lambda: None)
        access = Panel("Allowed", "")
        missing = window.resident.sound.panel(access, True, window.resident.library.files, True, link)
        assert "unavailable" in missing.detail
        assert voicechoice.spoken(voicechoice.DEFAULT) in missing.detail
        restored = replace(window.resident.library.files, extras=((voice, asset, True),))
        choices = window.resident.sound.panel(access, True, restored, True, link)
        assert f"Use {voicechoice.spoken(voice)}" in [item.label for item in choices.buttons]


def configured(mac: MacApp, files: Mac) -> None:
    from hands.daemon import identity

    mac.mac.signed_in()
    _ = identity.prepare(mac.app.signed)
    for asset in files.assets:
        asset.path.parent.mkdir(parents=True, exist_ok=True)
        _ = asset.path.write_bytes(files.data[asset.component])


def test_optional_install_and_reopen_keep_known_damage_until_repaired(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import hashlib
    from dataclasses import replace

    from hands.voice import speechfiles, voicechoice

    mac = MacApp(tmp_path)
    files = Mac(tmp_path)
    configured(mac, files)
    _ = files.assets[0].path.write_bytes(b"bad file")
    pack = speechfiles.EMBEDDINGS
    name = next(name for name, _, _ in pack.files if Path(name).stem == "alba")
    data = b"sound"
    monkeypatch.setattr(speechfiles, "EMBEDDINGS", replace(pack, files=((name, len(data), hashlib.sha256(data).hexdigest()),)))
    voice = speechfiles.embeddings(files.home)[voicechoice.Voice("alba")]
    files.data[voice.pin.url] = data
    work = Manual()
    window = Settings(mac.app, files.guide(), work)
    _ = window.visit(Action.OPEN)
    window.visit(Pane.DOWNLOADS).buttons[0].run()
    work.run()
    work.run()
    repair = window.visit(Action.POLL)
    assert "Repair" in repair.buttons[0].label
    repair.buttons[1].run()
    window.panel().buttons[1].run()
    window.dismiss()
    work.run()
    _ = window.visit(Action.POLL)
    assert voice.path.read_bytes() == data
    assert "Voice installed" in window.visit(Action.SHOW).detail
    window.panel().buttons[0].run()
    assert "Repair" in window.panel().buttons[0].label
    home = window.visit(Pane.HOME)
    assert "Repair speech files" in [button.note for button in home.buttons]
    assert "Start voice" not in [button.label for button in home.buttons]
    assert mac.app.menu
    assert "needs" in mac.app.menu.detail
    assert not mac.started
    window.visit(Pane.DOWNLOADS).buttons[0].run()
    work.run()  # Home's project list
    work.run()
    assert "Local speech is ready" in window.visit(Action.POLL).detail
    assert files.downloads == [voice.pin.url, "English"]
    assert window.visit(Pane.HOME).buttons[0].label == "Start voice"
    assert mac.app.menu
    assert "start voice" in mac.app.menu.detail


def test_refused_quit_preserves_live_work_then_quit_cancels_stalled_optional_read(tmp_path: Path) -> None:
    from dataclasses import replace

    from hands.daemon import speech

    mac = MacApp(tmp_path)
    mac.finish()
    mac.report()
    mac.started[0].stuck = True
    files = Mac(tmp_path)
    entered, closed = threading.Event(), threading.Event()

    async def stalled(sink: Sink) -> None:
        sink(b"part")
        entered.set()
        try:
            await asyncio.Future[None]()
        finally:
            closed.set()

    def fetch(_url: str, sink: Sink) -> Awaitable[None]:
        return stalled(sink)

    with ThreadPoolExecutor(max_workers=1) as work:
        window = Settings(mac.app, replace(files.guide(), fetch=fetch), work)
        downloads = window.visit(Pane.DOWNLOADS)
        next(button for button in downloads.buttons if button.label.startswith("Additional")).run()
        window.panel().buttons[1].run()
        try:
            assert entered.wait()
            window.dismiss()
            assert not window.resident.shutdown()
            assert not closed.is_set()
            assert not mac.checks_closed.is_set()
            assert mac.app.voice.active
            assert "Pause" in [item.label for item in window.visit(Action.SHOW).buttons]
            mac.report()
            _ = window.visit(Action.PHONE)
            assert not mac.cancelled
        finally:
            mac.started[0].stuck = False
            assert window.resident.shutdown()
        finish(window.resident.library.optional.work)
        assert closed.is_set()
        assert mac.cancelled
        assert mac.checks_closed.is_set()
    assert not any(speech.complete(asset) for _, asset, _ in window.resident.library.files.extras)
    assert not list(files.home.root.glob(".speech-*.part"))


def test_cancel_before_admission_never_opens_the_transport(tmp_path: Path) -> None:
    work = Manual()
    files = Mac(tmp_path)
    window = Settings(MacApp(tmp_path).app, files.guide(), work)
    window.visit(Pane.DOWNLOADS).buttons[0].run()
    window.panel().buttons[1].run()
    work.run()
    assert "Download cancelled" in window.visit(Action.POLL).detail
    assert not files.downloads


def test_failed_talk_key_save_restarts_the_usable_binding(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from hands.voice import talkkey

    def refuse(_root: Path, _selection: talkkey.Side) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(talkkey, "select", refuse)
    mac = MacApp(tmp_path)
    files = Mac(tmp_path)
    configured(mac, files)
    work = Manual()
    window = Settings(mac.app, files.guide(), work)
    _ = window.visit(Action.OPEN)
    work.run()
    _ = window.visit(Action.POLL)
    mac.holder = None
    window.visit(Pane.KEY).buttons[0].run()
    assert "disk full" in window.panel().detail
    assert "Hold right Shift" in window.panel().detail
    assert mac.app.voice.active
    assert len(mac.started) == 2


def test_failed_scan_is_not_a_claim_that_no_projects_are_open(tmp_path: Path) -> None:
    from hands.daemon.diagnostics import ProjectList

    def refuse() -> ProjectList:
        raise OSError("offline")

    work = Manual()
    window = Settings(MacApp(tmp_path).app, Mac(tmp_path).guide(), work)
    window.resident.projects.scan.begin(refuse)
    _ = window.visit(Action.HELP)
    work.run()
    empty_guidance = "Open a chat in Codex Desktop"
    failed = window.visit(Action.POLL).detail
    assert "Couldn’t check" in failed
    assert empty_guidance not in failed
    work.run()
    empty = window.visit(Action.POLL).detail
    assert empty_guidance in empty
    assert "Couldn’t check" not in empty


@pytest.mark.parametrize("dismiss", [False, True], ids=["quit", "dismiss"])
def test_withdrawing_the_connection_prompt_preserves_the_login(tmp_path: Path, dismiss: bool) -> None:
    from dataclasses import replace

    from hands.brain.check import Result
    from hands.voice.backends import Account

    mac = MacApp(tmp_path)
    files = Mac(tmp_path)
    configured(mac, files)
    mac.desk.keyboard = False
    entered, closed = threading.Event(), threading.Event()

    def prove(_path: Path, _user: Account, _model: str) -> Awaitable[Result]:
        async def pending() -> Result:
            entered.set()
            try:
                return await asyncio.Future[Result]()
            finally:
                closed.set()

        return pending()

    mac.app.signed = replace(mac.app.signed, prove=prove)
    with ThreadPoolExecutor(max_workers=1) as work:
        window = Settings(mac.app, files.guide(), work)
        _ = window.visit(Action.OPEN)
        finish(window.resident.accounts.work)
        _ = window.visit(Action.POLL)
        account = window.visit(Pane.ACCOUNT)
        next(button for button in account.buttons if button.label == "Test connection").run()
        try:
            assert entered.wait()
            if dismiss:
                window.dismiss()
                finish(window.resident.accounts.work)
                _ = window.visit(Action.POLL)
                assert closed.is_set()
                assert window.resident.accounts.ready
        finally:
            assert window.resident.shutdown()
    assert closed.is_set()


def test_voice_start_refusal_is_repaired_in_place_without_an_extra_login(tmp_path: Path) -> None:
    from hands.daemon.starting import Remedy
    from hands.sessions.waitstatus import Exited

    mac = MacApp(tmp_path)
    files = Mac(tmp_path)
    configured(mac, files)
    work = Manual()
    window = Settings(mac.app, files.guide(), work)
    _ = window.visit(Action.OPEN)
    work.run()
    _ = window.visit(Action.POLL)
    calls = len(mac.mac.children.asked)
    mac.started[0].result = Exited(Remedy.SPEECH)
    mac.holder = None
    refused = window.visit(Action.POLL)
    assert "Repair speech files" in [action.note for action in refused.buttons]
    assert "Start voice" not in [action.label for action in refused.buttons]
    window.visit(Pane.DOWNLOADS).buttons[0].run()
    work.run()
    _ = window.visit(Action.POLL)
    home = window.visit(Pane.HOME)
    assert home.buttons[0].label == "Start voice"
    assert "couldn’t start" not in home.title
    assert len(mac.mac.children.asked) == calls


def test_quit_can_precede_a_queued_account_change(tmp_path: Path) -> None:
    mac = MacApp(tmp_path)
    files = Mac(tmp_path)
    work = Manual()
    window = Settings(mac.app, files.guide(), work)
    window.visit(Pane.ACCOUNT).buttons[0].run()
    assert window.resident.shutdown()
    work.run()
    assert not mac.mac.downloads
    assert not mac.mac.children.asked


def test_connection_loss_offers_resume_using_only_the_missing_bytes(tmp_path: Path) -> None:
    from dataclasses import replace

    mac = MacApp(tmp_path)
    files = Mac(tmp_path)
    offsets: list[tuple[str, int]] = []

    async def fetch(url: str, sink: Sink) -> None:
        offsets.append((url, sink.received))
        if len(offsets) == 1:
            sink(files.data[url][:3])
            raise TimeoutError
        sink(files.data[url][sink.received:])

    work = Manual()
    read: Callable[[str, Sink], Awaitable[None]] = fetch
    window = Settings(mac.app, replace(files.guide(), fetch=read), work)
    window.visit(Pane.DOWNLOADS).buttons[0].run()
    work.run()
    interrupted = window.visit(Action.POLL)
    assert "interrupted" in interrupted.detail
    assert interrupted.buttons[0].label == "Resume"
    interrupted.buttons[0].run()
    work.run()
    assert "Local speech is ready" in window.visit(Action.POLL).detail
    assert offsets == [("English", 0), ("English", 3), ("Speaker", 0)]


def test_pausing_during_local_verification_reaps_the_probe_before_resume(tmp_path: Path) -> None:
    from dataclasses import replace

    mac = MacApp(tmp_path)
    files = Mac(tmp_path)
    entered, closed = threading.Event(), threading.Event()

    async def verify() -> str | None:
        if closed.is_set():
            return await files.prove()
        entered.set()
        try:
            return await asyncio.Future[str | None]()
        finally:
            closed.set()

    with ThreadPoolExecutor(max_workers=1) as work:
        check: Callable[[], Awaitable[str | None]] = verify
        window = Settings(mac.app, replace(files.guide(), prove=check), work)
        window.visit(Pane.DOWNLOADS).buttons[0].run()
        try:
            assert entered.wait()
            window.panel().buttons[0].run()
            finish(window.resident.library.required.work)
            assert closed.is_set()
            paused = window.visit(Action.POLL)
            assert paused.buttons[0].label == "Resume"
            paused.buttons[0].run()
            finish(window.resident.library.required.work)
            assert "Local speech is ready" in window.visit(Action.POLL).detail
            assert files.downloads == ["English", "Speaker"]
        finally:
            _ = window.resident.shutdown()


def test_refused_switch_preserves_the_confirmed_account_and_live_voice(tmp_path: Path) -> None:
    mac = MacApp(tmp_path)
    files = Mac(tmp_path)
    configured(mac, files)
    work = Manual()
    window = Settings(mac.app, files.guide(), work)
    _ = window.visit(Action.OPEN)
    work.run()
    _ = window.visit(Action.POLL)
    [voice] = mac.started
    voice.stuck = True
    mac.report()
    account = window.visit(Pane.ACCOUNT)
    confirmed = window.resident.accounts.current
    next(button for button in account.buttons if button.label == "Switch account").run()
    work.run()
    refused = window.visit(Action.POLL)
    assert window.resident.accounts.current is confirmed
    assert "still stopping" in refused.detail
    assert refused.title == account.title
    assert window.resident.accounts.ready
    assert mac.app.voice.active
    assert mac.started == [voice]
    assert not mac.mac.requests


def test_the_player_outlives_settings_and_ignores_superseded_reads_and_runs(tmp_path: Path) -> None:
    mac = MacApp(tmp_path)
    mac.finish()
    mac.report()
    work = Manual()
    window = Settings(mac.app, Mac(tmp_path).guide(), Manual())
    published: list[bytes | None] = []
    failures: list[str] = []
    requests: list[tuple[str | None, str | None]] = []

    async def reply(seen: str | None, action: str | None) -> Update:
        requests.append((seen, action))
        if action == "output":
            raise OSError("reply lost")
        return Update(str(len(requests)), (action or "read").encode())

    def fetch(_started: str, seen: str | None, action: str | None) -> Awaitable[Update]:
        return reply(seen, action)

    link = window.resident.player = PlayerLink(work, fetch, published.append, failures.append)
    poll = window.resident.poll
    _ = poll()
    work.run()  # The initial read has an answer. A click arrives before it could be consumed.
    window.dismiss()
    link.choose("mic")
    link.choose("hide")
    work.run()
    _ = poll()
    assert not published
    work.run()
    _ = poll()
    assert requests == [(None, None), (None, "mic"), (None, "hide")]
    assert published == [b"hide"]
    link.choose("output")
    work.run()  # canceled long poll
    work.run()
    _ = poll()
    assert published[-1] is None
    assert failures == ["reply lost"]
    work.run()
    _ = poll()
    assert requests[-2:] == [("3", "output"), (None, None)]
    assert published[-1] == b"read"
    work.run()
    mac.mac.clock.advance(1)
    mac.report()
    _ = poll()
    assert published[-2:] == [b"read", None]
    work.run()
    _ = poll()
    assert requests[-1] == (None, None)
    assert published[-1] == b"read"
    window.resident.stop_work()
    work.run()
    assert published[-1] is None
    assert len(requests) == 7


def test_show_after_an_immediate_hide_redraws_even_the_same_view(tmp_path: Path) -> None:
    mac = MacApp(tmp_path)
    mac.finish()
    mac.report()
    owner = mac.app.voice.read()
    assert mac.app.available(owner)
    work = Manual()
    shown: list[bytes | None] = []

    def fetch(_started: str, _seen: str | None, action: str | None) -> Awaitable[Update]:
        async def reply() -> Update:
            return Update("hidden", b"hidden") if action == "hide" else Update("visible", b"visible")

        return reply()

    link = PlayerLink(work, fetch, shown.append, pytest.fail)
    link.follow(owner)
    work.run()
    link.follow(owner)
    assert shown == [b"visible"]
    link.choose("hide")
    link.choose("show")
    work.run()  # superseded read
    work.run()
    link.follow(owner)
    work.run()
    link.follow(owner)
    assert shown == [b"visible", b"visible"]
    link.follow(None)
