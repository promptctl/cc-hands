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
