"""A new Mac and a development Mac opening the same application."""

from pathlib import Path

import pytest
from macapp import load_commands

from hands.daemon.desktop import application_home, environment
from hands.daemon.run import echo_cache
from hands.daemon.starting import invocation
from hands.sessions.home import default_home
from hands.voice import dtln, voicechoice


def test_help_is_offered_once_and_every_destination_is_permanent(tmp_path: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor

    from test_application import MacApp
    from test_speech_setup import Mac

    from hands.daemon.application import Action
    from hands.daemon.panels import FIRST_BUTTON, Pane
    from hands.daemon.settings import Settings

    mac = MacApp(tmp_path)
    files = Mac(tmp_path).guide()
    mac.desk.keyboard = False
    with ThreadPoolExecutor(max_workers=2) as work:
        window = Settings(mac.app, files, work)
        intro = window.visit(Action.OPEN)
        assert window.pane == Pane.HELP
        assert "⌘Q" in intro.detail
        assert "Which sessions are open?" in intro.detail
        assert "run claude" in intro.detail
        window.dismiss()
        _ = window.visit(Action.SHOW)
        assert window.pane == Pane.HOME
        assert not mac.started
        assert not mac.mac.requests
        assert not mac.desk.permissions
        reopened = Settings(mac.launch(), files, work)
        _ = reopened.visit(Action.OPEN)
        assert reopened.pane == Pane.HOME
        help_panel = reopened.visit(Action.HELP)
        for label, pane in [("Downloads", Pane.DOWNLOADS), ("Talk key", Pane.KEY), ("Account", Pane.ACCOUNT)]:
            button = next(i for i, item in enumerate(help_panel.buttons) if item.label == label)
            shown = reopened.visit(FIRST_BUTTON + button)
            assert reopened.pane == pane
            assert reopened.visit(pane).title == shown.title
            help_panel = reopened.visit(Pane.HELP)
        _ = reopened.visit(FIRST_BUTTON)
        assert reopened.pane == Pane.HOME
        _ = reopened.visit(Pane.KEY)
        mac.desk.keyboard = True
        assert "Allowed" in reopened.visit(Action.SHOW).title
        reopened.dismiss()
        mac.desk.keyboard = False
        assert "No access" in reopened.visit(Action.SHOW).title
        assert not mac.desk.permissions
        assert not mac.mac.requests


def test_help_uses_the_live_project_and_only_offers_a_draft_at_a_ready_prompt(tmp_path: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor

    from test_application import MacApp
    from test_speech_setup import Mac

    from hands.daemon.diagnostics import ProjectList
    from hands.daemon.panels import Pane
    from hands.daemon.settings import Settings

    mac = MacApp(tmp_path)
    with ThreadPoolExecutor(max_workers=1) as work:
        window = Settings(mac.app, Mac(tmp_path).guide(), work)
        window.select(Pane.HELP)
        name = "Store, Layout"
        window.resident.projects.projects = ProjectList((name,), "Busy")
        assert "Send it" not in window.panel().detail
        window.resident.projects.projects = ProjectList((name,), "Ready", name)
        text = window.panel().detail
        assert "Ask Store, Layout" in text
        assert "Just the unit tests" in text
        assert "Discard it" in text
        assert "Send it" in text
        assert "What did Store, Layout say?" in text
        assert not mac.mac.requests
        assert not mac.started


def test_fresh_install_keeps_the_same_local_history_across_launches(tmp_path: Path) -> None:
    first = application_home(tmp_path)
    _ = first.voice.write_text("Avery")
    assert application_home(tmp_path).voice.read_text() == "Avery"


@pytest.mark.parametrize("linked", [True, False])
def test_upgrade_and_development_never_share_settings(tmp_path: Path, *, linked: bool) -> None:
    existing = tmp_path / ".hands"
    dev = tmp_path / "custom" if linked else existing
    dev.mkdir()
    if linked:
        existing.symlink_to(dev)
    _ = (dev / "voice").write_text("Development")
    app = application_home(tmp_path)
    _ = app.voice.write_text("Release")
    assert (dev / "voice").read_text() == "Development"
    _ = existing.rename(tmp_path / "moved")
    assert application_home(tmp_path).voice.read_text() == "Release"


def test_a_second_development_home_is_never_claimed_or_followed(tmp_path: Path) -> None:
    (tmp_path / ".hands").mkdir()
    custom = tmp_path / "Library/Application Support/com.promptctl.hands/Data"
    custom.mkdir(parents=True)
    _ = (custom / "voice").write_text("Development")
    app = application_home(tmp_path)
    _ = app.voice.write_text("Release")
    assert (custom / "voice").read_text() == "Development"
    _ = app.root.rename(tmp_path / "saved")
    app.root.symlink_to(custom)
    with pytest.raises(OSError, match="Restore"):
        _ = application_home(tmp_path)


def test_developer_shell_cannot_select_the_app_runtime_or_state(tmp_path: Path) -> None:
    development = tmp_path / "developer"
    runtime = tmp_path / "Hands Application"
    app = application_home(tmp_path)
    inherited = dict.fromkeys(
        ("PYTHONPATH", "VIRTUAL_ENV", "HANDS_HOME", "PATH", "XDG_CACHE_HOME", "HF_HOME", "TMUX", "CLAUDE_CONFIG_DIR"),
        str(development),
    )
    inherited["HOME"] = str(tmp_path)
    child = environment(inherited, app, runtime)
    assert default_home(child).root == app.root
    assert child["HOME"] == str(tmp_path)
    assert child["PATH"].split(":")[0] == str(runtime / "bin")
    assert Path(child["HF_HOME"]).is_relative_to(app.root)
    assert echo_cache(app).is_relative_to(app.root)
    assert echo_cache(default_home(child)) == dtln.CACHE
    assert echo_cache(default_home(inherited)) == dtln.CACHE
    assert all(str(development) not in value for value in child.values())
    assert default_home(inherited).root == development
    dev = default_home(inherited)
    assert len({app.phone_port, app.hub_port, dev.phone_port, dev.hub_port}) == 4


@pytest.mark.parametrize("first", ["app", "checkout"])
@pytest.mark.parametrize("custom", [False, True])
def test_saving_a_voice_never_changes_the_other_login(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, first: str, *, custom: bool
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    settings = {"HANDS_HOME": str(tmp_path / "custom")} if custom else {}
    saved, other = voicechoice.VOICES[:2]
    if first == "app":
        voicechoice.keep(application_home(tmp_path), saved)
    else:
        checkout = default_home(settings)
        checkout.root.mkdir()
        voicechoice.keep(checkout, other)

    app = application_home(tmp_path)
    dev = default_home(settings)
    dev.root.mkdir(exist_ok=True)
    voicechoice.keep(app, saved)
    voicechoice.keep(dev, other)
    assert voicechoice.chosen(application_home(tmp_path)) == saved
    assert voicechoice.chosen(default_home(settings)) == other
    for home, label in ((app, "app"), (dev, "checkout")):
        home.brain.mkdir(exist_ok=True)
        _ = (home.brain / "settings.json").write_text(label)
        _ = home.status.write_text(label)
        _ = home.config.write_text(label)
    for reopened, label in ((application_home(tmp_path), "app"), (default_home(settings), "checkout")):
        assert (reopened.brain / "settings.json").read_text() == label
        assert reopened.status.read_text() == label
        assert reopened.config.read_text() == label
    assert dev.spool != app.spool
    assert dev.lock != app.lock
    assert invocation(dev, "run")[1:] == ["-P", "-m", "hands.daemon", "--home", str(dev.root), "run"]
    assert invocation(app, "run")[1:] == ["hands", "--home", str(app.root), "run"]


def test_shared_preview_location_is_left_intact_and_never_adopted(tmp_path: Path) -> None:
    support = tmp_path / "Library/Application Support/com.promptctl.hands"
    support.mkdir(parents=True)
    _ = (support / "location").write_text(".hands")
    old = tmp_path / ".hands"
    (old / "brain").mkdir(parents=True)
    _ = (old / "brain/login").write_text("original")
    _ = (old / "voice").write_text("previous")
    app = application_home(tmp_path)
    assert app.root.parent == support
    assert not app.brain.exists()
    _ = app.voice.write_text("fresh")
    assert application_home(tmp_path).voice.read_text() == "fresh"
    assert (old / "voice").read_text() == "previous"
    assert (old / "brain/login").read_text() == "original"


def test_minimum_macos_and_dependencies_come_from_load_commands() -> None:
    image = load_commands("""
Load command 0
    cmd LC_ID_DYLIB
   name /builder/lib.dylib (offset 24)
Load command 1
    cmd LC_BUILD_VERSION
  minos 15.2
    sdk 26.0
Load command 2
    cmd LC_LOAD_DYLIB
   name @rpath/audio.dylib (offset 24)
Load command 3
    cmd LC_RPATH
   path @loader_path/Shared Libraries (offset 12)
""")
    assert image.minimum == (15, 2)
    assert image.libraries == ("@rpath/audio.dylib",)
    assert image.paths == ("@loader_path/Shared Libraries",)


def test_unidentified_native_platform_cannot_be_advertised_as_supported() -> None:
    with pytest.raises(ValueError, match="arm64"):
        _ = load_commands("not a binary for this architecture")
