"""Terminal installation consent and recovery on an account with its own commands and login."""

import shutil
from collections.abc import Awaitable, Mapping
from pathlib import Path
from typing import override

import pytest
from claudelogin import auth_status
from conftest import executable
from fakechildren import FakeChildren, exited
from fixtures import pins

from hands.brain import pinned
from hands.daemon import terminal
from hands.daemon.desktop import Page, TerminalSetup
from hands.sessions import wrapper
from hands.sessions.child import Outcome
from hands.sessions.home import Home
from hands.sessions.wide import WideEvent
from hands.sessions.wrapper import shim_script
from hands.virtualclock import VirtualClock

BUILD = b"controlled native release"
VERSION = pins.of(BUILD)
FRAME = b"private login greeting\0Hands\0"


class Account(FakeChildren):
    """A controlled shell and publisher. The install, PATH selection and identity checks run normally."""

    def __init__(self, home: Path) -> None:
        super().__init__(VirtualClock(), {"/usr/bin/codesign": exited(0)})
        self.login = terminal.Login.of(
            {"HOME": str(home), "SHELL": "/bin/zsh", "PATH": "/finder"}, Home(home / "private hands")
        )
        self.search = str(home / "commands")
        self.kind = "none"
        self.first = ""
        self.status = exited(1, FRAME + b"2.1.299 (Claude Code)\n" + auth_status(False).encode())
        self.download: bytes | None = BUILD
        self.fetches = 0
        self.checked: list[bytes] = []
        self.events: list[WideEvent] = []

    @override
    def run_blocking(
        self, *argv: str, limit: float, cwd: Path | None = None, env: Mapping[str, str] | None = None
    ) -> Outcome:
        if argv[0] == "/usr/bin/codesign":
            self.checked.append(Path(argv[-1]).read_bytes())
        if argv[0] == "/usr/bin/script":
            fields = (
                self.kind,
                self.first,
                self.search,
                str(self.login.account / "managed"),
                str(self.login.account),
                "none",
                "",
                "",
            )
            probe = exited(0, FRAME + "\0".join(fields).encode())
            self.programs[argv[0]] = probe if argv[-1] == terminal.PROBE else self.status
        return super().run_blocking(*argv, limit=limit, cwd=cwd, env=env)

    def fetch(self, url: str, write: pinned.Write) -> Awaitable[None]:
        assert url.endswith("/claude")
        self.fetches += 1
        if self.download is None:
            raise TimeoutError
        _ = write(self.download)
        return self.clock.sleep(0)

    def guide(self) -> TerminalSetup:
        source = pinned.Source(pinned.RELEASE.url, self.fetch, (TimeoutError,))
        return TerminalSetup(self.login, self, self.events.append, VERSION, source)

    def existing(self, path: Path) -> None:
        self.first = str(path)
        self.kind = "command"
        self.search = str(path.parent)


def click(page: Page, name: str) -> Page:
    assert page.action == name
    assert page.advance is not None
    return page.advance()


@pytest.mark.parametrize("received", [None, b"bad download"])
def test_close_failed_install_and_retry_are_separate_decisions(tmp_path: Path, received: bytes | None) -> None:
    account = Account(tmp_path)
    account.download = received
    declined = account.guide().page()
    assert declined.action == "Install Claude Code"
    reopened = account.guide().page()
    assert account.fetches == 0
    retry = click(reopened, "Install Claude Code")
    assert "verify" in retry.detail
    assert not account.login.command.is_symlink()
    account.download = BUILD
    offer = click(retry, "Try again")
    assert account.fetches == 1
    connect = click(offer, "Install Claude Code")
    assert connect.action == "Set up Terminal"
    assert account.login.command.read_bytes() == BUILD
    assert account.fetches == 2
    assert account.guide().page().action == "Set up Terminal"
    assert not (tmp_path / ".zlogin").exists()
    assert account.fetches == 2


def test_racing_installer_keeps_its_command_and_an_interrupted_link_can_resume(tmp_path: Path) -> None:
    account = Account(tmp_path)
    command = executable(account.login.command, "another program")
    source = account.guide().source
    with pytest.raises(FileExistsError):
        terminal.install(account.login, VERSION, source)
    assert command.read_text() == "another program"
    command.unlink()
    terminal.install(account.login, VERSION, source)
    assert command.read_bytes() == BUILD
    assert account.fetches == 1


def test_existing_version_directory_is_never_overwritten(tmp_path: Path) -> None:
    account = Account(tmp_path)
    target = executable(tmp_path / ".local/share/claude/versions" / VERSION.version, "unverified")
    page = click(account.guide().page(), "Install Claude Code")
    assert "failed verification" in page.detail
    assert target.read_text() == "unverified"
    assert not account.login.command.is_symlink()


@pytest.mark.parametrize("kind", ["alias", "function"])
def test_a_new_conflict_cannot_turn_an_earlier_click_into_permission(tmp_path: Path, kind: str) -> None:
    account = Account(tmp_path)
    install = account.guide().page()
    account.kind = kind
    problem = click(install, "Install Claude Code")
    assert kind in problem.detail
    assert account.fetches == 0
    account.kind = "none"
    assert click(problem, "Try again").action == "Install Claude Code"


def test_no_execution_until_publisher_verification_and_no_private_output_in_failure(tmp_path: Path) -> None:
    account = Account(tmp_path)
    candidate = executable(tmp_path / "tools/claude", "foreign program")
    account.existing(candidate)
    account.programs["/usr/bin/codesign"] = exited(1)
    refused = account.guide().page()
    assert "verified native" in refused.detail
    assert [a.argv[0] for a in account.asked] == ["/usr/bin/script", "/usr/bin/codesign"]
    assert "-R=" + terminal.CLAUDE_CODE in account.asked[-1].argv
    assert candidate.read_text() == "foreign program"
    account.programs["/usr/bin/codesign"] = exited(0)
    account.status = exited(1, FRAME + b"2.1.308 (Claude Code)\nprivate API token")
    broken = click(refused, "Try again")
    assert "couldn’t report" in broken.detail
    assert "private" not in broken.detail + repr(account.events)
    account.status = exited(0, FRAME + b"wrong program")
    assert "version" in click(broken, "Try again").detail


@pytest.mark.parametrize("signed_in", [True, False])
def test_only_real_claude_behind_developer_shim_is_asked_in_its_own_login(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, signed_in: bool
) -> None:
    account = Account(tmp_path)
    monkeypatch.setattr(wrapper, "PACKAGED", executable(tmp_path / "app/fritter", "development"))
    fritter = executable(tmp_path / "dev/fritter", "development")
    shim = executable(fritter.with_name("claude"), shim_script(fritter))
    ordinary = executable(tmp_path / "native/claude", "native")
    account.existing(shim)
    account.search += ":" + str(ordinary.parent)
    account.status = exited(
        int(not signed_in), FRAME + b"2.1.299 (Claude Code)\r\n" + auth_status(signed_in, "api_key").encode()
    )
    actual = terminal.inspect(account.login, account)
    assert actual == terminal.Ready(ordinary, tmp_path / "managed", "2.1.299", signed_in)
    assert account.checked == [b"native"]
    assert account.asked[-2].argv[-1] in account.asked[-1].argv[-1]
    assert "DISABLE_AUTOUPDATER=1" in account.asked[-1].argv[-1]
    page = account.guide().page()
    assert ("keep using" if signed_in else "first run claude") in page.detail
    assert "trust" in page.detail
    assert "own sign-in" in page.detail
    assert "example.com" not in repr(account.events) + page.detail
    assert account.fetches == 0
    assert shim.read_text() == shim_script(fritter)


def test_terminal_integration_refuses_linked_or_ineffective_profiles(tmp_path: Path) -> None:
    account = Account(tmp_path)
    _ = executable(account.login.command, "native")
    original = tmp_path / "developer profile"
    _ = original.write_text("keep me")
    profile = tmp_path / ".zlogin"
    profile.symlink_to(original)
    blocked = click(account.guide().page(), "Set up Terminal")
    assert "link" in blocked.detail
    assert original.read_text() == "keep me"
    profile.unlink()
    _ = profile.write_text("export EXAMPLE=kept")
    no_change = click(click(blocked, "Try again"), "Set up Terminal")
    assert "still can’t find" in no_change.detail
    once = profile.read_text()
    assert once.startswith("export EXAMPLE=kept\n")
    assert "already includes" in click(click(no_change, "Try again"), "Set up Terminal").detail
    assert profile.read_text() == once


@pytest.mark.parametrize("reachable", [True, False])
def test_never_offer_or_run_the_brain_as_an_ordinary_command(tmp_path: Path, *, reachable: bool) -> None:
    account = Account(tmp_path)
    private = executable(VERSION.claude(account.login.home.brain), "private runtime")
    candidate = account.login.command
    candidate.parent.mkdir(parents=True)
    candidate.symlink_to(private)
    if reachable:
        account.existing(candidate)
    page = account.guide().page()
    assert "private Claude Code" in page.detail
    assert [asked.argv[-1] for asked in account.asked] == [terminal.PROBE]
    assert account.fetches == 0


def test_regular_executable_cannot_use_the_private_configuration(tmp_path: Path) -> None:
    account = Account(tmp_path)
    account.existing(executable(tmp_path / "native/claude", "ordinary"))
    (tmp_path / "managed").symlink_to(account.login.home.brain)
    page = account.guide().page()
    assert "private Claude Code" in page.detail
    assert [asked.argv[-1] for asked in account.asked] == [terminal.PROBE]


def test_a_different_helper_needs_consent_bound_to_its_actual_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    account = Account(tmp_path)
    monkeypatch.setattr(wrapper, "PACKAGED", executable(tmp_path / "app/fritter", "packaged"))
    helper = executable(tmp_path / "dev/fritter", "unrelated")
    shim = executable(helper.with_name("claude"), shim_script(helper))
    account.existing(shim)
    ordinary = executable(tmp_path / "native/claude", "native")
    account.search += ":" + str(ordinary.parent)
    account.status = exited(0, FRAME + auth_status(True).encode())
    offer = account.guide().page()
    assert str(helper) in offer.detail
    assert helper.read_text() == "unrelated"
    _ = helper.write_text("different build")
    another = click(offer, "Run this helper once")
    assert [attempt.argv[-1] for attempt in account.asked if attempt.argv[0] == "/usr/bin/script"] == [
        terminal.PROBE
    ] * 2
    result = click(another, "Run this helper once")
    assert "wrapper" in result.detail
    assert str(helper) not in account.asked[-1].argv[-1]
    assert helper.read_text() == "different build"


@pytest.mark.parametrize("replacement", [True, False])
def test_disconnect_preserves_a_concurrent_profile_edit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, replacement: bool
) -> None:
    profile = tmp_path / "login"
    _ = profile.write_bytes(b"before\ncommands\n")
    copystat = shutil.copystat

    def edit(source: Path, destination: Path) -> None:
        copystat(source, destination)
        if replacement:
            other = tmp_path / "replacement"
            _ = other.write_bytes(b"after!\ncommands\n")
            _ = other.replace(profile)
        else:
            _ = profile.write_bytes(b"after!\ncommands\n")

    monkeypatch.setattr(shutil, "copystat", edit)
    with pytest.raises(terminal.Conflict, match="changed"):
        terminal.amend(profile, b"commands\n", remove=True)
    assert profile.read_bytes() == b"after!\ncommands\n"
