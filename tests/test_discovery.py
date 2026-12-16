"""Setup consent, interruption and ownership through the ordinary user's plugin commands."""

import asyncio
import json
import os
from collections.abc import Awaitable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Protocol, override

import pytest
from conftest import executable
from fakechildren import FakeChildren, exited
from fakeprocesses import Running, processes
from fixtures.fakemachine import managed
from fixtures.sessionregistry import new_sessions
from spooled import Waiting, listening, spool

from hands.core.session import Opened, PromptId, Told
from hands.daemon import desktop, discovery, terminal
from hands.daemon.guidance import Page
from hands.sessions import hookconfig
from hands.sessions.child import Outcome
from hands.sessions.home import Home
from hands.sessions.hostlistener import HostOrder, HostReport
from hands.sessions.hostregistry import HostRegistry
from hands.sessions.hostreport import HostName, HostSnapshot
from hands.sessions.liveness import sweep
from hands.sessions.marketplace import MANIFEST, Catalog
from hands.sessions.payload import Payload
from hands.sessions.reporter import Reporter
from hands.virtualclock import VirtualClock
from hands.voice.selection import ConversationSelections, session_overview_tool


class Account(FakeChildren):
    def __init__(self, root: Path) -> None:
        super().__init__(VirtualClock(), {"/usr/bin/codesign": exited(0), "/usr/bin/open": exited(0)})
        self.config = root / "ordinary"
        self.config.mkdir()
        self.home = desktop.application_home(root)
        self.login = terminal.Login.of({"HOME": str(root)}, self.home)
        self.command = executable(self.login.command, "verified")
        self.hands = ("none", "")
        self.sources: list[dict[str, str]] = []
        self.plugins: list[dict[str, object]] = []
        self.edits: list[str] = []
        self.interrupt = False
        self.stale = False
        self.catalog = Catalog.prepare(
            self.home,
            root / "Hands",
            "1.2.3",
            Payload(
                {
                    "marketplace": '{"name":"cc-hands"}',
                    "plugin": '{"name":"hands"}',
                    "attention": "fixture",
                    "restart": "fixture",
                }
            ),
        )
        self.machine = managed(root / "policies")
        self.setup = discovery.Setup(self.catalog, self.login, self, lambda _: None, self.machine)

    def plugin(self) -> dict[str, object]:
        return {
            "id": hookconfig.PLUGIN_ID,
            "scope": "user",
            "enabled": True,
            "version": self.catalog.release,
            "folderVersion": self.catalog.release,
            "readFromFolder": str(self.catalog.folder),
        }

    def reply(self, script: str) -> bytes:
        if script == terminal.PROBE:
            profile = self.login.profile(str(self.login.account))
            selected = profile.exists() and discovery.Pair(self.catalog).entry in profile.read_bytes()
            command = self.home.commands / "claude" if selected else self.command
            hands = ("command", str(self.home.commands / "hands")) if selected else self.hands
            return "\0".join(
                (
                    "command",
                    str(command),
                    f"{command.parent}:{self.command.parent}:{self.login.account}/login-{len(self.asked)}",
                    str(self.config),
                    str(self.login.account),
                    *hands,
                    "",
                )
            ).encode()
        if "plugin marketplace list" in script:
            return json.dumps(self.sources).encode()
        if "plugin list" in script:
            return json.dumps(self.plugins).encode()
        if "--version" in script:
            return b"2.1.308 (Claude Code)"
        if "plugin marketplace add" in script:
            self.edits.append("add")
            self.sources.append({"name": "cc-hands", "source": "directory", "path": str(self.home.marketplace)})
        elif "plugin uninstall" in script:
            assert "--keep-data --scope user" in script
            self.edits.append("uninstall")
            self.plugins.clear()
        elif "plugin marketplace remove" in script:
            assert "--scope user" in script
            self.edits.append("remove")
            if not self.interrupt:
                self.sources.clear()
        elif "plugin install" in script or "plugin update" in script:
            self.edits.append("install" if "plugin install" in script else "update")
            if not self.interrupt and not self.stale:
                self.plugins = [self.plugin()]
        else:
            raise AssertionError(script)
        return b'{"success":true}'

    @override
    def run_blocking(
        self, *argv: str, limit: float, cwd: Path | None = None, env: Mapping[str, str] | None = None
    ) -> Outcome:
        if argv[0] == "/usr/bin/script":
            body = self.reply(argv[-1])
            failed = self.interrupt and any(step in argv[-1] for step in ("plugin install", "marketplace remove", "plugin update"))
            self.programs[argv[0]] = exited(int(failed), b"\0Hands\0" + body)
        return super().run_blocking(*argv, limit=limit, cwd=cwd, env=env)


def click(page: Page, action: str) -> Page:
    assert page.action == action, page
    assert page.advance
    return page.advance()


def test_interruption_resumes_at_install_and_a_second_setup_is_read_only(tmp_path: Path) -> None:
    account = Account(tmp_path)
    prompt = account.setup.page()
    assert "requests for decisions" in prompt.detail
    assert account.edits == []
    account.interrupt = True
    retry = click(prompt, "Connect sessions")
    assert "plugin install (exit 1)" in retry.detail
    assert account.edits == ["add", "install"]
    account.interrupt = False
    repair = click(retry, "Try again")
    ready = click(repair, "Repair connection")
    assert "/reload-plugins" in ready.detail
    assert str(account.catalog.folder) in ready.detail
    assert "next prompt" in ready.detail
    assert account.setup.page().title == ready.title
    assert account.edits == ["add", "install", "install"]


def test_reading_claude_does_not_interrupt_plugin_commands_or_invalidate_consent(tmp_path: Path) -> None:
    account = Account(tmp_path)
    command = account.command
    with terminal.commands(account.login, account) as client:
        os.utime(command, ns=(0, command.stat().st_mtime_ns))
        assert client.run("plugin", "list", "--json") == b"[]"

    offer = account.setup.page()
    # A login probe reads the command again, so an access time alone can be reset by the click.
    os.utime(command, (0, 0))
    ready = click(offer, "Connect sessions")
    assert ready.title == "Claude Code connected"
    assert account.edits == ["add", "install"]


def test_recheck_account_and_registration_before_a_click_can_mutate_either(tmp_path: Path) -> None:
    account = Account(tmp_path)
    offer = account.setup.page()
    account.config = tmp_path / "different"
    recheck = click(offer, "Connect sessions")
    assert str(account.config) in recheck.detail
    account.sources = [{"name": "cc-hands", "source": "github", "repo": "previous/cc-hands"}]
    account.plugins = [account.plugin()]
    different = click(recheck, "Connect sessions")
    assert different.action == "Enable project command"
    assert account.edits == []


@pytest.mark.parametrize("choice", ["disabled", "uninstalled", "managed", "duplicate", "policy", "missing source"])
def test_no_mutation_without_an_unambiguous_enabled_owner(tmp_path: Path, choice: str) -> None:
    account = Account(tmp_path)
    plugin = account.plugin()
    account.sources = [{"name": "cc-hands", "source": "directory", "path": "/development"}]
    account.plugins = [plugin]
    match choice:
        case "disabled":
            plugin["enabled"] = False
        case "uninstalled":
            account.sources.clear()
            account.plugins.clear()
            _ = (account.config / "settings.json").write_text('{"enabledPlugins":{"hands@cc-hands":false}}')
        case "managed":
            plugin["scope"] = "managed"
        case "duplicate":
            account.plugins.append(account.plugin())
        case "policy":
            folder = account.machine.folder / "managed-settings.d"
            folder.mkdir(parents=True)
            _ = (folder / "access.json").write_text('{"allowManagedHooksOnly":true}')
        case "missing source":
            account.sources.clear()
        case _:
            raise AssertionError(choice)
    problem = account.setup.page()
    assert problem.title == "Check plugin access"
    if choice == "disabled":
        assert "/plugin → Installed" in problem.detail
        assert "enable hands@cc-hands" in problem.detail
    if choice == "uninstalled":
        assert str(account.config / "settings.json") in problem.detail
        assert "Remove that entry from enabledPlugins" in problem.detail
    assert account.edits == []


def test_plugin_diagnostics_keep_account_output_private() -> None:
    issue = terminal.PluginFailure(("plugin", "marketplace", "add", "/private"), 1, b"blocked by policy on private")
    assert "private" not in str(issue)
    assert issue.reason == "policy"
    unsupported = terminal.PluginFailure(("plugin", "list", "--json"), 1, b"unknown option --json")
    assert unsupported.reason == "unsupported"


def test_contradictory_source_paths_cannot_authorize_an_update(tmp_path: Path) -> None:
    account = Account(tmp_path)
    _ = click(account.setup.page(), "Connect sessions")
    account.plugins[0]["readFromFolder"] = "/other/development"
    assert "different sources" in account.setup.page().detail
    assert account.edits == ["add", "install"]


def test_organization_restrictions_also_apply_to_an_enabled_plugin(tmp_path: Path) -> None:
    account = Account(tmp_path)
    _ = click(account.setup.page(), "Connect sessions")
    account.machine.folder.mkdir(parents=True)
    _ = (account.machine.folder / "managed-settings.json").write_text('{"disableAllHooks":true}')
    assert "organization" in account.setup.page().detail
    assert account.edits == ["add", "install"]


def test_repair_verifies_the_version_and_the_hook_loaded_by_the_session(tmp_path: Path) -> None:
    account = Account(tmp_path)
    ready = click(account.setup.page(), "Connect sessions")
    account.plugins[0]["version"] = "0.1"
    account.stale = True
    problem = click(account.setup.page(), "Repair connection")
    assert "expected plugin version" in problem.detail
    account.stale = False
    assert click(account.setup.page(), "Repair connection").title == ready.title
    hook = account.catalog.folder / hookconfig.HOOK_SCRIPT
    _ = hook.write_text("stale hook")
    assert click(account.setup.page(), "Repair connection").title == ready.title
    assert hook.read_text() == hookconfig.installed(account.home)
    other = executable(tmp_path / "development hook", "keep")
    hook.unlink()
    hook.symlink_to(other)
    assert account.setup.page().action == "Try again"
    assert other.read_text() == "keep"


def test_upgrade_restores_the_previous_hooks_until_the_new_version_is_accepted(tmp_path: Path) -> None:
    account = Account(tmp_path)
    _ = click(account.setup.page(), "Connect sessions")
    first = account.catalog
    files = {**first.files, MANIFEST: '{"name":"hands","version":"1.3.0"}'}
    account.catalog = replace(first, release="1.3.0", files=files)
    upgrade = replace(account.setup, catalog=account.catalog)
    account.interrupt = True
    assert "plugin update (exit 1)" in click(upgrade.page(), "Repair connection").detail
    assert first.current()
    account.interrupt = False
    assert click(upgrade.page(), "Repair connection").title == "Claude Code connected"
    assert account.catalog.current()
    account.catalog = first
    assert click(account.setup.page(), "Repair connection").title == "Claude Code connected"
    assert first.current()


def test_removal_resumes_after_an_interrupted_marketplace_change(tmp_path: Path) -> None:
    account = Account(tmp_path)
    connected = click(account.setup.page(), "Connect sessions")
    assert connected.alternative and connected.alternative[0] == "Remove commands"
    connected = click(connected.alternative[1](), "Review plugin")
    assert connected.alternative
    account.interrupt = True
    failed = connected.alternative[1]()
    assert "marketplace remove" in failed.detail
    account.interrupt = False
    retry = click(failed, "Try again")
    assert retry.alternative
    assert retry.alternative[1]().title == "Session plugin removed"
    assert account.setup.page().action == "Connect sessions"
    assert account.edits == ["add", "install", "uninstall", "remove", "remove"]


@pytest.mark.parametrize("inline", [True, False])
def test_development_commands_revealed_after_disconnect_do_not_strand_an_app_registration(tmp_path: Path, inline: bool) -> None:
    account = Account(tmp_path)
    _ = click(account.setup.page(), "Connect sessions")
    profile = account.login.profile(str(tmp_path))
    settings = account.config / "settings.json"
    choice = json.dumps({"enabledPlugins": {"hands@inline": inline}})
    _ = settings.write_text(choice)
    discovery.Pair(account.catalog).connect(account.login, profile)
    account.hands = ("command", str(tmp_path / "development/hands"))
    setup = account.setup.page()
    assert setup.alternative
    assert setup.alternative[0] == "Remove commands"
    review = click(setup.alternative[1](), "Review plugin")
    assert review.action == ("Enable project command" if inline else "Try again")
    assert review.alternative
    assert review.alternative[0] == "Remove session plugin"
    assert review.alternative[1]().title == "Session plugin removed"
    assert account.edits == ["add", "install", "uninstall", "remove"]
    assert account.setup.page().action == ("Enable project command" if inline else "Try again")
    assert settings.read_text() == choice


def test_an_old_removal_button_cannot_unregister_a_new_development_source(tmp_path: Path) -> None:
    account = Account(tmp_path)
    connected = click(account.setup.page(), "Connect sessions")
    assert connected.alternative and connected.alternative[0] == "Remove commands"
    connected = click(connected.alternative[1](), "Review plugin")
    assert connected.alternative
    account.sources[0]["path"] = "/development"
    assert connected.alternative[1]().action == "Enable project command"
    assert account.edits == ["add", "install"]


class Hooks(Protocol):
    def hook(self, payload: Mapping[str, object], *, pid: int) -> Awaitable[Waiting | None]: ...


async def emit(heard: Hooks, event: Mapping[str, object], *, pid: int) -> None:
    assert await heard.hook(event, pid=pid) is None


async def test_two_projects_join_once_and_only_the_survivor_returns_quietly(tmp_path: Path) -> None:
    home = desktop.application_home(tmp_path)
    table = processes(Running(401), Running(402))
    shop = {"session_id": "shop", "cwd": "/work/Shop", "transcript_path": "/logs/Shop.jsonl"}
    billing = {"session_id": "billing", "cwd": "/work/Billing", "transcript_path": "/logs/Billing.jsonl"}
    start = {"hook_event_name": "SessionStart", "source": "startup"}
    end = {"hook_event_name": "SessionEnd", "reason": "other"}
    _ = spool(home, {**shop, **start}, pid=401)
    sessions = new_sessions(clock=VirtualClock())
    async with listening(home, sessions, processes=table) as heard:
        _ = await sweep(table, home, sessions, frozenset())
        assert [m.cwd.name for m in sessions.live_members()] == ["Shop"]
        await emit(heard, {**billing, **start}, pid=402)
        await emit(
            heard, {**billing, "hook_event_name": "UserPromptSubmit", "prompt_id": "p1", "prompt": "hi"}, pid=402
        )
        assert sorted(m.cwd.name for m in sessions.live_members()) == ["Billing", "Shop"]
        assert all(m.fritter is None for m in sessions.live_members())
        turns = {item.session.membership.cwd.name: item.session.turn for item in sessions.live()}
        assert turns == {"Billing": Opened(PromptId("p1")), "Shop": Told()}
        await emit(heard, {**billing, **end}, pid=402)
        assert [m.cwd.name for m in sessions.live_members()] == ["Shop"]
    again = new_sessions(clock=VirtualClock())
    async with listening(home, again, processes=table) as heard:
        _ = await sweep(table, home, again, frozenset())
        assert [m.cwd.name for m in again.live_members()] == ["Shop"]
        assert heard.heard() == 0
        await emit(heard, {**shop, **end}, pid=401)
        assert again.live_members() == []


@pytest.mark.parametrize("kind", ["command", "alias", "function"])
def test_a_foreign_hands_command_precedes_even_the_first_marketplace_change(tmp_path: Path, kind: str) -> None:
    account = Account(tmp_path)
    before = account.setup.page()
    account.hands = (kind, str(tmp_path / "development/hands") if kind == "command" else "")
    consent = click(before, "Connect sessions")
    assert consent.action == "Enable project command"
    assert account.edits == []
    _ = (account.config / "settings.json").write_text('{"enabledPlugins":{"hands@inline":false}}')
    assert "limits" in click(consent, "Enable project command").detail
    assert account.edits == []


def test_repair_replaces_a_missing_helper_but_leaves_foreign_content_and_later_profile_edits(tmp_path: Path) -> None:
    account = Account(tmp_path)
    profile = account.login.profile(str(tmp_path))
    earlier = b"export MY_SETTING=before\n"
    later = b"export LATER_SETTING=after\n"
    _ = profile.write_bytes(earlier)
    pair = discovery.Pair(account.catalog)
    pair.connect(account.login, profile)
    assert pair.current()
    account.home.fritter.unlink()
    assert not pair.current()
    pair.connect(account.login, profile)
    assert pair.current()
    with profile.open("ab") as file:
        _ = file.write(later)
    assert profile.read_bytes() == earlier + pair.entry + later
    command = account.home.commands / "hands"
    original = command.read_bytes()
    _ = command.write_bytes(b"foreign")
    with pytest.raises(terminal.Conflict):
        pair.remove(account.login, profile)
    with pytest.raises(terminal.Conflict):
        pair.connect(account.login, profile)
    assert command.read_bytes() == b"foreign"
    _ = command.write_bytes(original)
    pair.remove(account.login, profile)
    assert profile.read_bytes() == earlier + later


def test_repair_does_not_follow_a_replacement_link(tmp_path: Path) -> None:
    account = Account(tmp_path)
    pair = discovery.Pair(account.catalog)
    pair.install()
    foreign = executable(tmp_path / "outside", "untouched")
    account.home.fritter.unlink()
    account.home.fritter.symlink_to(foreign)
    with pytest.raises(terminal.Conflict):
        pair.install()
    assert foreign.read_text() == "untouched"


async def test_only_the_project_terminal_joins_the_application_directory_at_a_shared_root(tmp_path: Path) -> None:
    app = desktop.application_home(tmp_path)
    development = Home(app.root)
    table = processes(Running(401), Running(402))
    clock = VirtualClock()
    sessions = new_sessions(clock=clock)
    registry = HostRegistry()
    reporter = Reporter(sessions, asyncio.Event(), clock, 5)
    choices = ConversationSelections(
        lambda: "desk", lambda _: asyncio.Future(), lambda heard: heard(), application=True
    )
    show = session_overview_tool(registry.snapshot, choices.current)

    def report(sequence: int) -> None:
        registry.reported(
            HostReport(
                HostName("desk"),
                HostOrder(1, sequence),
                clock.wall(),
                HostSnapshot(tuple(reporter.standing().values())),
            )
        )

    project = {"cwd": "/work/Shop", "hook_event_name": "SessionStart", "source": "startup"}
    _ = spool(development, {**project, "session_id": "dev", "transcript_path": "/logs/dev.jsonl"}, pid=401)
    async with listening(app, sessions, processes=table) as heard:
        _ = await sweep(table, app, sessions, frozenset())
        # The second process exists but has not completed the folder trust prompt. No SessionStart yet.
        report(0)
        empty = await show.body(include_quiet=True)
        assert empty["sessions"] == []
        assert "Claude Code in Hands Settings" in str(empty["says"])
        await emit(heard, {**project, "session_id": "app", "transcript_path": "/logs/app.jsonl"}, pid=402)
        report(1)
        active = await show.body(include_quiet=True)
        assert str(active["says"]).count("Shop") == 1
        assert [m.id for m in sessions.live_members()] == ["app"]
    ordinary = new_sessions(clock=clock)
    async with listening(development, ordinary, processes=table):
        _ = await sweep(table, development, ordinary, frozenset())
        assert [m.id for m in ordinary.live_members()] == ["dev"]


def test_scoped_command_works_alongside_existing_shell_commands_without_a_window(tmp_path: Path) -> None:
    from hands.daemon import cli

    account = Account(tmp_path)
    account.hands = ("function", "")
    with cli.during_setup(account.clock, account.home, lambda _: None) as owner:
        assert not owner
        ready = click(account.setup.page(), "Enable project command")
        assert ready.title == "Project command ready", ready.detail
        assert str(discovery.Pair(account.catalog).project) in ready.detail
        assert str(account.catalog.folder) in ready.detail
        assert "for this session" in ready.detail
        assert account.setup.page().title == ready.title
        assert not account.edits
        assert all(call.argv[0] != "/usr/bin/open" for call in account.asked)
