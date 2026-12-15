"""Connect Claude Code's ordinary login to this installation without taking over another one's events."""

import os
import re
import shlex
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Protocol

from hands.daemon import cli, terminal
from hands.daemon.guidance import Page
from hands.sessions import marketplace, wide
from hands.sessions.child import Children, Ran
from hands.sessions.files import replace_whole
from hands.sessions.hookconfig import PLUGIN_ID
from hands.sessions.marketplace import Catalog
from hands.sessions.payload import Payload, Rejected
from hands.sessions.waitstatus import Exited


class Client(Protocol):
    def run(self, *arguments: str) -> bytes: ...


class Restricted(Exception):
    """A choice or policy in Claude Code that Hands cannot change."""


class Action(StrEnum):
    INSTALL = "Connect sessions"
    REPAIR = "Repair connection"
    SEPARATE = "Use a test terminal"
    CONNECTED = "Connected"


@dataclass(frozen=True)
class Listing:
    source: Payload | None
    plugin: Payload | None
    inline_disabled: bool

    @classmethod
    def read(cls, client: Client, config: Path) -> "Listing":
        # An uninstalled plugin can still have an explicit false in user settings. Installing it
        # would overwrite that choice. Claude Code enforces managed policy during registration.
        try:
            settings = Payload.parse((config / "settings.json").read_bytes())
        except FileNotFoundError:
            settings = Payload({})
        if settings.optional_flag("disableAllHooks") or settings.optional_flag("allowManagedHooksOnly"):
            raise Restricted("Claude Code settings restrict session hooks.")
        if "enabledPlugins" in settings.fields:
            enabled = settings.mapping("enabledPlugins")
            if enabled.get(PLUGIN_ID) is False:
                raise Restricted("The Hands plugin is disabled in Claude Code.")
        catalogs = Payload.parse_list(client.run("plugin", "marketplace", "list", "--json"), "marketplace")
        sources = [item for item in catalogs if item.text("name") == marketplace.NAME]
        installs = marketplace.registrations(client.run("plugin", "list", "--json"))
        if any(item.text("scope") != "user" for item in installs):
            raise Restricted("This Hands plugin is managed or specific to a project. Review it in Claude Code.")
        if len(sources) > 1 or len(installs) > 1:
            raise Restricted("More than one Hands registration is present. Review them in Claude Code.")
        source = sources[0] if sources else None
        installed = installs[0] if installs else None
        if installed and not installed.flag("enabled"):
            raise Restricted("The Hands plugin is disabled or restricted in Claude Code.")
        if installed and source is None:
            raise Restricted("The installed plugin no longer has a marketplace. Review its source in Claude Code.")
        limited = (
            "enabledPlugins" in settings.fields and settings.mapping("enabledPlugins").get("hands@inline") is False
        )
        return cls(source, installed, limited)

    def owned(self, catalog: Catalog) -> bool:
        return bool(
            self.source
            and self.source.text("source") == "directory"
            and self.source.text("path") == str(catalog.home.marketplace)
        )

    def action(self, catalog: Catalog) -> Action:
        if not self.source:
            return Action.INSTALL
        if not self.owned(catalog):
            if not self.plugin:
                raise Restricted("Another cc-hands marketplace is registered without an enabled Hands plugin.")
            if self.inline_disabled:
                raise Restricted("This account limits session-only Hands plugins.")
            return Action.SEPARATE
        if (
            self.plugin
            and self.plugin.optional_text("readFromFolder") == str(catalog.folder)
            and self.plugin.optional_text("folderVersion") == catalog.release
            and self.plugin.text("version") == catalog.release
            and catalog.current()
        ):
            return Action.CONNECTED
        return Action.REPAIR


@dataclass(frozen=True)
class Offer:
    """[LAW:no-ambient-temporal-coupling] Bind each click to the original selection in the login shell."""

    config: Path
    executable: os.stat_result
    listing: Listing
    action: Action


def connect(client: Client, catalog: Catalog, offer: Offer) -> None:
    catalog.publish()
    listing = offer.listing
    if not listing.source:
        _ = client.run("plugin", "marketplace", "add", str(catalog.home.marketplace), "--scope", "user", "--json")
        listing = Listing.read(client, offer.config)
    if not listing.owned(catalog):
        raise Restricted("The marketplace changed while Hands was connecting. Check the selected source.")
    if listing.action(catalog) == Action.CONNECTED:
        return
    operation = "update" if listing.plugin else "install"
    _ = client.run("plugin", operation, PLUGIN_ID, "--scope", "user", "--json")
    if Listing.read(client, offer.config).action(catalog) != Action.CONNECTED:
        raise Restricted("Claude Code hasn’t loaded the expected plugin version. Check its source and permissions.")


def terminal_window(catalog: Catalog, login: terminal.Login, config: Path) -> Path:
    """A separate login window for testing. Existing windows and future ordinary logins keep their plugins."""
    catalog.publish()
    if ":" in str(catalog.folder):
        raise Restricted("This folder can’t be used for a session-only plugin.")
    launch = catalog.home.root / "Hands Terminal.command"
    text = f"""#!/bin/sh
if [ "$HOME" != {shlex.quote(str(login.account))} ] || [ "${{CLAUDE_CONFIG_DIR:-$HOME/.claude}}" != {shlex.quote(str(config))} ]; then
    echo "The Terminal account changed. Reopen Hands to connect the right account."
    exit 1
fi
export CLAUDE_CODE_PLUGIN_DIRS={shlex.quote(str(catalog.folder))}${{CLAUDE_CODE_PLUGIN_DIRS:+:$CLAUDE_CODE_PLUGIN_DIRS}}
export CLAUDE_CODE_PLUGIN_DIR_WATCH=0
cd "$HOME" || exit 1
exec {shlex.quote(login.shell)} -i
"""
    replace_whole(launch, text, 0o700)
    return launch


@dataclass(frozen=True)
class Setup:
    catalog: Catalog
    login: terminal.Login
    children: Children
    record: Callable[[wide.WideEvent], None]
    proceed: Callable[[], Page] | None = None

    def page(self, consent: Offer | None = None) -> Page:
        home = self.catalog.home
        clock = self.children.clock
        with wide.unit("setup.discovery", self.record, wide.begun(clock)):
            try:
                with cli.during_setup(clock, home, self.record) as owner:
                    if owner:
                        return self.retry("Hands is busy", "Wait for voice or the other setup window to finish.")
                    with terminal.commands(self.login, self.children) as client:
                        config = client.found.config
                        listing = Listing.read(client, config)
                        action = listing.action(self.catalog)
                        offer = Offer(config, client.original, listing, action)
                        wide.annotate(connection=action.name, consent=offer == consent)
                        if action == Action.CONNECTED:
                            return self.ready()
                        if consent != offer:
                            return self.ask(offer)
                        if action == Action.SEPARATE:
                            release = client.run("--version").decode().strip().removesuffix(" (Claude Code)")
                            if not re.fullmatch(r"\d+\.\d+\.\d+", release) or tuple(map(int, release.split("."))) < (
                                2,
                                1,
                                308,
                            ):
                                raise Restricted(
                                    "Update Terminal’s Claude Code to 2.1.308 or later for a separate session."
                                )
                            return self.separate(offer)
                        connect(client, self.catalog, offer)
                        return self.ready()
            except Restricted as error:
                return self.retry("Check plugin access", f"{error} Hands left that choice in place.")
            except terminal.Conflict as error:
                return self.retry("Check Claude Code in Terminal", str(error))
            except (OSError, Rejected, UnicodeError) as error:
                wide.annotate(reason=type(error).__name__)
                return self.retry("Can’t verify session access", "Check access to the plugin and Claude Code settings.")

    def ask(self, offer: Offer) -> Page:
        if offer.action == Action.SEPARATE:
            title = "Keep your current plugin"
            detail = "Use the bundled plugin only in a new test terminal. Other terminals keep their current plugin."
        else:
            title = "Connect your Claude Code sessions"
            detail = f"Set up {PLUGIN_ID} from this app for your Terminal account in {offer.config}."
        return Page(
            title,
            f"{detail}\n\nThe plugin shares project activity and requests for decisions with Hands on this Mac. "
            "It can report activity even when Hands is closed. Typing into a session is a separate step.",
            offer.action.value,
            lambda: self.page(offer),
        )

    def separate(self, offer: Offer) -> Page:
        command = terminal_window(self.catalog, self.login, offer.config)
        opened = self.children.run_blocking("/usr/bin/open", "-b", "com.apple.Terminal", str(command), limit=10)
        if not isinstance(opened, Ran) or opened.ending != Exited(0):
            return self.retry("Couldn’t open the test terminal", "Check that Terminal can open a new window.")
        wide.annotate(terminal_requested=True)
        return Page(
            "Start Claude Code in the test terminal",
            "Use the new window for this app. Other terminals keep their current plugin. "
            "Review project trust there. Check that Hands sees the session before asking it to type.",
            "Continue" if self.proceed else "Check again",
            self.proceed or self.page,
        )

    def ready(self) -> Page:
        wide.annotate(connected=True)
        return Page(
            "Session discovery is set up",
            "Start a new Claude session or use /reload-plugins in an existing one. "
            "Review project trust there. A visible session may still need the typing connection.",
            "Continue" if self.proceed else "Check again",
            self.proceed or self.page,
        )

    def retry(self, title: str, detail: str) -> Page:
        wide.fail(title)
        return Page(title, detail, "Try again", self.page)
