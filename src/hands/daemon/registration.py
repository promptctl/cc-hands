"""Inspect the ordinary Claude plugin, including machine policy, before offering any change."""

import re
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Protocol

from hands.brain import configdir
from hands.daemon.terminal import Resolution
from hands.sessions import marketplace
from hands.sessions.files import Unread
from hands.sessions.hookconfig import PLUGIN_ID
from hands.sessions.marketplace import Catalog
from hands.sessions.payload import Payload


class Client(Protocol):
    def run(self, *arguments: str) -> bytes: ...


class Restricted(Exception):
    """A choice or policy in Claude Code that Hands cannot change."""


def disabled_plugin() -> Restricted:
    return Restricted(
        f"The Hands plugin is disabled. In Claude Code, open /plugin → Installed, enable {PLUGIN_ID}, "
        "then choose Try again here."
    )


def check_release(client: Client) -> None:
    release = client.run("--version").decode().strip().removesuffix(" (Claude Code)")
    if not re.fullmatch(r"\d+\.\d+\.\d+", release) or tuple(map(int, release.split("."))) < (2, 1, 308):
        raise Restricted("Update Terminal’s Claude Code to 2.1.308 or later to connect a single project.")


class Action(StrEnum):
    INSTALL = "Connect sessions"
    REPAIR = "Repair connection"
    SEPARATE = "Enable project command"
    CONNECTED = "Connected"


@dataclass(frozen=True)
class Listing:
    source: Payload | None
    plugin: Payload | None
    inline_disabled: bool

    @classmethod
    def read(cls, client: Client, config: Path, machine: configdir.Machine) -> "Listing":
        for policy in configdir.policies(machine):
            rules = policy.settings
            if isinstance(rules, Unread):
                raise Restricted("Can’t verify your organization’s hook settings.")
            if rules.optional_flag("disableAllHooks") or rules.optional_flag("allowManagedHooksOnly"):
                raise Restricted("Your organization restricts session hooks. Check with your administrator.")
            if "enabledPlugins" in rules.fields:
                managed = rules.mapping("enabledPlugins")
                if PLUGIN_ID in managed or "hands@inline" in managed:
                    raise Restricted("Your organization manages the Hands plugin. Check with your administrator.")
        # An uninstalled plugin can still have an explicit false in user settings. Installing it
        # would overwrite that choice. Claude Code enforces managed policy during registration.
        try:
            settings = Payload.parse((config / "settings.json").read_bytes())
        except FileNotFoundError:
            settings = Payload({})
        if settings.optional_flag("disableAllHooks"):
            raise Restricted("Claude Code settings restrict session hooks.")
        enabled = settings.mapping("enabledPlugins") if "enabledPlugins" in settings.fields else {}
        sources = marketplace.sources(client.run(*marketplace.LIST))
        installs = marketplace.registrations(client.run("plugin", "list", "--json"))
        if any(item.text("scope") != "user" for item in installs):
            raise Restricted("This Hands plugin is managed or specific to a project. Review it in Claude Code.")
        if len(sources) > 1 or len(installs) > 1:
            raise Restricted("More than one Hands registration is present. Review them in Claude Code.")
        source = sources[0] if sources else None
        installed = installs[0] if installs else None
        if installed is None and enabled.get(PLUGIN_ID) is False:
            raise Restricted(
                f"Claude Code has a saved disable choice for {PLUGIN_ID} in {config / 'settings.json'}. "
                "Remove that entry from enabledPlugins to allow installation, then choose Try again here."
            )
        if installed and (enabled.get(PLUGIN_ID) is False or not installed.flag("enabled")):
            raise disabled_plugin()
        if installed and source is None:
            raise Restricted("The installed plugin no longer has a marketplace. Review its source in Claude Code.")
        return cls(source, installed, enabled.get("hands@inline") is False)

    def owned(self, catalog: Catalog) -> bool:
        return bool(
            self.source
            and self.source.text("source") == "directory"
            and self.source.text("path") == str(catalog.home.marketplace)
        )

    def select(self, catalog: Catalog, found: Resolution) -> Action:
        return self.route(self.action(catalog), catalog, found)

    def route(self, action: Action, catalog: Catalog, found: Resolution) -> Action:
        if action == Action.SEPARATE or found.separate(catalog.home):
            if self.inline_disabled:
                raise Restricted("This account limits session-only Hands plugins.")
            return Action.SEPARATE
        return action

    def action(self, catalog: Catalog) -> Action:
        if not self.source:
            return Action.INSTALL
        if not self.owned(catalog):
            if not self.plugin:
                raise Restricted("Another cc-hands marketplace is registered without an enabled Hands plugin.")
            return Action.SEPARATE
        if self.plugin and self.plugin.optional_text("readFromFolder") != str(catalog.folder):
            raise Restricted("The plugin and marketplace have different sources. Review them in Claude Code.")
        if (
            self.plugin
            and self.plugin.optional_text("folderVersion") == catalog.release
            and self.plugin.text("version") == catalog.release
            and catalog.current()
        ):
            return Action.CONNECTED
        return Action.REPAIR
