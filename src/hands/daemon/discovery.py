"""Connect Claude Code's ordinary login to this installation without taking over another one's events."""

import os
import re
import shlex
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from hands.brain import configdir
from hands.daemon import cli, terminal
from hands.daemon.guidance import Page
from hands.daemon.registration import Action, Client, Listing, Restricted
from hands.sessions import wide
from hands.sessions.child import Children, Ran
from hands.sessions.files import replace_whole
from hands.sessions.hookconfig import PLUGIN_ID
from hands.sessions.marketplace import Catalog
from hands.sessions.payload import Rejected
from hands.sessions.waitstatus import Exited


@dataclass(frozen=True)
class Offer:
    """[LAW:no-ambient-temporal-coupling] Bind each click to the original selection in the login shell."""

    config: Path
    executable: os.stat_result
    listing: Listing
    action: Action


def connect(client: Client, catalog: Catalog, offer: Offer, machine: configdir.Machine) -> None:
    catalog.publish()
    listing = offer.listing
    if not listing.source:
        _ = client.run("plugin", "marketplace", "add", str(catalog.home.marketplace), "--scope", "user", "--json")
        listing = Listing.read(client, offer.config, machine)
    if not listing.owned(catalog):
        raise Restricted("The marketplace changed while Hands was connecting. Check the selected source.")
    if listing.action(catalog) == Action.CONNECTED:
        return
    operation = "update" if listing.plugin else "install"
    _ = client.run("plugin", operation, PLUGIN_ID, "--scope", "user", "--json")
    if Listing.read(client, offer.config, machine).action(catalog) != Action.CONNECTED:
        raise Restricted("Claude Code hasn’t loaded the expected plugin version. Check its source and permissions.")


def terminal_window(catalog: Catalog, login: terminal.Login, config: Path) -> Path:
    """A separate login window for testing. Existing windows and future ordinary logins keep their plugins."""
    catalog.publish()
    if ":" in str(catalog.folder):
        raise Restricted("This folder can’t be used for a session-only plugin.")
    # Terminal has already run the login files. Re-sourcing them could select another account or
    # replace the plugin after the user consented. Only the throwaway test shell skips a second read.
    shell = [login.shell, "-f" if login.shell == "/bin/zsh" else "--norc", "-i"]
    launch = catalog.home.root / "Hands Terminal.command"
    text = f"""#!/bin/sh
config=$(cd -P "${{CLAUDE_CONFIG_DIR:-$HOME/.claude}}" && pwd -P) || exit 1
if [ "$HOME" != {shlex.quote(str(login.account))} ] || [ "$config" != {shlex.quote(str(config))} ]; then
    echo "The Terminal account changed. Reopen Hands to connect the right account."
    exit 1
fi
export CLAUDE_CODE_PLUGIN_DIRS={shlex.quote(str(catalog.folder))}${{CLAUDE_CODE_PLUGIN_DIRS:+:$CLAUDE_CODE_PLUGIN_DIRS}}
export CLAUDE_CODE_PLUGIN_DIR_WATCH=0
cd "$HOME" || exit 1
exec {shlex.join(shell)}
"""
    replace_whole(launch, text, 0o700)
    return launch


@dataclass(frozen=True)
class Setup:
    catalog: Catalog
    login: terminal.Login
    children: Children
    record: Callable[[wide.WideEvent], None]
    machine: configdir.Machine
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
                        listing = Listing.read(client, config, self.machine)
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
                        connect(client, self.catalog, offer, self.machine)
                        return self.ready()
            except Restricted as error:
                return self.retry("Check plugin access", f"{error} Hands left that choice in place.")
            except terminal.PluginFailure as error:
                wide.annotate(operation=error.operation, exit_code=error.code, reason=error.reason)
                return self.retry("Check the session connection", str(error))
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
