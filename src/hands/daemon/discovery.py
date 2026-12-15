"""Connect Claude Code's ordinary login to this installation without taking over another one's events."""

import os
import shlex
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

from hands.brain import configdir
from hands.daemon import cli, terminal
from hands.daemon.guidance import STOP_VOICE, Page
from hands.daemon.registration import Action, Client, Listing, Restricted, check_release
from hands.daemon.shellcommands import Pair
from hands.sessions import wide, wrapper
from hands.sessions.child import Children, Ran
from hands.sessions.files import replace_whole
from hands.sessions.hookconfig import PLUGIN_ID
from hands.sessions.marketplace import NAME, Catalog
from hands.sessions.payload import Rejected
from hands.sessions.waitstatus import Exited


@dataclass(frozen=True)
class Offer:
    """[LAW:no-ambient-temporal-coupling] Bind each click to the original selection in the login shell."""

    found: terminal.Resolution
    executable: os.stat_result
    listing: Listing
    action: Action

    @property
    def config(self) -> Path:
        return self.found.config


def connect(client: Client, catalog: Catalog, offer: Offer, machine: configdir.Machine) -> Listing:
    listing = offer.listing
    if not listing.source:
        _ = client.run("plugin", "marketplace", "add", str(catalog.home.marketplace), "--scope", "user", "--json")
        listing = Listing.read(client, offer.config, machine)
    if not listing.owned(catalog):
        raise Restricted("The marketplace changed while Hands was connecting. Check the selected source.")
    if listing.action(catalog) == Action.CONNECTED:
        return listing
    operation = "update" if listing.plugin else "install"
    _ = client.run("plugin", operation, PLUGIN_ID, "--scope", "user", "--json")
    listing = Listing.read(client, offer.config, machine)
    if listing.action(catalog) != Action.CONNECTED:
        raise Restricted("Claude Code hasn’t loaded the expected plugin version. Check its source and permissions.")
    return listing


def unregister(client: Client, catalog: Catalog, offer: Offer, machine: configdir.Machine) -> None:
    """Remove only the confirmed user installation. Re-read after each change, including on retry."""
    listing = offer.listing
    if listing.plugin:
        _ = client.run("plugin", "uninstall", PLUGIN_ID, "--keep-data", "--scope", "user", "--json")
        listing = Listing.read(client, offer.config, machine)
    if listing.plugin or (listing.source and not listing.owned(catalog)):
        raise Restricted("Your plugin registration changed. Review its source in Claude Code.")
    if listing.source:
        _ = client.run("plugin", "marketplace", "remove", NAME, "--scope", "user", "--json")
        if Listing.read(client, offer.config, machine).source:
            raise Restricted("Claude Code still lists this marketplace. Review the source and try again.")


def terminal_window(catalog: Catalog, login: terminal.Login, config: Path) -> Path:
    """A separate login window for testing. Existing windows and future ordinary logins keep their plugins."""
    if ":" in str(catalog.folder):
        raise Restricted("This folder can’t be used for a session-only plugin.")
    # Terminal has already run the login files. Re-sourcing them could select another account or
    # replace the plugin after the user consented. Only the throwaway test shell skips a second read.
    shell = [login.shell, "-f" if login.shell == "/bin/zsh" else "--norc", "-i"]
    pair = Pair(catalog)
    launch = catalog.home.root / "Hands Terminal.command"
    text = f"""#!/bin/sh
config=$(cd -P "${{CLAUDE_CONFIG_DIR:-$HOME/.claude}}" && pwd -P) || exit 1
if [ "$HOME" != {shlex.quote(str(login.account))} ] || [ "$config" != {shlex.quote(str(config))} ]; then
    echo "The Terminal account changed. Reopen Hands to connect the right account."
    exit 1
fi
export CLAUDE_CODE_PLUGIN_DIRS={shlex.quote(str(catalog.folder))}${{CLAUDE_CODE_PLUGIN_DIRS:+:$CLAUDE_CODE_PLUGIN_DIRS}}
export CLAUDE_CODE_PLUGIN_DIR_WATCH=0
{pair.path}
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

    def page(
        self, consent: Offer | None = None, *, disconnect: Path | None = None, remove: Offer | None = None,
    ) -> Page:
        home = self.catalog.home
        clock = self.children.clock
        profile: Path | None = None
        with wide.unit("setup.discovery", self.record, wide.begun(clock)):
            try:
                with cli.during_setup(clock, home, self.record) as owner:
                    if owner:
                        return self.retry("Hands is busy", "Wait for voice or the other setup window to finish.")
                    if disconnect:
                        return self.disconnect(disconnect)
                    with terminal.commands(self.login, self.children) as client:
                        profile = client.found.profile
                        config = client.found.config
                        listing = Listing.read(client, config, self.machine)
                        registration = Offer(client.found, client.original, listing, listing.action(self.catalog))
                        # Shell selection and registration ownership are independent. Removing the
                        # command block can reveal development's hands while our plugin is still active.
                        owned = listing.owned(self.catalog)
                        if remove == registration and owned:
                            unregister(client, self.catalog, registration, self.machine)
                            wide.annotate(plugin_removed=True)
                            return Page(
                                "Session plugin removed",
                                "New sessions won’t load the app’s plugin. Quit Hands before moving it to the Trash. "
                                "Your settings, history and sign-in stay on this Mac.",
                                "Set up again", self.page,
                            )
                        try:
                            action = listing.route(registration.action, self.catalog, client.found)
                        except Restricted as error:
                            if not owned:
                                raise
                            page = self.retry("Check plugin access", str(error))
                            return self.with_removal(replace(page, alternative=self.removal(registration)), profile)
                        offer = replace(registration, action=action)
                        wide.annotate(connection=action.name, consent=offer == consent)
                        if action == Action.CONNECTED:
                            return self.commands(offer, consent)
                        if consent != offer:
                            page = self.ask(offer)
                            if owned:
                                page = replace(page, alternative=self.removal(registration))
                            return self.with_removal(page, profile)
                        if action == Action.SEPARATE:
                            check_release(client)
                            with self.catalog.publishing():
                                Pair(self.catalog).install()
                            return self.separate(offer)
                        with self.catalog.publishing():
                            connected = connect(client, self.catalog, offer, self.machine)
                        updated = replace(offer, listing=connected, action=Action.CONNECTED)
                        return self.commands(updated, None)
            except (wrapper.Unpackaged, wrapper.Uninstallable):
                return self.retry("Can’t prepare Terminal", "Check the app installation and available space.")
            except Restricted as error:
                return self.with_removal(
                    self.retry("Check plugin access", f"{error} Hands left that choice in place."), profile
                )
            except terminal.PluginFailure as error:
                wide.annotate(operation=error.operation, exit_code=error.code, reason=error.reason)
                return self.with_removal(self.retry("Check the session connection", str(error)), profile)
            except terminal.Conflict as error:
                return self.retry("Check Claude Code in Terminal", str(error))
            except (OSError, Rejected, UnicodeError) as error:
                wide.annotate(reason=type(error).__name__)
                return self.retry("Can’t verify session access", "Check access to the plugin and Claude Code settings.")

    def ask(self, offer: Offer) -> Page:
        if offer.action == Action.SEPARATE:
            title = "Keep your current Terminal setup"
            detail = (
                "Use this app’s plugin, interactive claude and hands recall only in a new test terminal. "
                "Other windows keep their own commands and plugin."
            )
        else:
            title = "Connect your Claude Code sessions"
            detail = f"Set up {PLUGIN_ID} from this app for your Terminal account in {offer.config}."
        return Page(
            title,
            f"{detail}\n\nThe plugin shares project activity and requests for decisions with Hands on this Mac. "
            "It can report activity even when Hands is closed."
            + (
                " Hands can type in sessions you start there."
                if offer.action == Action.SEPARATE
                else " Typing into a session is a separate step."
            ),
            offer.action.value,
            lambda: self.page(offer),
        )

    def removal(self, offer: Offer) -> tuple[str, Callable[[], Page]]:
        return "Remove session plugin", lambda: self.page(remove=offer)

    def with_removal(self, page: Page, profile: Path | None) -> Page:
        if profile and profile.is_file() and not profile.is_symlink():
            try:
                if Pair(self.catalog).entry in profile.read_bytes():
                    return replace(page, alternative=("Remove commands", lambda: self.page(disconnect=profile)))
            except (OSError, terminal.Conflict):
                wide.annotate(profile_unreadable=True)
        return page

    def disconnect(self, profile: Path) -> Page:
        # Removal revokes an earlier choice. It needs no plugin permissions or registration.
        home = self.catalog.home
        found = terminal.resolve(self.login, self.children)
        if found.profile != profile:
            raise terminal.Conflict("The login file changed. Check Terminal again.")
        Pair(self.catalog).remove(self.login, profile)
        observed = terminal.resolve(self.login, self.children)
        if observed.real != found.real or observed.config != found.config:
            raise terminal.Conflict("The underlying Claude Code command or account changed. Check Terminal again.")
        if observed.wrapper_path == home.commands / "claude" or observed.hands_path == str(home.commands / "hands"):
            raise terminal.Conflict("Terminal still selects these commands. Check your login settings.")
        wide.annotate(commands_removed=True)
        return Page(
            "Terminal commands removed",
            "New windows use your original commands. Choose Review plugin to remove this app’s session plugin too.",
            "Review plugin",
            self.page,
        )

    def commands(self, offer: Offer, consent: Offer | None) -> Page:
        pair = Pair(self.catalog)
        found = offer.found
        profile = found.profile
        active = pair.selected(found)
        wide.annotate(connected=True, commands_active=active)
        if consent == offer:
            if not active:
                pair.connect(self.login, profile)
            observed = terminal.resolve(self.login, self.children)
            if observed.real != found.real or observed.config != found.config:
                raise terminal.Conflict("The underlying Claude Code command or account changed. Check Terminal again.")
            active = pair.selected(observed)
            if not active:
                raise terminal.Conflict(
                    f"Your login shell didn’t load the Hands commands from {profile}. Check its startup settings."
                )
            wide.annotate(commands_verified=True)
        if active:
            return Page(
                "Terminal is ready",
                "Open a new window, go to your project and run claude. Review project trust there. "
                "Run hands recall for this app’s history. Older sessions can be visible but need a fresh start for typing.",
                "Continue" if self.proceed else "Check again",
                self.proceed or self.page,
                ("Remove commands", lambda: self.page(disconnect=profile)),
            )
        return Page(
            "Session discovery is set up",
            f"Add two commands to new windows through {profile}. Interactive claude will use your existing "
            "Claude Code with a private connection for typing. Use hands recall for this app’s history. "
            "You can remove the commands here later.\n\nUse /reload-plugins in older sessions for discovery only.",
            "Connect commands",
            lambda: self.page(offer),
            self.removal(offer),
        )

    def project_window(self, back: Callable[[], Page], review: Callable[[], Page] | None = None) -> Page:
        """The running service owns its home. This action can open a window, never register or repair a plugin."""
        with wide.unit("app.terminal", self.record, wide.begun(self.children.clock)):
            try:
                with terminal.commands(self.login, self.children) as client:
                    found = client.found
                    listing = Listing.read(client, found.config, self.machine)
                    choice = listing.select(self.catalog, found)
                    wide.annotate(connection=choice.name)
                    pair = Pair(self.catalog)
                    if choice == Action.CONNECTED and pair.selected(found):
                        return Page(
                            "Use your usual terminal",
                            "Open a new terminal in the project and run claude.",
                            "Back to Hands",
                            back,
                        )
                    if choice != Action.SEPARATE or not pair.current() or not self.catalog.current():
                        raise Restricted("Your Terminal setup changed. Review session setup before connecting.")
                    check_release(client)
                    result = self.separate(Offer(found, client.original, listing, choice))
                    return Page(result.title, result.detail, "Back to Hands", back)
            except (terminal.Conflict, Restricted, OSError, Rejected, UnicodeError, wrapper.Unpackaged) as error:
                wide.fail(type(error).__name__)
                detail = (
                    str(error) if isinstance(error, (Restricted, terminal.Conflict))
                    else "Check access to your Terminal settings."
                )
                return Page(
                    "Check your Terminal connection",
                    f"{detail}\n\n{STOP_VOICE}" if review else detail,
                    "Back to Hands",
                    back,
                    ("Stop voice and review setup", review) if review else None,
                )

    def separate(self, offer: Offer) -> Page:
        command = terminal_window(self.catalog, self.login, offer.config)
        opened = self.children.run_blocking("/usr/bin/open", "-b", "com.apple.Terminal", str(command), limit=10)
        if not isinstance(opened, Ran) or opened.ending != Exited(0):
            return self.retry("Couldn’t open the test terminal", "Check that Terminal can open a new window.")
        wide.annotate(terminal_requested=True)
        return Page(
            "Start Claude Code in the test terminal",
            "Run claude and hands recall in the new window for this app. Other terminals keep their current commands. "
            "Review project trust there. Check that Hands sees the session before asking it to type.",
            "Continue" if self.proceed else "Check again",
            self.proceed or self.page,
        )

    def retry(self, title: str, detail: str) -> Page:
        wide.fail(title)
        return Page(title, detail, "Try again", self.page)
