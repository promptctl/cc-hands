"""Connect Claude Code's ordinary login to this installation without taking over another one's events."""

import shlex
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

from hands.brain import configdir
from hands.daemon import terminal
from hands.daemon.guidance import Page
from hands.daemon.registration import Action, Client, Listing, Restricted, check_release
from hands.daemon.shellcommands import Pair
from hands.sessions import wide, wrapper
from hands.sessions.child import Children
from hands.sessions.hookconfig import PLUGIN_ID
from hands.sessions.marketplace import NAME, Catalog
from hands.sessions.payload import Rejected


@dataclass(frozen=True)
class Offer:
    """[LAW:no-ambient-temporal-coupling] Bind each click to the original selection in the login shell."""

    found: terminal.Resolution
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


@dataclass(frozen=True)
class Setup:
    catalog: Catalog
    login: terminal.Login
    children: Children
    record: Callable[[wide.WideEvent], None]
    machine: configdir.Machine

    def page(
        self, consent: Offer | None = None, *, disconnect: Path | None = None, remove: Offer | None = None,
    ) -> Page:
        clock = self.children.clock
        profile: Path | None = None
        with wide.unit("setup.discovery", self.record, wide.begun(clock)):
            try:
                if disconnect:
                    return self.disconnect(disconnect)
                with terminal.commands(self.login, self.children) as client:
                    profile = client.found.profile
                    config = client.found.config
                    listing = Listing.read(client, config, self.machine)
                    registration = Offer(client.found, listing, listing.action(self.catalog))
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
                    if action == Action.SEPARATE and self.catalog.current() and Pair(self.catalog).current():
                        check_release(client)
                        return self.with_removal(self.separate(registration), profile)
                    if consent != offer:
                        page = self.ask(offer)
                        if owned:
                            page = replace(page, alternative=self.removal(registration))
                        return self.with_removal(page, profile)
                    if action == Action.SEPARATE:
                        check_release(client)
                        with self.catalog.publishing():
                            Pair(self.catalog).install()
                        return self.separate(registration)
                    with self.catalog.publishing():
                        connected = connect(client, self.catalog, offer, self.machine)
                    updated = replace(offer, listing=connected, action=Action.CONNECTED)
                    return self.commands(updated, updated)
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
            title = "Connect one project at a time"
            detail = (
                "Your shell already has commands or a plugin of its own. Get a command to run in your usual "
                "terminal. Only that Claude session uses Hands. Your shell profile and installed plugins stay the same."
            )
        else:
            title = "Connect Claude Code"
            detail = (f"Enable {PLUGIN_ID} for your Claude Code account in {offer.config}. "
                      f"Add the hands and claude commands to new shells through {offer.found.profile}. "
                      "You keep your existing Claude Code and sign-in.")
        return Page(
            title, f"{detail}\n\nThe plugin shares project activity and requests for decisions with Hands on this Mac. "
            "Fritter lets Hands type a confirmed draft into a connected session. You can disconnect here later.",
            offer.action.value, lambda: self.page(offer),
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
                "Claude Code connected",
                "In your usual terminal, open a new tab to load the commands. Go to your project and run claude. "
                "Review project trust there. Use hands recall for history. Existing sessions may need "
                "/reload-plugins for discovery and a fresh start for typing.",
                "Refresh connection", self.page,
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

    def separate(self, offer: Offer) -> Page:
        pair = Pair(self.catalog)
        return Page(
            "Project command ready",
            "Copy this command into your usual terminal in the project folder. It starts Claude Code with "
            "Hands for this session only. Exit Claude to disconnect. Your usual commands stay the same.\n\n"
            f"{shlex.quote(str(pair.project))}\n\nFor this app’s history, run\n"
            f"{shlex.quote(str(self.catalog.home.commands / 'hands'))} recall",
            "Refresh connection", self.page,
            self.removal(offer) if offer.listing.owned(self.catalog) else None,
        )

    def retry(self, title: str, detail: str) -> Page:
        wide.fail(title)
        return Page(title, detail, "Try again", self.page)
