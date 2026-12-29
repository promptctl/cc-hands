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


@dataclass(frozen=True, kw_only=True)
class Connection(Page):
    """[LAW:one-source-of-truth] Project discovery uses the same login as plugin setup."""

    shell: terminal.Resolution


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
        found: terminal.Resolution | None = None
        with wide.unit("setup.discovery", self.record, wide.begun(clock)):
            try:
                if disconnect:
                    return self.disconnect(disconnect)
                with terminal.commands(self.login, self.children) as client:
                    found = client.found
                    page = self.registration(client, consent, remove)
            except (wrapper.Unpackaged, wrapper.Uninstallable):
                page = self.retry("Can’t prepare Terminal", "Check the app installation and available space.")
            except Restricted as error:
                detail = f"{error}\n\nHands uses this plugin folder when connected\n{self.catalog.folder}"
                page = self.with_removal(self.retry("Check plugin access", detail), found.profile if found else None)
            except terminal.PluginFailure as error:
                wide.annotate(operation=error.operation, exit_code=error.code, reason=error.reason)
                page = self.with_removal(
                    self.retry("Check the session connection", str(error)), found.profile if found else None
                )
            except terminal.Conflict as error:
                page = self.retry("Check Claude Code in Terminal", str(error))
            except (OSError, Rejected, UnicodeError) as error:
                wide.annotate(reason=type(error).__name__)
                page = self.retry("Can’t verify session access", "Check access to the plugin and Claude Code settings.")
        if found is None:
            return page
        return Connection(page.title, page.detail, page.action, page.advance, page.alternative, shell=found)

    def registration(self, client: terminal.Commands, consent: Offer | None, remove: Offer | None) -> Page:
        found = client.found
        listing = Listing.read(client, found.config, self.machine)
        registration = Offer(found, listing, listing.action(self.catalog))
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
            action = listing.route(registration.action, self.catalog, found)
        except Restricted as error:
            if not owned:
                raise
            page = self.retry("Check plugin access", str(error))
            return self.with_removal(replace(page, alternative=self.removal(registration)), found.profile)
        offer = replace(registration, action=action)
        wide.annotate(connection=action.name, consent=offer == consent)
        if action == Action.CONNECTED:
            return self.commands(offer, consent)
        if action == Action.SEPARATE and self.catalog.current() and Pair(self.catalog).current():
            check_release(client)
            return self.with_removal(self.separate(registration), found.profile)
        if consent != offer:
            page = self.ask(offer)
            if owned:
                page = replace(page, alternative=self.removal(registration))
            return self.with_removal(page, found.profile)
        if action == Action.SEPARATE:
            check_release(client)
            with self.catalog.publishing():
                Pair(self.catalog).install()
            return self.separate(registration)
        with self.catalog.publishing():
            connected = connect(client, self.catalog, offer, self.machine)
        updated = replace(offer, listing=connected, action=Action.CONNECTED)
        return self.commands(updated, updated)

    def ask(self, offer: Offer) -> Page:
        if offer.action == Action.SEPARATE:
            title = "Use your usual Claude Code command"
            detail = (
                "Run claude as usual. Hands sees sessions with the Hands plugin and can send keys through Fritter "
                "or tmux. Choose Refresh projects to see what’s connected.\n\n"
                "If you need both the plugin and Fritter for one project, enable an optional command here. "
                "Your shell profile and installed plugins stay the same."
            )
        else:
            title = "Connect Claude Code"
            detail = (f"Enable {PLUGIN_ID} for your Claude Code account in {offer.config}. "
                      f"Add the hands and claude commands to new shells through {offer.found.profile}. "
                      "You keep your existing Claude Code and sign-in.")
        return Page(
            title, f"{detail}\n\nHands uses {PLUGIN_ID} to discover projects from session activity and "
            "hear requests for decisions. "
            f"Hands will set up its plugin here\n{self.catalog.folder}",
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
        return Connection(
            "Terminal commands removed",
            "New windows use your original commands. Choose Review plugin to remove this app’s session plugin too.",
            "Review plugin",
            self.page,
            shell=observed,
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
                "In your usual terminal, open a new tab, go to your project folder and run claude. "
                "Review any project trust prompt. Then refresh projects here.\n\n"
                f"{self.enabled_plugin()}",
                "Refresh connection", self.page,
                ("Remove commands", lambda: self.page(disconnect=profile)),
            )
        return Page(
            "Session discovery is set up",
            f"Add two commands to new windows through {profile}. Interactive claude will use your existing "
            "Claude Code with a private connection for typing. Use hands recall for this app’s history. "
            f"You can remove the commands here later.\n\n{self.enabled_plugin()}",
            "Connect commands",
            lambda: self.page(offer),
            self.removal(offer),
        )

    def separate(self, offer: Offer) -> Page:
        pair = Pair(self.catalog)
        return Page(
            "Project command ready",
            "Keep using claude as usual. Hands sees sessions with the Hands plugin and can send keys "
            "through Fritter or tmux.\n\n"
            "To add Fritter and the plugin just for one session, run this optional command in the project folder.\n\n"
            f"{shlex.quote(str(pair.project))}\n\nThis command loads the Hands plugin for this session from\n"
            f"{self.catalog.folder}",
            "Refresh connection", self.page,
            self.removal(offer) if offer.listing.owned(self.catalog) else None,
        )

    def enabled_plugin(self) -> str:
        return (
            f"{PLUGIN_ID} is enabled and loads from\n{self.catalog.folder}\n\n"
            "In an already open Claude Code session, run /reload-plugins. Your next prompt lets Hands discover "
            "the project. Hands can send keys through Fritter or a foreground tmux pane."
        )

    def retry(self, title: str, detail: str) -> Page:
        wide.fail(title)
        return Page(title, detail, "Try again", self.page)
