"""Independent project discovery, terminal setup and current phone inspection."""

from collections.abc import Callable
from concurrent.futures import Executor
from functools import partial

from hands.daemon import diagnostics, service
from hands.daemon.application import Application
from hands.daemon.connectphone import Code
from hands.daemon.guidance import Page
from hands.daemon.operations import Failure, Operation
from hands.daemon.panels import Button, Panel


def actions(page: Page, follow: Callable[[Callable[[], Page]], None]) -> Panel:
    choices: list[Button] = []
    if page.advance:
        choices.append(Button(page.action, partial(follow, page.advance)))
    if page.alternative:
        label, run = page.alternative
        choices.append(Button(label, partial(follow, run)))
    return Panel(page.title, page.detail, tuple(choices), page.image if isinstance(page, Code) else None)


class Phone:
    def __init__(self, app: Application, back: Callable[[Page], None]) -> None:
        self.app = app
        self.back = back
        self.current: diagnostics.Inspection | None = None

    def dismiss(self) -> None:
        self.app.checks.cancel()
        self.current = None

    def receive(self, result: Page) -> None:
        if isinstance(result, diagnostics.Inspection):
            self.current = result
        else:
            self.dismiss()
            self.back(result)

    def connect(self) -> None:
        if self.app.voice.active:
            self.receive(self.app.connect_phone())

    def follow(self, operation: Callable[[], Page]) -> None:
        if self.current:
            self.receive(self.app.phone_page(self.current, self.app.voice.read(), operation))

    def observe(self, state: service.State) -> None:
        if self.current:
            self.receive(self.app.phone_page(self.current, state))

    def panel(self, home: Button) -> Panel:
        if self.current:
            return actions(self.current, self.follow)
        if not self.app.voice.active:
            return Panel("Phone", "Start voice on this Mac to connect a phone.", (home,))
        return Panel("Phone", "Use your phone to talk while Hands is running.", (Button("Connect phone", self.connect),))


class Projects:
    def __init__(self, app: Application, worker: Executor) -> None:
        self.app = app
        self.scan = Operation[diagnostics.ProjectList](worker)
        self.connection = Operation[Page](worker)
        self.page: Page | None = None
        self.projects = diagnostics.ProjectList((), "No connected projects open")
        self.failed = False
        self.show_components = False
        self.reported: tuple[int, bool] | None = None
        self.rescan = False
        self.commands = self.connected()

    def connected(self) -> bool:
        return (self.app.signed.home.commands / "hands").is_file()

    def refresh(self) -> None:
        self.commands = self.connected()

    def open(self) -> None:
        if not self.connection.busy:
            self.connection.begin(self.app.connection)

    def observe(self, state: service.Observed) -> None:
        current = (state.verdict.status.live_sessions, state.history_gap)
        if current != self.reported:
            self.reported = current
            self.read_projects()

    def read_projects(self) -> None:
        signed = self.app.signed
        self.rescan = self.scan.busy
        if not self.rescan:
            self.scan.begin(partial(diagnostics.project_list, signed.home, signed.parties.processes,
                                    signed.parties.inspect_prompt, history_gap=bool(self.reported and self.reported[1])))

    def collect(self) -> None:
        scan = self.scan.take()
        if scan:
            self.failed = isinstance(scan, Failure)
            self.projects = (diagnostics.ProjectList((), f"Couldn’t check open projects. {scan.message}")
                             if isinstance(scan, Failure) else scan)
            if self.rescan:
                self.read_projects()
        page = self.connection.take()
        if page:
            self.page = (Page("Couldn’t connect Claude Code", page.message, "Try again", self.app.connection)
                         if isinstance(page, Failure) else page)
            self.refresh()

    def toggle_components(self) -> None:
        self.show_components = not self.show_components

    def panel(self) -> Panel:
        page = self.page
        if self.connection.busy or not page:
            current = Panel("Claude Code", "Checking the connection in your usual shell…")
        else:
            current = actions(page, self.connection.begin)
        text = [self.projects.detail, current.detail]
        buttons = [*current.buttons, Button("Refresh projects", self.read_projects),
                   Button("Hide details" if self.show_components else "What’s included?", self.toggle_components)]
        if self.show_components:
            text.append(self.projects.recent)
            status = "Installed for Hands" if self.commands else "Available with Hands"
            text.append(f"{status} · The Hands command shows recent conversations with recall.\n"
                        "Fritter comes with Hands. It lets Hands type a draft you’ve confirmed.\n"
                        "The Claude Code plugin tells Hands which projects are open and when they need you.")
        return Panel(current.title, "\n\n".join(text), tuple(buttons))
