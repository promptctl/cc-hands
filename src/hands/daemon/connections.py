"""Independent project discovery, terminal setup and current phone inspection."""

import shlex
from collections.abc import Callable
from concurrent.futures import Executor
from functools import partial
from pathlib import Path

from hands.daemon import audiosetup, diagnostics, discovery, readiness, service
from hands.daemon.application import Application
from hands.daemon.connectphone import Code
from hands.daemon.guidance import Page
from hands.daemon.operations import Failure, Operation
from hands.daemon.panels import Button, Panel


def actions(page: Page, follow: Callable[[Callable[[], Page]], None]) -> Panel:
    choices: list[Button] = []
    if page.advance:
        choices.append(Button(("advance", page.intent), page.action, partial(follow, page.advance)))
    if page.alternative:
        label, run = page.alternative
        choices.append(Button(("alternative", page.intent), label, partial(follow, run)))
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
        return Panel("Phone", "Use your phone to talk while Hands is running.",
                     (Button("connect-phone", "Connect phone", self.connect),))


class Projects:
    def __init__(self, app: Application, worker: Executor) -> None:
        self.app = app
        self.scan = Operation[diagnostics.ProjectList](worker)
        self.connection = Operation[Page](worker)
        self.permission = Operation[audiosetup.ITermAutomation](worker)
        self.automation_settings = Operation[bool](worker)
        self.iterm: audiosetup.ITermAutomation | None = None
        self.automation_message = ""
        self.recheck_permission = False
        self.page: Page | None = None
        self.projects = diagnostics.ProjectList((), "Checking for open Claude Code projects…")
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

    def rescan_projects(self) -> None:
        self.read_projects()
        self.read_automation()

    def read_automation(self) -> None:
        self.recheck_permission = self.permission.busy
        if not self.recheck_permission:
            # [LAW:effects-at-boundaries] Read TCC as the installed app, off the Settings callback.
            self.permission.begin(self.app.audio.access.iterm_automation)

    def read_projects(self) -> None:
        signed = self.app.signed
        self.rescan = self.scan.busy
        if not self.rescan:
            shell: readiness.Search | None = None
            if isinstance(self.page, discovery.Connection):
                shell = self.page.shell
            elif self.page:
                shell = readiness.Unfindable("Check the Claude Code connection above.")
            terminals = signed.parties.terminals_on(signed.children, signed.environment)
            self.scan.begin(partial(diagnostics.project_list, signed.home, signed.parties.processes,
                                    signed.parties.inspect_prompt, shell=shell,
                                    account=Path(signed.environment["HOME"]) if "HOME" in signed.environment else None,
                                    keyboards=partial(readiness.keyboards, terminals, signed.parties.processes),
                                    history_gap=bool(self.reported and self.reported[1])))

    def collect(self) -> None:
        page = self.connection.take()
        if page:
            self.page = (Page("Couldn’t connect Claude Code", page.message, "Try again", self.app.connection)
                         if isinstance(page, Failure) else page)
            self.refresh()
            # [LAW:no-ambient-temporal-coupling] The new login selection supersedes an older scan.
            self.read_projects()
        scan = self.scan.take()
        if scan:
            if isinstance(scan, Failure):
                self.failed = True
                self.projects = diagnostics.ProjectList((), f"Couldn’t check open projects. {scan.message}")
            elif not self.rescan:
                self.failed = False
                self.projects = scan
            if self.rescan:
                self.read_projects()
        if access := self.permission.take():
            # [LAW:no-ambient-temporal-coupling] A refresh after a grant supersedes a check still in flight.
            if self.recheck_permission:
                self.read_automation()
            else:
                self.iterm = audiosetup.ITermAutomation.UNKNOWN if isinstance(access, Failure) else access
        if (opened := self.automation_settings.take()) is not None:
            self.automation_message = "" if opened is True else (
                "Couldn’t open System Settings. Follow the Automation path above."
            )

    def open_automation_settings(self) -> None:
        self.automation_settings.begin(partial(self.app.audio.open_settings, audiosetup.Pane.AUTOMATION))

    def iterm_permission(self) -> str:
        match self.iterm:
            case audiosetup.ITermAutomation.DENIED:
                return (
                    "iTerm2 Automation denied. Hands can’t identify the front iTerm2 tab. In System Settings → "
                    "Privacy & Security → Automation, expand Hands and enable iTerm. Then choose Refresh projects."
                )
            case audiosetup.ITermAutomation.NEEDS_CONSENT:
                return (
                    "iTerm2 Automation needs consent so Hands can identify the front tab. Choose Request iTerm2 "
                    "access, then Allow in the macOS prompt. Choose Refresh projects to check the result."
                )
            case audiosetup.ITermAutomation.ALLOWED:
                return "iTerm2 Automation allowed."
            case audiosetup.ITermAutomation.UNKNOWN:
                return "Couldn’t check iTerm2 Automation. Choose Refresh projects to try again."
            case _:
                return ""

    def toggle_components(self) -> None:
        self.show_components = not self.show_components

    def panel(self) -> Panel:
        page = self.page
        if self.connection.busy or not page:
            current = Panel("Claude Code", "Checking the connection in your usual shell…")
        else:
            current = actions(page, self.connection.begin)
        text = [current.detail]
        buttons = [*current.buttons]
        if permission := self.iterm_permission():
            text.append(permission)
        if self.iterm == audiosetup.ITermAutomation.DENIED:
            if not self.automation_settings.busy:
                buttons.append(Button("open-automation", "Open Automation settings", self.open_automation_settings))
            if self.automation_message:
                text.append(self.automation_message)
        elif self.iterm == audiosetup.ITermAutomation.NEEDS_CONSENT:
            buttons.append(Button("request-iterm", "Request iTerm2 access", self.app.audio.access.request_iterm_automation))
        buttons.extend((Button("refresh-projects", "Refresh projects", self.rescan_projects),
                        Button(("show-components", not self.show_components),
                               "Hide details" if self.show_components else "What’s included?", self.toggle_components)))
        if self.show_components:
            if self.commands:
                command = self.app.signed.home.commands / "hands"
                text.append(f"For this app’s history, run\n{shlex.quote(str(command))} recall")
            if self.projects.recent:
                text.append(self.projects.recent)
            text.append("Hands types confirmed drafts through Fritter or the tmux pane running Claude Code.\n"
                        "The Claude Code plugin tells Hands which projects are open and when they need you.\n"
                        "Codex Desktop chats connect automatically. Hands queues confirmed drafts in the selected chat.")
        projects = self.projects.detail
        if not self.app.voice.active:
            projects += "\n\nStart voice in Home so Hands can hear project activity and prepare drafts."
        return Panel(current.title, "\n\n".join(text), tuple(buttons), results=f"Open projects\n\n{projects}")
