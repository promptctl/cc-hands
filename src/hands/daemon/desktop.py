"""The local application's entry point, shared by Finder and its command-line tools."""

import ctypes
import fcntl
import os
import plistlib
import sys
import tempfile
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING

from hands.brain import pinned
from hands.clock import Clock
from hands.daemon import terminal
from hands.daemon.exits import Failed
from hands.daemon.guidance import Page as Page
from hands.sessions import wide
from hands.sessions.child import Children
from hands.sessions.files import replace_whole
from hands.sessions.home import DEFAULT_HOME, HOME_VARIABLE, Home
from hands.voice.portaudio import Lists, default_input, default_output
from hands.voice.wifiname import ZONE

if TYPE_CHECKING:
    from hands.daemon.application import Application, Menu


def application_home(account: Path) -> Home:
    """Claim the documented location only when we create it. Never migrate an earlier installation."""
    support = account / "Library/Application Support/com.promptctl.hands"
    support.mkdir(mode=0o700, parents=True, exist_ok=True)
    if support.is_symlink():
        raise OSError(f"Hands cannot safely use the link at {support}.")
    location = support / "location"
    # [LAW:no-ambient-temporal-coupling] Finder and the CLI can both be the first process.
    # A later change to the developer's home must never redirect the app to a different history.
    with (support / "setup.lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            selected = location.read_text()
        except FileNotFoundError:
            root = account / DEFAULT_HOME
            try:
                root.mkdir(mode=0o700)
            except FileExistsError:
                root = Path(tempfile.mkdtemp(dir=support, prefix="Data-"))
            home = Home(root, application=True)
            home.application_marker.touch(mode=0o600, exist_ok=False)
            replace_whole(location, root.name, 0o600)
            return home
        if selected == DEFAULT_HOME:
            home = Home(account / DEFAULT_HOME, application=True)
        elif selected.startswith("Data-") and selected == Path(selected).name:
            home = Home(support / selected, application=True)
        else:
            raise OSError(f"Hands cannot read its data location in {location}. Restore it before reopening Hands.")
        marker = home.application_marker
        if home.root.is_symlink() or marker.is_symlink() or not marker.is_file():
            raise OSError(f"Restore the original Hands data folder at {home.root} before reopening Hands.")
        return home


def environment(inherited: Mapping[str, str], home: Home, runtime: Path) -> dict[str, str]:
    """The interpreter starts isolated. Python, terminal and model subprocesses need the same isolation."""
    kept = {
        key: value
        for key, value in inherited.items()
        if key
        in {
            "HOME",
            "USER",
            "LOGNAME",
            "LANG",
            "TMPDIR",
            "TERM",
            "SHELL",
            "LC_ALL",
            "LC_CTYPE",
            "TZ",
            "__CF_USER_TEXT_ENCODING",
            "SECURITYSESSIONID",
            "XPC_SERVICE_NAME",
            "XPC_FLAGS",
        }
    }
    cache = home.root / "cache"
    # Only the release builder supplies the managed phone domain.
    zone = runtime.parent / "phone-zone"
    if zone.is_file():
        kept[ZONE] = zone.read_text().strip()
    return {
        **kept,
        HOME_VARIABLE: str(home.root),
        "PATH": f"{runtime}/bin:/usr/bin:/bin:/usr/sbin:/sbin",
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "HF_HOME": str(cache / "huggingface"),
        # Setup transfers pinned files explicitly. A default speech load must not try gated cloning weights.
        "HF_HUB_OFFLINE": "1",
        # The hub builds headers before looking in its offline cache. Public speech needs no credential.
        "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
        "XDG_CACHE_HOME": str(cache),
        "NLTK_DATA": str(cache / "nltk_data"),
    }


def setup(
    home: Home, clock: Clock, portaudio: Callable[[], Lists], record: Callable[[wide.WideEvent], None]
) -> str | Failed:
    with wide.unit("hands.command", record, wide.begun(clock)):
        release = version("hands")
        wide.annotate(command="setup", build=release, stage="audio_devices")
        try:
            audio = portaudio()
            try:
                microphone, speaker = default_input(audio), default_output(audio)
            finally:
                audio.terminate()
        except (ImportError, OSError) as error:
            # [LAW:nothing-unseen] Device names, including those a driver embeds in errors, stay on screen.
            wide.annotate(exit_code=1)
            wide.fail(wide.exited(1, "Could not check audio devices"))
            return Failed(1, f"Check your sound settings and reopen Hands. The audio check failed ({error}).")
        wide.annotate(has_input=bool(microphone), has_output=bool(speaker), exit_code=0)
        return (
            f"Hands {release} is installed on this Mac.\n\n"
            f"Microphone   {microphone or 'Connect a microphone'}\n"
            f"Speakers   {speaker or 'Connect an output device'}\n\n"
            f"Your settings and history stay in {home.root}.\n\n"
            "Next, connect Claude Code and download the speech models."
        )


def checked(check: Callable[[], str | Failed], advance: Callable[[], Page] | None = None) -> Page:
    """[LAW:one-source-of-truth] Open and Retry ask the same live prerequisites. No saved completion bit."""
    match check():
        case Failed(why=why):
            return Page("Hands couldn’t check your audio", why, "Try again")
        case str() as result:
            return Page("Your audio devices", result, "Continue" if advance else "Check again", advance)


@dataclass(frozen=True)
class TerminalSetup:
    login: terminal.Login
    children: Children
    record: Callable[[wide.WideEvent], None]
    release: pinned.Pin
    source: pinned.Source
    proceed: Callable[[], Page] | None = None

    def page(self, consent: terminal.Offer | None = None) -> Page:
        with wide.unit("setup.terminal", self.record, wide.begun(self.children.clock)):
            wide.annotate(action=type(consent).__name__ if consent else "check")
            try:
                result = terminal.prepare(self.login, self.children, self.release, self.source, consent)
            except terminal.Conflict as error:
                wide.fail("terminal conflict")
                return Page("Check Claude Code in Terminal", str(error), "Try again", self.page)
            except pinned.Uninstallable:
                wide.fail("could not download or verify Claude Code")
                return Page(
                    "Couldn’t get Claude Code",
                    "Hands couldn’t download and verify the release from Anthropic. Check your connection and available space, then try again. No new command was installed.",
                    "Try again",
                    self.page,
                )
            except OSError as error:
                wide.annotate(errno=error.errno)
                wide.fail("could not complete Terminal setup")
                return Page(
                    "Couldn’t set up Terminal",
                    f"Check access to your files and try again.\n\n{error}",
                    "Try again",
                    self.page,
                )
            wide.annotate(result=type(result).__name__)
            match result:
                case terminal.Install():
                    return Page(
                        "Install Claude Code for Terminal",
                        "Hands didn’t find Claude Code. Download the verified Mac release from Anthropic for this account? "
                        "It will live in ~/.local and keep its own updates. You can close setup to leave it uninstalled.",
                        "Install Claude Code",
                        lambda: self.page(result),
                    )
                case terminal.Connect(profile=profile):
                    return Page(
                        "Make claude available in Terminal",
                        f"Hands can add ~/.local/bin to the end of your command search in {profile}. "
                        "New terminals will find Claude Code. Your existing commands keep their priority.",
                        "Set up Terminal",
                        lambda: self.page(result),
                    )
                case terminal.CheckHelper(path=helper):
                    return Page(
                        "Another Hands installation starts claude",
                        f"Your wrapper uses {helper}. This program differs from the one in this app. "
                        "If you recognize and trust this build, allow it to run Claude Code’s version check once. "
                        "Otherwise close setup. Hands won’t replace it.",
                        "Run this helper once",
                        lambda: self.page(result),
                    )
                case terminal.Ready():
                    wide.annotate(version=result.version, signed_in=result.signed_in)
                    account = (
                        "Claude Code reports a sign-in for Terminal. You’ll keep using that account."
                        if result.signed_in
                        else "When you first run claude in your project, follow Claude Code’s prompts to sign in for Terminal."
                    )
                    return Page(
                        f"Claude Code {result.version} is ready for Terminal",
                        f"{account} Review any request to trust a folder in that terminal.\n\nHands uses its own sign-in, separate from Terminal.",
                        "Continue" if self.proceed else "Check again",
                        self.proceed or self.page,
                    )


def progress(title: str, detail: str) -> bool:
    report = ctypes.CDLL(None).HandsProgress
    report.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    report.restype = ctypes.c_bool
    result: bool = report(title.encode(), detail.encode())
    return result


def publish(menu: "Menu | None") -> None:
    show_menu = ctypes.CDLL(None).HandsMenu
    show_menu.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_bool]
    show_menu.restype = None
    if menu:
        show_menu(menu.title.encode(), menu.detail.encode(), menu.terminal)
    else:
        show_menu(None, None, False)


def guide(controller: "Application") -> None:
    """AppKit owns the main thread. Quit addresses only the service, independently of the guide worker."""
    from hands.daemon.application import Action
    from hands.daemon.connectphone import Code

    native = ctypes.CDLL(None)
    callback = ctypes.CFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_int)
    native.HandsGuide.argtypes = [callback]
    native.HandsGuide.restype = None
    native.HandsPage.argtypes = [ctypes.c_void_p, *([ctypes.c_char_p] * 5)]
    native.HandsPage.restype = None

    current: Page | None = None

    def refresh(context: int, command: int) -> bool:
        nonlocal current
        try:
            if command == Action.QUIT:
                return controller.quit()
            page = controller.visit(current, Action(command))
        except Exception as error:
            # An exception cannot unwind through the native callback. Keep Quit available on a status failure.
            if command == Action.QUIT:
                return False
            if controller.voice.active:
                from hands.daemon.application import Menu

                controller.show(Menu("⚠︎ Hands", "Can’t check voice"))
            page = Page("Hands couldn’t finish the check", str(error), "Try again", controller.open)
        if page is not current or command != Action.POLL:
            current = page
            other = page.alternative[0].encode() if page.alternative else None
            image = page.image if isinstance(page, Code) else None
            native.HandsPage(context, page.title.encode(), page.detail.encode(), page.action.encode(), other, image)
        return True

    native.HandsGuide(callback(refresh))


def present(controller: "Application") -> None:
    """[LAW:single-enforcer] Finder reopens the same window. Direct launches also share one menu owner."""
    from hands.daemon import cli

    with (controller.signed.home.root / "app-menu.lock").open("a+b") as lock:
        while True:
            try:
                fcntl.lockf(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if (pid := cli.holder(lock.fileno())) is not None:
                    front = ctypes.CDLL(None).HandsFront
                    front.argtypes = [ctypes.c_int]
                    front.restype = None
                    front(pid)
                    return
        try:
            guide(controller)
        finally:
            if controller.voice.active and not controller.quit():
                raise OSError("Hands could not confirm that its voice service stopped.")


def show(title: str, detail: str) -> None:
    alert = ctypes.CDLL(None).HandsMessage
    alert.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    alert.restype = None
    alert(title.encode(), detail.encode())


def check_install(runtime: Path, build: str) -> None:
    """Load the guide and its catalog before the package changes Applications or opens a real home."""
    from hands.daemon.audiosetup import Permissions
    from hands.sessions.marketplace import Catalog

    contents = runtime.parents[1]
    match plistlib.loads((contents / "Info.plist").read_bytes()):
        case {"CFBundleVersion": str(number), "HandsRelease": str(release)} if (
            number == build and release == version("hands")
        ):
            _ = Permissions.installed()
        case _:
            raise ValueError("The Hands runtime and application versions differ.")
    with tempfile.TemporaryDirectory() as folder:
        catalog = Catalog.bundled(Home(Path(folder), application=True), contents / "MacOS/Hands")
        print(f"Hands {catalog.release} ({build})")


def main() -> int:
    installing = len(sys.argv) == 3 and sys.argv[1] == "--finish-install"
    gui = len(sys.argv) == 1 or installing
    if len(sys.argv) == 3 and sys.argv[1] == "--check-install":
        check_install(Path(sys.prefix), sys.argv[2])
        return 0
    try:
        home = application_home(Path.home())
        configured = environment(os.environ, home, Path(sys.prefix))
        os.environ.clear()
        os.environ.update(configured)
        login = len(sys.argv) == 3 and sys.argv[1] == "--setup-login"
        if gui or login or sys.argv[1:] == ["--setup-status"]:
            from hands.clock import SYSTEM
            from hands.daemon.cli import audit_log_of, open_portaudio

            # [LAW:effects-at-boundaries] the desktop app's process binds the machine's clock here, where it starts.
            clock = SYSTEM

            def check() -> str | Failed:
                return setup(home, clock, open_portaudio, audit_log_of(clock, home).record)

            if gui or login:
                from concurrent.futures import ThreadPoolExecutor
                from dataclasses import replace
                from threading import Event

                from hands.brain.configdir import this_machine
                from hands.daemon import (
                    account,
                    audiosetup,
                    connectphone,
                    diagnostics,
                    discovery,
                    readiness,
                    service,
                    speech,
                )
                from hands.daemon.application import Application, Checking, Checks
                from hands.daemon.cli import parties_on, spawned_children
                from hands.sessions import heartbeat
                from hands.sessions.child import Probes
                from hands.sessions.marketplace import Catalog
                from hands.sessions.payload import Rejected
                from hands.voice.phoneaddress import phone_token
                from hands.voice.wifi import Unavailable, current

                record = audit_log_of(clock, home).record
                guide_probes = Probes()
                parties = parties_on(this_machine(), guide_probes)
                app = Path(sys.prefix).parents[1] / "MacOS/Hands"
                shell = terminal.Login.of(configured, home)
                private = parties.children_on(clock, lambda _: None)

                def sessions() -> Page:
                    return connection.page()

                local = speech.setup(
                    home,
                    private,
                    configured,
                    Path(sys.executable),
                    record,
                    progress,
                    lambda: signed.page(),
                    sessions,
                )
                signed = account.setup(home, configured, app, parties, clock, record, local.page)
                if login:
                    return signed.login(sys.argv[2])
                ordinary = TerminalSetup(
                    shell,
                    parties.children_on(clock, record),
                    record,
                    pinned.PIN,
                    pinned.RELEASE,
                    signed.introduction,
                )
                voice = audiosetup.setup(
                    home, signed.checkpoint, private, record, progress, local.page, lambda: controller.confirmed()
                )
                connection = discovery.Setup(
                    Catalog.bundled(home, app), shell, private, record, parties.machine, voice.begin
                )

                def reconnect() -> Page:
                    # The new login may need the guided PATH step before it can even list plugins.
                    discover = replace(connection, proceed=controller.start)
                    return replace(ordinary, proceed=discover.page).page()

                def projects(owner: service.Observed) -> Checking:
                    probes = Probes()
                    cancelled = Event()
                    checks = spawned_children(clock, lambda _: None, probes=probes)

                    def cancel() -> None:
                        cancelled.set()
                        probes.close()

                    result = worker.submit(
                        diagnostics.projects, owner, replace(connection, children=checks), parties.processes,
                        parties.inspect_prompt, cancelled.is_set, controller.check_projects, lambda: controller.review(owner),
                    )
                    return Checking(result, cancel)

                def project(owner: service.Observed) -> Checking:
                    probes = Probes()
                    checks = spawned_children(clock, lambda _: None, probes=probes)
                    action = replace(connection, children=checks).project_window
                    return Checking(worker.submit(action, controller.status, lambda: controller.review(owner)), probes.close)

                async def pairing(owner: service.Observed, revoke: str | None) -> Page:
                    try:
                        if not configured.get(ZONE):
                            raise Unavailable("This build has no Wi-Fi address service. Use a release configured for phone access.")
                        result = await current(
                            home, phone_token(clock, home), started=owner.verdict.status.started_at.isoformat(), revoke=revoke,
                        )
                    except (OSError, Rejected, Unavailable) as error:
                        return diagnostics.Inspection(
                            "Couldn’t disconnect" if revoke else "Can’t show a code",
                            str(error), "Check again", controller.connect_phone, ("Back to Hands", controller.status),
                            owner=owner,
                        )
                    return connectphone.page(
                        owner, result, controller.status, controller.connect_phone, controller.connect_phone,
                    )

                def phone(owner: service.Observed, revoke: str | None) -> Checking:
                    def request() -> Awaitable[Page]:
                        return pairing(owner, revoke)

                    future = service.submit(supervisor, request)

                    def cancel() -> None:
                        _ = future.cancel()

                    return Checking(future, cancel)

                with (
                    service.launcher(spawned_children(clock, record), home, configured) as (launch, supervisor),
                    ThreadPoolExecutor(max_workers=1, thread_name_prefix="Hands Terminal") as worker,
                ):
                    managed = service.Service(
                        launch,
                        lambda: service.owner(home.lock),
                        lambda: heartbeat.look(parties.processes, home.status, clock.wall()),
                    )
                    controller = Application(
                        managed,
                        signed,
                        voice,
                        lambda: checked(check, ordinary.page),
                        local.page,
                        Checks(project),
                        reconnect,
                        publish,
                        guide_probes.close,
                        projects,
                        phone,
                        lambda: readiness.app_plugin(private, shell, parties.machine, connection.catalog)[0],
                    )
                    present(controller)
                return 0
            # Probe only the binding here. The diagnostic must never request or change access.
            from hands.daemon.audiosetup import Permissions

            _ = Permissions.installed()
            report = check()
            if isinstance(report, Failed):
                print(report.why, file=sys.stderr)
                return report.code
            print(report)
            return 0
    except (OSError, ImportError) as error:
        print(f"Hands couldn’t open: {error}", file=sys.stderr)
        if gui and not installing:
            show("Hands couldn’t open", str(error))
        return 1
    if sys.argv[1] == "hands-attention":
        from hands.sessions.attention import main as attention

        return attention(sys.argv[2:])
    if sys.argv[1] == "hands":
        del sys.argv[1]
    from hands.daemon.cli import entry

    return entry(home)


if __name__ == "__main__":
    raise SystemExit(main())
