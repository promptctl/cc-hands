"""The local application's entry point, shared by Finder and its command-line tools."""

import ctypes
import fcntl
import os
import sys
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

from hands.clock import Clock
from hands.daemon.exits import Failed
from hands.sessions import wide
from hands.sessions.files import replace_whole
from hands.sessions.home import DEFAULT_HOME, HOME_VARIABLE, Home
from hands.voice.portaudio import Lists, default_input, default_output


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
            home = Home(root)
            home.application_marker.touch(mode=0o600, exist_ok=False)
            replace_whole(location, root.name, 0o600)
            return home
        if selected == DEFAULT_HOME:
            home = Home(account / DEFAULT_HOME)
        elif selected.startswith("Data-") and selected == Path(selected).name:
            home = Home(support / selected)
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
    return {
        **kept,
        HOME_VARIABLE: str(home.root),
        "PATH": f"{runtime}/bin:/usr/bin:/bin:/usr/sbin:/sbin",
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "HF_HOME": str(cache / "huggingface"),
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


@dataclass(frozen=True)
class Page:
    title: str
    detail: str
    action: str


def checked(check: Callable[[], str | Failed]) -> Page:
    """[LAW:one-source-of-truth] Open and Retry ask the same live prerequisites. No saved completion bit."""
    match check():
        case Failed(why=why):
            return Page("Hands couldn’t check your audio", why, "Try again")
        case str() as result:
            return Page("Your audio devices", result, "Check again")


def guide(check: Callable[[], str | Failed]) -> None:
    """AppKit owns the main thread and calls us off it, once per check."""
    native = ctypes.CDLL(None)
    callback = ctypes.CFUNCTYPE(None, ctypes.c_void_p)
    native.HandsGuide.argtypes = [callback]
    native.HandsGuide.restype = None
    native.HandsPage.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p]
    native.HandsPage.restype = None

    def refresh(context: int) -> None:
        try:
            page = checked(check)
        except Exception as error:
            # An exception cannot unwind through a C callback. Show it here so Retry stays available.
            page = Page("Setup couldn’t finish the check", str(error), "Try again")
        native.HandsPage(context, page.title.encode(), page.detail.encode(), page.action.encode())

    native.HandsGuide(callback(refresh))


def show(title: str, detail: str) -> None:
    alert = ctypes.CDLL(None).HandsMessage
    alert.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    alert.restype = None
    alert(title.encode(), detail.encode())


def main() -> int:
    gui = len(sys.argv) == 1
    try:
        home = application_home(Path.home())
        configured = environment(os.environ, home, Path(sys.prefix))
        os.environ.clear()
        os.environ.update(configured)
        if gui or sys.argv[1:] == ["--setup-status"]:
            from hands.daemon.cli import PROCESS_CLOCK, audit_log_of, open_portaudio

            def check() -> str | Failed:
                return setup(home, PROCESS_CLOCK, open_portaudio, audit_log_of(PROCESS_CLOCK, home).record)

            if gui:
                guide(check)
                return 0
            report = check()
            if isinstance(report, Failed):
                print(report.why, file=sys.stderr)
                return report.code
            print(report)
            return 0
    except (OSError, ImportError) as error:
        print(f"Hands couldn’t open: {error}", file=sys.stderr)
        if gui:
            show("Hands couldn’t open", str(error))
        return 1
    if sys.argv[1] == "hands-attention":
        from hands.sessions.attention import main as attention

        return attention(sys.argv[2:])
    if sys.argv[1] == "hands":
        del sys.argv[1]
    from hands.daemon.cli import entry

    return entry()


if __name__ == "__main__":
    raise SystemExit(main())
