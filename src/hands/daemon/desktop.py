"""The local application's entry point, shared by Finder and its command-line tools."""

import ctypes
import fcntl
import os
import sys
from collections.abc import Mapping
from importlib.metadata import version
from pathlib import Path

from hands.sessions.home import DEFAULT_HOME, HOME_VARIABLE, Home


def application_home(account: Path) -> Home:
    """Claim the documented location only when we create it. Never migrate an earlier installation."""
    support = account / "Library/Application Support/com.promptctl.hands"
    support.mkdir(mode=0o700, parents=True, exist_ok=True)
    primary = account / DEFAULT_HOME
    private = support / "Data"
    # [LAW:no-ambient-temporal-coupling] Finder and the CLI can both be the first process.
    # Keep the private choice even if the developer later removes their own home.
    with (support / "setup.lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if private.is_symlink():
            raise OSError(f"Hands cannot safely use the link at {private}.")
        if private.is_dir():
            return Home(private)
        marker = primary / ".com.promptctl.hands"
        try:
            primary.mkdir(mode=0o700)
        except FileExistsError:
            if not primary.is_symlink() and marker.is_file():
                return Home(primary)
            private.mkdir(mode=0o700)
            return Home(private)
        marker.touch(mode=0o600, exist_ok=False)
        return Home(primary)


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


def setup(home: Home) -> str:
    from hands.daemon.cli import open_portaudio
    from hands.voice.portaudio import default_input, default_output

    audio = open_portaudio()
    try:
        microphone, speaker = default_input(audio), default_output(audio)
    finally:
        audio.terminate()
    return (
        f"Hands {version('hands')} is installed on this Mac.\n\n"
        f"Microphone   {microphone or 'Connect a microphone'}\n"
        f"Speakers   {speaker or 'Connect an output device'}\n\n"
        f"Your settings and history stay in {home.root}.\n\n"
        "Next, connect Claude Code and download the speech models."
    )


def main() -> int:
    home = application_home(Path.home())
    configured = environment(os.environ, home, Path(sys.prefix))
    os.environ.clear()
    os.environ.update(configured)
    if len(sys.argv) == 1 or sys.argv[1:] == ["--setup-status"]:
        report = setup(home)
        if len(sys.argv) == 1:
            show = ctypes.CDLL(None).HandsMessage
            show.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
            show.restype = None
            show(b"Set up Hands", report.encode())
        else:
            print(report)
        return 0
    if sys.argv[1] == "hands-attention":
        from hands.sessions.attention import main as attention

        return attention(sys.argv[2:])
    if sys.argv[1] == "hands":
        del sys.argv[1]
    from hands.daemon.cli import entry

    return entry()


if __name__ == "__main__":
    raise SystemExit(main())
