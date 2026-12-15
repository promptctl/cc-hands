"""Ordinary Claude Code as the person's next macOS Terminal window will see it."""

import asyncio
import fcntl
import hashlib
import os
import platform
import re
import shlex
import stat
import tempfile
from collections.abc import Coroutine, Mapping
from dataclasses import dataclass
from pathlib import Path

from hands.brain import pinned
from hands.brain.pinned import install as download_release
from hands.daemon.readiness import config_dir
from hands.sessions import wrapper
from hands.sessions.autoupdater import UPDATER_OFF
from hands.sessions.child import Children, Ran
from hands.sessions.files import Unread
from hands.sessions.payload import Payload, Rejected
from hands.sessions.waitstatus import Exited

# The designated requirement from Anthropic's checksum-verified macOS release. Verify the code before
# asking for an account status. An executable name and a self-reported version prove no identity.
CLAUDE_CODE = (
    'identifier "com.anthropic.claude-code" and anchor apple generic '
    "and certificate 1[field.1.2.840.113635.100.6.2.6] and certificate leaf[field.1.2.840.113635.100.6.1.13] "
    'and certificate leaf[subject.OU] = "Q6L2SF6YDW"'
)
TERMINAL_LIMIT = 30.0
# Startup files can print greetings, and can define aliases only on a tty. Ask the Mac's terminal recorder
# for a tty with recording sent to /dev/null. Only the frame following the marker belongs to the operation.
BEGIN = r"builtin printf '\000Hands\000'"
PROBE = (
    r"""
if [[ -n "$ZSH_VERSION" ]]; then
    result=$(builtin whence -w 'claude') || :
    kind=${result#*: }
    resolved=$(builtin whence -p 'claude') || :
else
    kind=$(builtin type -t 'claude') || :
    resolved=$(builtin type -P 'claude') || :
fi
"""
    + BEGIN
    + r"""
builtin printf '%s\000' "$kind" "$resolved" "$PATH" "${CLAUDE_CONFIG_DIR-}" "${ZDOTDIR-$HOME}"
"""
)


class Conflict(Exception):
    """A problem the guide can explain without revealing terminal output or changing the user's command."""


@dataclass(frozen=True)
class Install:
    """The ordinary command is missing. Installation requires a distinct click."""


@dataclass(frozen=True)
class Connect:
    """Permission to make an existing verified directory reachable in new login shells."""

    profile: Path
    directory: Path


@dataclass(frozen=True)
class Ready:
    executable: Path
    config: Path
    version: str
    signed_in: bool


type Offer = Install | Connect


@dataclass(frozen=True)
class Login:
    shell: str
    account: Path
    environment: Mapping[str, str]

    @classmethod
    def of(cls, inherited: Mapping[str, str]) -> "Login":
        account = Path(inherited["HOME"])
        shell = inherited.get("SHELL", "/bin/zsh")
        # Finder's PATH, a venv and the packaged interpreter's environment all differ from a new Terminal.
        env = {
            key: inherited[key]
            for key in ("HOME", "USER", "LOGNAME", "LANG", "TMPDIR", "LC_ALL", "LC_CTYPE", "TZ")
            if key in inherited
        }
        return cls(
            shell,
            account,
            {
                **env,
                "SHELL": shell,
                "PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
                "TERM_PROGRAM": "Apple_Terminal",
                "TERM": "xterm-256color",
            },
        )

    @property
    def command(self) -> Path:
        return self.account / ".local/bin/claude"

    def run(self, children: Children, script: str) -> tuple[int, bytes]:
        if self.shell not in ("/bin/zsh", "/bin/bash"):
            raise Conflict(f"Hands can check Apple’s zsh or bash login shell. Your login shell is {self.shell}.")
        result = children.run_blocking(
            "/usr/bin/script",
            "-q",
            "/dev/null",
            self.shell,
            "-ilc",
            script,
            env=self.environment,
            cwd=self.account,
            limit=TERMINAL_LIMIT,
        )
        if isinstance(result, Ran) and isinstance(result.ending, Exited):
            _, marker, data = result.out.data.rpartition(b"\0Hands\0")
            if marker:
                return result.ending.code, data
        raise Conflict(
            f"Couldn’t complete the check in {self.shell}. Check that a new Terminal window opens normally and retry."
        )

    def profile(self, dotfiles: str) -> Path:
        if self.shell == "/bin/zsh":
            return Path(dotfiles) / ".zlogin"
        # Bash reads only the first of these. Creating an earlier one would disable the user's startup file.
        for name in (".bash_profile", ".bash_login", ".profile"):
            candidate = self.account / name
            if candidate.exists() or candidate.is_symlink():
                return candidate
        return self.account / ".bash_profile"


@dataclass(frozen=True)
class Resolution:
    real: Path | None
    search: str
    config: Path
    profile: Path


def resolution(login: Login, output: bytes) -> Resolution:
    match output.decode(errors="replace").split("\0"):
        case [kind, resolved, search, config, dotfiles, _]:
            pass
        case _:
            raise Conflict("Couldn’t read the command list from your login shell. Check Terminal and try again.")
    if kind not in {"", "none", "file", "command"}:
        raise Conflict(
            f"Your shell finds a {kind} named claude first. Resolve that conflict in your terminal settings and try again."
        )
    if config and not Path(config).is_absolute():
        raise Conflict(
            "CLAUDE_CONFIG_DIR changes with the project. A fixed configuration directory is needed to check your account."
        )
    # A relative entry ahead of Claude can select a different executable after changing into a project.
    entries: list[str] = []
    first: Path | None = None
    for entry in search.split(":"):
        if not Path(entry).is_absolute():
            raise Conflict(
                "Your command search includes a project-relative folder before Claude Code. It could run a different claude in each project."
            )
        entries.append(entry)
        candidate = Path(entry) / "claude"
        if not candidate.is_file() or not os.access(candidate, os.X_OK):
            continue
        if first is None:
            first = candidate
        shim = wrapper.shim_of(candidate)
        if isinstance(shim, wrapper.Stale | Unread):
            raise Conflict(
                f"An older or unreadable Hands wrapper at {candidate} is in the way. Repair that installation and retry."
            )
        if isinstance(shim, wrapper.Shim):
            if not shim.fritter.is_file() or not os.access(shim.fritter, os.X_OK):
                raise Conflict(
                    f"The Hands wrapper at {candidate} needs its original fritter. Repair that installation and retry."
                )
        else:
            break
    if (first is not None and first != Path(resolved)) or (first is None and resolved):
        raise Conflict(
            "Your shell resolves claude differently from its command search path. Check the command selected by Terminal and try again."
        )
    return Resolution(
        wrapper.real_claude(":".join(entries)),
        search,
        config_dir({"HOME": str(login.account), "CLAUDE_CONFIG_DIR": config}, login.account),
        login.profile(dotfiles),
    )


def verified(children: Children, command: Path) -> Path:
    if not command.is_file() or not os.access(command, os.X_OK):
        raise Conflict(
            f"{command} is broken or can’t run. Restore that installation and try again. Hands won’t replace it."
        )
    executable = command.resolve(strict=True)
    result = children.run_blocking(
        "/usr/bin/codesign", "--verify", "--strict", "-R=" + CLAUDE_CODE, str(executable), limit=TERMINAL_LIMIT
    )
    if not isinstance(result, Ran) or result.ending != Exited(0):
        raise Conflict(
            f"{command} isn’t a verified native copy of Anthropic’s Claude Code. Check that installation and try again. Hands won’t run or replace it."
        )
    return executable


def inspect(login: Login, children: Children) -> Offer | Ready:
    code, data = login.run(children, PROBE)
    if code:
        raise Conflict("Your login shell ended before the check finished. Check Terminal and try again.")
    found = resolution(login, data)
    if found.real is None:
        if not login.command.exists() and not login.command.is_symlink():
            return Install()
        if str(login.command.parent) in found.search.split(":"):
            raise Conflict(
                f"{login.command} is present, but Terminal can’t use it as Claude Code. Check that command and try again."
            )
        _ = verified(children, login.command)
        return Connect(found.profile, login.command.parent)
    executable = verified(children, found.real)
    # [LAW:effects-at-boundaries] The provider can be selected by a startup file. No credential, login output
    # or account response becomes a child argument.
    prefix = " ".join(f"{key}={shlex.quote(value)}" for key, value in UPDATER_OFF.items())
    program = f"{prefix} {shlex.quote(str(executable))}"
    code, answer = login.run(children, f"{BEGIN}\n{program} --version && {program} auth status --json")
    version, _, status = answer.partition(b"\n")
    match = re.fullmatch(rb"(\d+\.\d+\.\d+) \(Claude Code\)", version.strip())
    if not match:
        raise Conflict(
            f"The Claude Code at {found.real} couldn’t report a supported version. Update that installation and try again."
        )
    try:
        signed_in = Payload.parse(status).flag("loggedIn")
    except Rejected:
        raise Conflict(
            "Claude Code couldn’t report your Terminal sign-in. Check your Claude Code installation and account access, then retry."
        ) from None
    if code != (0 if signed_in else 1):
        raise Conflict(
            "Claude Code returned an inconsistent sign-in status. Check your Terminal account and try again."
        )
    return Ready(executable, found.config, match[1].decode(), signed_in)


def local_folder(account: Path, directory: Path) -> None:
    if not directory.resolve().is_relative_to(account.resolve()):
        raise Conflict(
            f"{directory} points outside this account. Choose a local installation of Claude Code and retry."
        )


def install(login: Login, release: pinned.Pin, source: pinned.Source) -> None:
    """Share the verified download, never the brain's copy or its replace-on-upgrade policy."""
    command = login.command
    target = login.account / ".local/share/claude/versions" / release.version
    for directory in (command.parent, target.parent):
        local_folder(login.account, directory)
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    if target.exists() or target.is_symlink():
        # After an interruption between publication and linking, only a complete verified build can be resumed.
        if target.is_symlink() or not target.is_file() or not os.access(target, os.X_OK):
            raise Conflict(f"Another file occupies {target}. Check that installation before retrying.")
        with target.open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != release.build(platform.machine()).checksum:
                raise Conflict(
                    f"The copy of Claude Code at {target} failed verification. Check that installation before retrying."
                )
    else:
        with tempfile.TemporaryDirectory(dir=target.parent) as stage:
            download: Coroutine[object, object, pinned.Installed] = download_release(Path(stage), release, source)
            downloaded = asyncio.run(download)
            os.link(downloaded.path, target)
    # [LAW:no-ambient-temporal-coupling] Neither operation can clobber another installer, even mid-download.
    command.symlink_to(target)


def connect(account: Path, offer: Connect) -> None:
    """Append only to the offered login file. Keep existing commands ahead of the user's native installation."""
    path = offer.profile
    local_folder(account, path.parent)
    if ":" in str(offer.directory) or "\n" in str(offer.directory):
        raise Conflict(f"Terminal can’t safely add {offer.directory} to its command search.")
    directory = shlex.quote(str(offer.directory))
    entry = (
        "\n# Claude Code — added by Hands\n"
        f'case ":$PATH:" in *:{directory}:*) ;; *) export PATH="$PATH":{directory} ;; esac\n'
    ).encode()
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise Conflict(f"Hands won’t change the link or special file at {path}. Check your shell settings and retry.")
    fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_APPEND | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    with os.fdopen(fd, "r+b", buffering=0) as file:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise Conflict(f"Hands won’t change a shared or special login file at {path}.")
        if entry in file.read():
            raise Conflict(
                f"{path} already includes Claude Code, but your login shell didn’t load it. Check the shell’s startup settings and retry."
            )
        if file.write(entry) != len(entry):
            _ = file.truncate(info.st_size)
            raise Conflict(f"Couldn’t finish updating {path}. Check available disk space and try again.")


def prepare(
    login: Login,
    children: Children,
    release: pinned.Pin,
    source: pinned.Source,
    consent: Offer | None,
) -> Offer | Ready:
    # [LAW:no-ambient-temporal-coupling] The account can change while the page is on screen. A click is
    # permission only for the action and destination displayed, never whatever turns out to be missing now.
    current = inspect(login, children)
    if consent is None or current != consent:
        return current
    match consent:
        case Install():
            install(login, release, source)
        case Connect():
            connect(login.account, consent)
    result = inspect(login, children)
    if result == consent:
        raise Conflict("A new terminal still can’t find Claude Code. Check your login shell settings and try again.")
    return result
