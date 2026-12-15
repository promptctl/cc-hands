"""Ordinary Claude Code as the person's next macOS Terminal window will see it."""

import asyncio
import fcntl
import hashlib
import os
import platform
import re
import shlex
import shutil
import stat
import tempfile
from collections.abc import Coroutine, Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import takewhile
from pathlib import Path

from hands.brain import pinned
from hands.brain.pinned import install as download_release
from hands.sessions import wrapper
from hands.sessions.autoupdater import UPDATER_OFF
from hands.sessions.child import Children, Ran
from hands.sessions.home import Home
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
if [[ -n "${ZSH_VERSION-}" ]]; then
    result=$(builtin whence -w 'claude') || :
    kind=${result#*: }
    resolved=$(builtin whence -p 'claude') || :
    result=$(builtin whence -w 'hands') || :
    hands_kind=${result#*: }
    hands_path=$(builtin whence -p 'hands') || :
else
    kind=$(builtin type -t 'claude') || :
    resolved=$(builtin type -P 'claude') || :
    hands_kind=$(builtin type -t 'hands') || :
    hands_path=$(builtin type -P 'hands') || :
fi
"""
    + BEGIN
    + r"""
builtin printf '%s\000' "$kind" "$resolved"
/bin/sh -c 'printf "%s\000" "$PATH" "${CLAUDE_CONFIG_DIR-}"'
builtin printf '%s\000' "${ZDOTDIR-$HOME}" "$hands_kind" "$hands_path"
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


@dataclass(frozen=True)
class CheckHelper:
    """Consent for one forwarding check applies only to this build of the user's own helper."""

    path: Path
    digest: str


type Offer = Install | Connect | CheckHelper


@dataclass(frozen=True)
class Login:
    shell: str
    account: Path
    environment: Mapping[str, str]
    home: Home

    @classmethod
    def of(cls, inherited: Mapping[str, str], home: Home) -> "Login":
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
            home,
        )

    def ordinary(self, path: Path) -> Path:
        if path.resolve().is_relative_to(self.home.brain.resolve()):
            raise Conflict(
                f"{path} points into Hands’ private Claude Code installation. Select your regular Terminal command and account before retrying."
            )
        return path

    @property
    def command(self) -> Path:
        return self.ordinary(self.account / ".local/bin/claude")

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
    fritter: Path | None
    search: str
    config: Path
    directory_setting: str
    profile: Path
    hands_kind: str
    hands_path: str

    def separate(self, home: Home) -> bool:
        """An ordinary login already has commands of its own, even before the first plugin installation."""
        return (
            self.fritter not in (None, home.fritter)
            or self.hands_kind not in ("", "none", "file", "command")
            or self.hands_path not in ("", str(home.commands / "hands"))
        )


def config_dir(environment: Mapping[str, str], cwd: Path) -> Path:
    """The Claude Code config a process with this environment, working in `cwd`, runs under: its plugins, and so whether
    hands' is one. It is the directory itself, by whatever path or link it was named, read as that process reads it."""
    named = environment.get("CLAUDE_CONFIG_DIR") or Path(environment.get("HOME") or Path.home()) / ".claude"
    # realpath, not Path.resolve: on Python 3.12 resolve raises RuntimeError on a link loop, where realpath stops.
    return Path(os.path.realpath(cwd / named))


def resolution(login: Login, output: bytes) -> Resolution:
    match output.decode(errors="replace").split("\0"):
        case [kind, resolved, search, config, dotfiles, hands_kind, hands_path, _]:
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
    # [LAW:one-source-of-truth] Only the first command can run a wrapper. It skips all other shims.
    # A relative directory ahead of the real command could select a different program in each project.
    absolute = ":".join(takewhile(os.path.isabs, search.split(":")))
    real = wrapper.real_claude(absolute) if absolute else None
    if not absolute or (real is None and search != absolute):
        raise Conflict(
            "Your command search includes a project-relative folder before Claude Code. It could run a different claude in each project."
        )
    first = shutil.which("claude", path=absolute)
    if (Path(first) if first else None) != (Path(resolved) if resolved else None):
        raise Conflict(
            "Your shell resolves claude differently from its command search path. Check the command selected by Terminal and try again."
        )
    fritter: Path | None = None
    if first and Path(first) != real:
        candidate = Path(first)
        shim = wrapper.shim_of(candidate)
        if not isinstance(shim, wrapper.Shim):
            raise Conflict(
                f"An older or unreadable Hands wrapper at {candidate} is in the way. Repair that installation and retry."
            )
        fritter = shim.fritter
        if (
            not fritter.is_absolute()
            or fritter.parent.resolve() != candidate.resolve().parent
            or fritter.name != "fritter"
            or not fritter.is_file()
            or fritter.is_symlink()
            or not os.access(fritter, os.X_OK)
        ):
            raise Conflict(
                f"The Hands wrapper at {candidate} needs its original fritter. Repair that installation and retry."
            )
    return Resolution(
        real,
        fritter,
        search,
        login.ordinary(config_dir({"HOME": str(login.account), "CLAUDE_CONFIG_DIR": config}, login.account)),
        config,
        login.ordinary(login.profile(dotfiles)),
        hands_kind,
        hands_path,
    )


def verified(children: Children, command: Path, directory: Path) -> Path:
    if not command.is_file() or not os.access(command, os.X_OK):
        raise Conflict(
            f"{command} is broken or can’t run. Restore that installation and try again. Hands won’t replace it."
        )
    executable = directory / "claude"
    try:
        _ = shutil.copy2(command, executable)
    except OSError as error:
        raise Conflict(
            f"Hands couldn’t safely stage {command} for verification ({error.strerror}). Check file access and available space, then retry."
        ) from error
    result = children.run_blocking(
        "/usr/bin/codesign", "--verify", "--strict", "-R=" + CLAUDE_CODE, str(executable), limit=TERMINAL_LIMIT
    )
    if not isinstance(result, Ran) or result.ending != Exited(0):
        raise Conflict(
            f"{command} isn’t a verified native copy of Anthropic’s Claude Code. Check that installation and try again. Hands won’t run or replace it."
        )
    return executable


def resolve(login: Login, children: Children) -> Resolution:
    code, data = login.run(children, PROBE)
    if code:
        raise Conflict("Your login shell ended before the check finished. Check Terminal and try again.")
    return resolution(login, data)


def inspect(login: Login, children: Children, approved: CheckHelper | None = None) -> Offer | Ready:
    found = resolve(login, children)
    with tempfile.TemporaryDirectory(prefix="hands-terminal-") as directory:
        return check_command(login, children, found, approved, Path(directory))


def same_account(login: Login, found: Resolution) -> str:
    # Ask a child, since shell-local values are invisible to Claude Code.
    check = 'test "$HOME" = "$1" && test "${CLAUDE_CONFIG_DIR-}" = "$2"'
    return shlex.join(("/bin/sh", "-c", check, "hands", str(login.account), found.directory_setting))


def check_command(
    login: Login, children: Children, found: Resolution, approved: CheckHelper | None, stage: Path
) -> Offer | Ready:
    # [LAW:no-ambient-temporal-coupling] A login script or an updater can replace either program before
    # exec. Verify and run the same private copies, and never declare a replaced installation ready.
    if found.real is None:
        if not login.command.exists() and not login.command.is_symlink():
            return Install()
        if str(login.command.parent) in found.search.split(":"):
            raise Conflict(
                f"{login.command} is present, but Terminal can’t use it as Claude Code. Check that command and try again."
            )
        _ = verified(children, login.command, stage)
        return Connect(found.profile, login.command.parent)
    source = login.ordinary(found.real.resolve(strict=True))
    originals = {found.real: source.stat()}
    executable = verified(children, source, stage)
    # [LAW:effects-at-boundaries] The provider can be selected by a startup file. No credential, login output
    # or account response becomes a child argument.
    prefix = " ".join(f"{key}={shlex.quote(value)}" for key, value in UPDATER_OFF.items())
    program = shlex.quote(str(executable))
    # The developer's fritter can be a different build. Exercise its actual terminal forwarding to the
    # verified executable, keeping the account response out of the wrapper.
    version_command = f"{program} --version"
    if found.fritter is not None:
        originals[found.fritter] = found.fritter.stat()
        held = stage / "fritter"
        _ = shutil.copy2(found.fritter, held)
        if not wrapper.carried(held):
            with held.open("rb") as helper:
                check = CheckHelper(found.fritter, hashlib.file_digest(helper, "sha256").hexdigest())
            if approved != check:
                return check
        # Open the output frame inside the nested tty, after the terminal driver echoes its EOF.
        child = 'test -t 0 && test -t 1 && test -S "$FRITTER_SOCKET" && ' + BEGIN + ' && exec "$1" --version'
        version_command = shlex.join((str(held), "--", "/bin/sh", "-c", child, "probe", str(executable)))
    # The next login can source changed preferences. Check the same selection before touching its account.
    same = same_account(login, found)
    code, answer = login.run(
        children, f"{same} || exit 1\n{BEGIN}\n{prefix} {version_command} && {prefix} {program} auth status --json"
    )
    if any(path.stat() != before for path, before in originals.items()):
        raise Conflict("Your Terminal installation changed during setup. Try again to check the new version.")
    version, _, status = answer.partition(b"\n")
    match = re.fullmatch(rb"(\d+\.\d+\.\d+) \(Claude Code\)", version.strip())
    if not match:
        if found.fritter is not None:
            raise Conflict(
                f"The Hands wrapper using {found.fritter} couldn’t start Claude Code. Repair that installation and retry."
            )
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
    return Ready(source, found.config, match[1].decode(), signed_in)


class PluginFailure(Conflict):
    """Only the operation, exit and recovery leave the private login."""

    def __init__(self, arguments: tuple[str, ...], code: int, output: bytes) -> None:
        self.code = code
        self.operation = " ".join(arguments[:3] if arguments[:2] == ("plugin", "marketplace") else arguments[:2])
        if re.search(rb"unknown (?:option|command)|unrecognized argument", output, re.I):
            self.reason = "unsupported"
            remedy = "Update Terminal’s Claude Code and try again."
        elif re.search(rb"managed settings|not allowed|blocked by|policy|strictKnownMarketplaces", output, re.I):
            self.reason = "policy"
            remedy = "Check your organization’s plugin restrictions in Claude Code."
        else:
            self.reason = "interrupted" if code >= 128 else "failed"
            remedy = "Check the plugin in Claude Code, then try again. Hands will check what was saved."
        super().__init__(f"Claude Code couldn’t finish {self.operation} (exit {code}). {remedy}")


@dataclass(frozen=True)
class Commands:
    """One action in a verified ordinary login. The helper and the brain never run plugin commands."""

    login: Login
    children: Children
    found: Resolution
    executable: Path
    original: os.stat_result

    def run(self, *arguments: str) -> bytes:
        # Keep the interactive login shell, but capture just the CLI response. A tty adds cursor escapes
        # to plugin list --json and status messages can include unrelated private configuration.
        real = self.found.real
        if real is None or real.stat() != self.original or resolve(self.login, self.children) != self.found:
            raise Conflict("The Terminal installation changed. Check it again before connecting sessions.")
        argv = shlex.join([str(self.executable), *arguments])
        error = self.executable.parent / "stderr"
        prefix = " ".join(f"{key}={value}" for key, value in UPDATER_OFF.items())
        # A login starts in HOME, where Claude also treats ~/.claude as project settings even
        # for a different configured account. Inspect user scope away from any of their projects.
        code, answer = self.login.run(
            self.children,
            f"""builtin cd {shlex.quote(str(self.executable.parent))} || exit 1
{same_account(self.login, self.found)} || exit 1
result=0
response=$({prefix} {argv} </dev/null 2>{shlex.quote(str(error))}) || result=$?
{BEGIN}
if [ "$result" -ne 0 ]; then /bin/cat {shlex.quote(str(error))}; fi
builtin printf '%s' "$response"
exit "$result" """,
        )
        if code:
            raise PluginFailure(arguments, code, answer)
        return answer


@contextmanager
def commands(login: Login, children: Children) -> Generator[Commands]:
    found = resolve(login, children)
    if found.real is None:
        raise Conflict("Claude Code is missing. Check your Terminal installation and try again.")
    source = login.ordinary(found.real.resolve(strict=True))
    original = source.stat()
    with tempfile.TemporaryDirectory(prefix="hands-connection-") as stage:
        yield Commands(login, children, found, verified(children, source, Path(stage)), original)


def local_folder(account: Path, directory: Path) -> None:
    if not directory.resolve().is_relative_to(account.resolve()):
        raise Conflict(
            f"{directory} points outside this account. Choose a local installation of Claude Code and retry."
        )


def install(login: Login, release: pinned.Pin, source: pinned.Source) -> None:
    """Share the verified download, never the brain's copy or its replace-on-upgrade policy."""
    command = login.command
    target = login.ordinary(login.account / ".local/share/claude/versions" / release.version)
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
    amend(path, entry)


def amend(path: Path, entry: bytes, *, remove: bool = False) -> None:
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise Conflict(f"Hands won’t change the link or special file at {path}. Check your shell settings and retry.")
    flags = os.O_RDWR | os.O_APPEND | os.O_NOFOLLOW | os.O_NONBLOCK
    fd = os.open(path, flags if remove else flags | os.O_CREAT, 0o600)
    with os.fdopen(fd, "r+b", buffering=0) as file:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise Conflict(f"Hands won’t change a shared or special login file at {path}.")
        original = file.read()
        if remove:
            if original.count(entry) != 1:
                raise Conflict(f"Can’t identify the original Hands entry in {path}. Your login file is unchanged.")
            with tempfile.TemporaryDirectory(dir=path.parent) as temp:
                replacement = Path(temp) / path.name
                _ = replacement.write_bytes(original.replace(entry, b""))
                shutil.copystat(path, replacement)
                # Reading the profile can change its access time. Check identity, edits and
                # metadata changes instead. A link substituted during the read is a change too.
                current = path.lstat()
                if (
                    not os.path.samestat(current, info)
                    or current.st_mtime_ns != info.st_mtime_ns
                    or current.st_ctime_ns != info.st_ctime_ns
                ):
                    raise Conflict("Your login file changed. Check it and retry.")
                os.replace(replacement, path)
            return
        if entry in original:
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
    if isinstance(consent, CheckHelper):
        return inspect(login, children, consent)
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
