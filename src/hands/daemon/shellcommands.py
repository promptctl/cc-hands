"""The two commands exposed by Hands.app in a login shell or for a single project invocation."""

import hashlib
import json
import os
import shlex
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

from hands.daemon import terminal
from hands.sessions import loginshell, wrapper
from hands.sessions.home import Home
from hands.sessions.marketplace import Catalog
from hands.sessions.payload import Payload

RECEIPT = ".hands-commands"
PROJECT_COMMAND = "helpers/hands-claude"
FILES = ("bin/hands", "helpers/claude", "helpers/fritter", PROJECT_COMMAND)


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def owned(home: Home) -> Path | None:
    """Only retire a directory we published intact, or one missing some of its original commands."""
    link = home.terminal
    if not link.exists(follow_symlinks=False):
        return None
    conflict = terminal.Conflict(f"Other files are using {link}. Hands left them in place.")
    if not link.is_symlink():
        raise conflict
    directory = link.readlink()
    if directory.parent != home.root or not directory.name.startswith(".hands-shell-") or directory.is_symlink():
        raise conflict
    if not directory.exists():
        return None
    receipt = directory / RECEIPT
    if receipt.is_symlink() or not receipt.is_file():
        raise conflict
    files = Payload.parse(receipt.read_bytes())
    for entry in directory.rglob("*"):
        name = str(entry.relative_to(directory))
        if name == "bin/claude":
            if not entry.is_symlink() or entry.readlink() != Path("../helpers/claude"):
                raise conflict
        elif name in ("bin", "helpers"):
            if entry.is_symlink() or not entry.is_dir():
                raise conflict
        elif entry != receipt and (
            name not in FILES or entry.is_symlink() or not entry.is_file() or digest(entry) != files.text(name)
        ):
            raise conflict
    return directory


@dataclass(frozen=True)
class Pair:
    catalog: Catalog

    @property
    def launch(self) -> str:
        # The native entry point reselects this app's data, including from a new project directory.
        return f'#!/bin/sh\nexec {shlex.quote(str(self.catalog.app))} hands "$@"\n'

    @property
    def path(self) -> str:
        return loginshell.command_path(self.catalog.home)

    @property
    def project(self) -> Path:
        return self.catalog.home.terminal / PROJECT_COMMAND

    @property
    def scoped(self) -> str:
        # [LAW:effects-at-boundaries] Only the new process receives this app’s plugin and command path.
        home = self.catalog.home
        exports = loginshell.project_exports(home, self.catalog.folder)
        return f'#!/bin/sh\n{exports}\nexec {shlex.quote(str(home.commands / "claude"))} "$@"\n'

    @property
    def entry(self) -> bytes:
        home = self.catalog.home
        # If a component goes missing, a fresh login can still run the original Claude and reach setup.
        required = (home.commands / "hands", home.commands / "claude", home.fritter)
        guards = " && ".join(f"[ -x {shlex.quote(str(file))} ]" for file in required)
        return (
            "\n# Hands.app — Terminal commands\n"
            f"if {guards}; then\n"
            f'  case ":$PATH:" in *:{shlex.quote(str(home.commands))}:*) ;; *) {self.path} ;; esac\n'
            "fi\n# End Hands.app\n"
        ).encode()

    def current(self) -> bool:
        home = self.catalog.home
        return (
            owned(home) is not None
            and all(
                os.access(file, os.X_OK) for file in (home.commands / "claude", home.commands / "hands", home.fritter)
            )
            and os.access(self.project, os.X_OK) and self.project.read_text() == self.scoped
            and (home.commands / "hands").read_text() == self.launch
            and wrapper.shim_of(home.commands / "claude") == wrapper.Shim(home.fritter, guarded=True)
            and wrapper.carried(home.fritter)
        )

    def selected(self, found: terminal.Resolution) -> bool:
        home = self.catalog.home
        return (
            found.wrapper_path == home.commands / "claude"
            and found.hands_path == str(home.commands / "hands")
            and not found.separate(home)
            and self.current()
        )

    def install(self) -> None:
        home = self.catalog.home
        if self.current():
            return
        old = owned(home)
        # [LAW:effects-at-boundaries] Publish both commands together. A failed copy leaves even an
        # existing shell on its previous version and a running session keeps its original executable.
        stage = Path(tempfile.mkdtemp(prefix=".hands-shell-", dir=home.root))
        try:
            _ = wrapper.install(home, destination=stage / "helpers")
            commands = stage / "bin"
            commands.mkdir()
            (commands / "claude").symlink_to("../helpers/claude")
            launcher = commands / "hands"
            _ = launcher.write_text(self.launch)
            launcher.chmod(0o700)
            scoped = stage / PROJECT_COMMAND
            _ = scoped.write_text(self.scoped)
            scoped.chmod(0o700)
            _ = (stage / RECEIPT).write_text(json.dumps({file: digest(stage / file) for file in FILES}))
            with tempfile.TemporaryDirectory(dir=home.root) as temp:
                link = Path(temp) / "commands"
                link.symlink_to(stage)
                if owned(home) != old:
                    raise terminal.Conflict("The Terminal commands changed during setup. Try again.")
                os.replace(link, home.terminal)
        finally:
            if not home.terminal.is_symlink() or home.terminal.readlink() != stage:
                shutil.rmtree(stage)
        if old:
            shutil.rmtree(old)

    def connect(self, login: terminal.Login, profile: Path) -> None:
        terminal.local_folder(login.account, profile.parent)
        entry = self.entry
        if profile.is_symlink() or (profile.exists() and not profile.is_file()):
            raise terminal.Conflict(f"Hands won’t change the link or special file at {profile}.")
        self.install()
        if profile.exists():
            content = profile.read_bytes()
            if entry in content:
                return
            if b"# Hands.app " in content:
                raise terminal.Conflict(f"The Hands entry in {profile} changed. Your login file is unchanged.")
        terminal.amend(profile, entry)

    def remove(self, login: terminal.Login, profile: Path) -> None:
        home = self.catalog.home
        prior = owned(home)
        terminal.local_folder(login.account, profile.parent)
        terminal.amend(profile, self.entry, remove=True)
        if prior:
            home.terminal.unlink()
            shutil.rmtree(prior)
