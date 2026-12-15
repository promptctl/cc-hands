"""The version of the Claude Code plugin supplied by a particular installed Hands."""

import ctypes
import json
import os
import shlex
import sys
import tempfile
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

from hands.sessions import hookconfig
from hands.sessions.files import replace_whole
from hands.sessions.home import Home
from hands.sessions.payload import Payload, Rejected

NAME = hookconfig.PLUGIN_ID.split("@")[1]
REPOSITORY = "promptctl/cc-hands"
LIST = ("plugin", "marketplace", "list", "--json")
PLUGIN = Path("plugin")
MANIFEST = PLUGIN / ".claude-plugin/plugin.json"
INDEX = Path(".claude-plugin/marketplace.json")

# An editable install imports hands from <checkout>/src. A wheel uses Claude Code's registered plugin.
_PACKAGES = Path(__file__).resolve().parents[2]
CHECKOUT_PLUGIN = _PACKAGES.parent / PLUGIN if _PACKAGES.name == "src" else None


def project_plugin(home: Home) -> Path | None:
    """[LAW:one-source-of-truth] The installation starting a project selects its own session hooks."""
    return home.marketplace / PLUGIN if home.application else CHECKOUT_PLUGIN


def registrations(raw: bytes) -> list[Payload]:
    return [
        plugin for plugin in Payload.parse_list(raw, "each plugin") if plugin.fields.get("id") == hookconfig.PLUGIN_ID
    ]


def user_installs(raw: bytes) -> list[Payload]:
    return [plugin for plugin in registrations(raw) if plugin.text("scope") == "user"]


def sources(raw: bytes) -> list[Payload]:
    return [item for item in Payload.parse_list(raw, "marketplace") if item.text("name") == NAME]


def upstream(raw: bytes) -> bool:
    """[LAW:parse-dont-validate] A plugin ID also names local installations and forks."""
    match sources(raw):
        case [entry] if entry.text("source") == "github":
            return entry.text("repo") == REPOSITORY and entry.optional_text("ref") is None
        case _:
            return False


def remote_install(raw: bytes) -> bool:
    match user_installs(raw):
        case [entry] if entry.flag("enabled"):
            return entry.optional_text("readFromFolder") is None
        case _:
            return False


def exchange(current: Path, staged: Path) -> None:
    """Switch two populated directories without breaking the path used by open terminals."""
    libc = ctypes.CDLL(None, use_errno=True)
    paths = os.fsencode(current), os.fsencode(staged)
    if sys.platform == "darwin":
        status: int = libc.renamex_np(*paths, 2)  # RENAME_SWAP
    else:
        status = libc.renameat2(-100, paths[0], -100, paths[1], 2)  # AT_FDCWD, RENAME_EXCHANGE
    if status:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), current)


@dataclass(frozen=True)
class Catalog:
    home: Home
    app: Path
    release: str
    files: Mapping[Path, str]

    @classmethod
    def bundled(cls, home: Home, app: Path) -> "Catalog":
        source = app.parents[1] / "Resources/cc-hands.json"
        return cls.prepare(home, app, version("hands"), Payload.parse(source.read_bytes()))

    @classmethod
    def prepare(cls, home: Home, app: Path, release: str, source: Payload) -> "Catalog":
        manifest = Payload.parse(source.text("plugin").encode())
        if (
            manifest.text("name") + "@" + Payload.parse(source.text("marketplace").encode()).text("name")
            != hookconfig.PLUGIN_ID
        ):
            raise Rejected("The bundled marketplace is for a different plugin")
        files = {
            INDEX: source.text("marketplace"),
            MANIFEST: json.dumps({**manifest.fields, "version": release}),
            PLUGIN / hookconfig.HOOK_SCRIPT: hookconfig.installed(home),
            PLUGIN / hookconfig.HOOKS_FILE: hookconfig.rendered(),
        }
        # A skill executes in the project shell. A bare command there may select a developer's login.
        for name, command in (("attention", "hands-attention"), ("restart", "hands restart")):
            text = source.text(name)
            invocation = f"{shlex.quote(str(app))} {command}"
            bound = text.replace(f"Bash({command}", f"Bash({invocation}").replace(f"!`{command}", f"!`{invocation}")
            files[PLUGIN / "skills" / name / "SKILL.md"] = bound
        return cls(home, app, release, files)

    @property
    def folder(self) -> Path:
        return self.home.marketplace / PLUGIN

    def current(self) -> bool:
        """Verify the hook actually loaded by Claude, including its bound home."""
        root = self.home.marketplace
        if not self.home.application_marker.is_file() or self.home.application_marker.is_symlink():
            raise Rejected("Unrecognized home")
        if root.is_symlink() or self.home.root.is_symlink():
            raise Rejected("Linked marketplace")
        for relative in self.files:
            path = root
            for part in relative.parts:
                path = path / part
                if path.is_symlink():
                    raise Rejected("Linked plugin component")
            if not path.is_file():
                return False
            if path.read_bytes() != self.files[relative].encode():
                return False
        return True

    def publish(self) -> None:
        with self.publishing():
            pass

    @contextmanager
    def publishing(self) -> Generator[None]:
        """Keep the previous hooks available until Claude Code confirms this release."""
        if self.current():
            yield
            return
        root = self.home.marketplace
        with tempfile.TemporaryDirectory(dir=self.home.root) as stage:
            prepared = Path(stage) / "catalog"
            for relative, text in self.files.items():
                replace_whole(prepared / relative, text, 0o600)
            marker = ".installed-by-hands"
            replace_whole(prepared / marker, self.release, 0o600)
            if root.exists():
                if (root / marker).is_symlink() or not (root / marker).is_file():
                    raise Rejected("Another marketplace occupies this path")
                exchange(root, prepared)
                try:
                    yield
                except BaseException:
                    exchange(root, prepared)
                    raise
            else:
                # A first registration may have succeeded even if its acknowledgement was lost.
                _ = prepared.rename(root)
                yield
