"""Seal a staged local Mac runtime. Run with the app's isolated interpreter."""

import hashlib
import os
import plistlib
import re
import subprocess
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from importlib.metadata import distributions, version
from pathlib import Path
from typing import cast

SYSTEM = ("/usr/lib/", "/System/Library/")


@dataclass(frozen=True)
class Image:
    minimum: tuple[int, ...]
    paths: tuple[str, ...]
    libraries: tuple[str, ...]


def load_commands(text: str) -> Image:
    """Read the arm64 slice. An LC_ID_DYLIB names this library, it does not load another one."""
    paths: list[str] = []
    libs: list[str] = []
    minimum: tuple[int, ...] = ()
    for block in text.split("Load command ")[1:]:
        match = re.search(r"\bcmd (LC_\w+)", block)
        if match is None:
            raise ValueError(f"Unrecognized Mach-O load command {block!r}")
        command = match.group(1)
        if command == "LC_BUILD_VERSION" or command == "LC_VERSION_MIN_MACOSX":
            floor = re.search(r"\b(?:minos|version) ([\d.]+)", block)
            if floor:
                minimum = tuple(map(int, floor[1].split(".")))
        elif command == "LC_RPATH" or (command.endswith("_DYLIB") and command != "LC_ID_DYLIB"):
            value = re.search(r"\b(?:path|name) (.+?) \(offset ", block)
            if not value:
                raise ValueError(f"Missing path in {block!r}")
            (paths if command == "LC_RPATH" else libs).append(value[1])
    if not minimum:
        raise ValueError("No macOS deployment version for arm64")
    return Image(minimum, tuple(paths), tuple(libs))


def binaries(app: Path) -> Iterator[Path]:
    for file in app.rglob("*"):
        if file.is_symlink():
            if not file.resolve(strict=True).is_relative_to(app):
                raise ValueError(f"External link in Hands.app: {file}")
        elif file.is_file() and (file.suffix in {".so", ".dylib"} or os.access(file, os.X_OK)):
            with file.open("rb") as stream:
                if stream.read(4) in {b"\xcf\xfa\xed\xfe", b"\xca\xfe\xba\xbe", b"\xca\xfe\xba\xbf"}:
                    yield file


def relocate(binary: Path, app: Path, site: Path) -> tuple[int, ...]:
    output = subprocess.check_output(["otool", "-arch", "arm64", "-l", binary], text=True)
    try:
        image = load_commands(output)
    except ValueError as error:
        raise ValueError(f"{binary}: {error}") from error
    edits: list[str] = []
    roots: list[Path] = []
    for path in image.paths:
        if path.startswith("@loader_path"):
            roots.append(binary.parent / path.removeprefix("@loader_path").lstrip("/"))
        elif not path.startswith(SYSTEM):
            edits.extend(("-delete_rpath", path))
    for library in image.libraries:
        if library.startswith(SYSTEM):
            continue
        if Path(library).name == "libportaudio.2.dylib":
            # [LAW:one-source-of-truth] the locked sounddevice wheel carries universal PortAudio.
            # PyAudio's build-time Homebrew dependency must resolve to that same copy at runtime.
            portaudio = site / "_sounddevice_data/portaudio-binaries/libportaudio.dylib"
            name = "@loader_path/" + os.path.relpath(portaudio, binary.parent)
            edits.extend(("-change", library, name))
            candidates = [portaudio]
        elif library == "@rpath/libomp.dylib" and binary.name.startswith("omppool."):
            # Numba expects its host to provide OpenMP. Use the runtime already loaded by Torch.
            omp = site / "torch/lib/libomp.dylib"
            edits.extend(("-add_rpath", "@loader_path/" + os.path.relpath(omp.parent, binary.parent)))
            candidates = [omp]
        elif library.startswith("@loader_path/"):
            candidates = [binary.parent / library.removeprefix("@loader_path/")]
        elif library.startswith("@rpath/"):
            candidates = [root / library.removeprefix("@rpath/") for root in roots]
        else:
            raise ValueError(f"{binary} has an external dependency: {library}")
        if not any(path.resolve().is_relative_to(app) and path.is_file() for path in candidates):
            raise ValueError(f"{binary} cannot load {library} inside Hands.app")
    if edits:
        binary.chmod(binary.stat().st_mode | 0o200)
        _ = subprocess.run(["install_name_tool", *edits, binary], check=True)
        _ = subprocess.run(["codesign", "--force", "--sign", "-", binary], check=True)
    return image.minimum


def inventory(notices: Path) -> None:
    """Keep package-provided terms in the installed distribution next to the code they cover."""
    with (notices / "python-packages.txt").open("w") as out:
        for dist in sorted(distributions(), key=lambda d: d.name.lower()):
            if dist.name.lower() == "hands":
                continue
            meta = dist.metadata
            terms = meta.get("License-Expression") or meta.get("License")
            if not terms:
                classifiers = cast(list[str], meta.get_all("Classifier", []))
                terms = ", ".join(c for c in classifiers if c.startswith("License ::"))
            files = [str(f) for f in dist.files or () if f.name.upper().startswith(("LICENSE", "COPYING", "NOTICE"))]
            if not terms and not files:
                raise ValueError(f"Missing license information for {dist.name}")
            print(f"https://pypi.org/project/{dist.name}/{dist.version}/", terms or "", *files, sep="\n", file=out)
            print(file=out)
    with (notices / "sources.txt").open("a") as out:
        for file in [Path("uv.lock"), Path("fritter/go.sum")]:
            print(hashlib.sha256(file.read_bytes()).hexdigest(), file, file=out)


def assemble(app: Path) -> None:
    contents = app / "Contents"
    resources = contents / "Resources"
    runtime = resources / "runtime"
    site = runtime / "lib/python3.12/site-packages"
    inventory(resources / "Notices")
    minimum = max(relocate(file, app, site) for file in binaries(app))
    release = version("hands")
    info = {
        "CFBundleIdentifier": "com.promptctl.hands",
        "CFBundleName": "Hands",
        "CFBundlePackageType": "APPL",
        "CFBundleExecutable": "Hands",
        "CFBundleShortVersionString": release.split(".dev")[0],
        "CFBundleVersion": subprocess.check_output(["git", "rev-list", "--count", "HEAD"], text=True).strip(),
        "LSMinimumSystemVersion": ".".join(map(str, minimum)),
        "LSUIElement": True,
        "NSMicrophoneUsageDescription": "Hands uses the microphone for your voice check and spoken requests.",
        "NSLocalNetworkUsageDescription": "Hands connects to your phone on the same Wi-Fi network.",
    }
    _ = (contents / "Info.plist").write_bytes(plistlib.dumps(info))
    print(f"Hands {release}, macOS {info['LSMinimumSystemVersion']} or later, Apple silicon")
    for command in ("hands", "hands-attention"):
        entry = runtime / "bin" / command
        _ = entry.write_text(f'#!/bin/sh\nexec "$(/usr/bin/dirname "$0")/../../../MacOS/Hands" {command} "$@"\n')
        entry.chmod(0o755)


if __name__ == "__main__":
    assemble(Path(sys.argv[1]).resolve())
