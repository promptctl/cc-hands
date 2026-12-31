"""Build the native helpers for the platform of the Hands wheel."""

import os
import platform
import runpy
import subprocess
from pathlib import Path, PurePosixPath
from typing import Any

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


def wheel_target(system: str, machine: str) -> tuple[str, str, str]:
    """Go OS, Go architecture and the matching wheel platform tag for the packaged static executable."""
    match system, machine:
        case "Darwin", "arm64":
            return "darwin", "arm64", "macosx_12_0_arm64"
        case "Linux", "aarch64" | "arm64":
            return "linux", "arm64", "linux_aarch64"
        case "Linux", "x86_64":
            return "linux", "amd64", "linux_x86_64"
        case _:
            raise ValueError(f"Hands cannot build a wheel for {system} on {machine}")


class NativeHook(BuildHookInterface[Any]):
    def initialize(self, version: str, build_data: dict[str, Any]) -> None:
        root = Path(self.root)
        goos, goarch, tag = wheel_target(platform.system(), platform.machine())
        environ = {**os.environ, "GOOS": goos, "GOARCH": goarch, "CGO_ENABLED": "0"}
        # Where in the package fritter lands, as hands finds it.
        paths = runpy.run_path(str(root / "src" / "hands" / "packaged.py"))
        fritter: PurePosixPath = paths["FRITTER"]
        packaged = "hands" / fritter
        # [LAW:one-source-of-truth] one build, into the package's own source tree: a checkout's editable install runs
        # hands from src/, so it finds fritter where an installed wheel does, and a wheel takes the same file in.
        built = root / "src" / packaged
        # [LAW:no-silent-failure] no Go, or a failed build, fails the build: a hands without fritter cannot install it.
        # No VCS stamp: Go stamps a build inside a checkout with the checkout's HEAD, so every commit would change
        # fritter's bytes, which hands.sessions.wrapper.carried compares, and call every session's fritter stale.
        # Without it, fritter's bytes are its sources' alone.
        subprocess.run(
            ["go", "build", "-trimpath", "-buildvcs=false", "-o", str(built), "."],
            cwd=root / "fritter",
            env=environ,
            check=True,
        )
        if goos == "darwin":
            launcher = PurePosixPath("hands") / paths["CLIENT_LAUNCHER"]
            executable = root / "src" / launcher
            subprocess.run(
                ["clang", "-arch", "arm64", "-mmacosx-version-min=12.0", "-fobjc-arc", "-Wl,-export_dynamic", "-framework", "Foundation",
                 "-framework", "Security", "-framework", "AVFoundation", "-framework", "AppKit",
                 "-o", str(executable), str(root / "mac-client" / "launcher.m"), str(root / "mac-client" / "menu.m")],
                check=True,
            )
            subprocess.run([root / "scripts/build-audio.sh"], check=True)
            if version != "editable":
                build_data["force_include"][str(executable)] = str(launcher)
                for name in ("liblocalvqe.dylib", "localvqe.gguf", "adaptive.gguf", "LICENSE-audio.txt"):
                    packaged_audio = PurePosixPath("hands/bin") / name
                    build_data["force_include"][str(root / "src" / packaged_audio)] = str(packaged_audio)
        if version == "editable":
            return
        # The binary is ignored by git, which the wheel's file selection follows, so it is taken in by name.
        build_data["force_include"][str(built)] = str(packaged)
        build_data["pure_python"] = False
        build_data["tag"] = f"py3-none-{tag}"
