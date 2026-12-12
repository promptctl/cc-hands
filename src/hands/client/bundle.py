"""Install the native application from this Hands distribution and Python environment."""

import plistlib
import shutil
import sys
import sysconfig
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast

from hands.packaged import CLIENT_LAUNCHER
from hands.sessions.child import Children, Ran, said
from hands.sessions.waitstatus import Exited

IDENTIFIER = "com.promptctl.hands.client"
NAME = "Hands Client"


def install(children: Children, applications: Path) -> Path:
    executable = Path(sys.executable).absolute()
    libdir: object = sysconfig.get_config_var("LIBDIR")
    library: object = sysconfig.get_config_var("LDLIBRARY")
    if not isinstance(libdir, str) or not isinstance(library, str) or not (Path(libdir) / library).is_file():
        raise RuntimeError("The installed Python environment needs a loadable Python shared library.")
    launcher = Path(__file__).parents[1] / CLIENT_LAUNCHER
    destination = applications / f"{NAME}.app"
    applications.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        with (destination / "Contents/Info.plist").open("rb") as existing:
            info: object = plistlib.load(existing)
            if not isinstance(info, dict) or cast(dict[str, object], info).get("CFBundleIdentifier") != IDENTIFIER:
                raise RuntimeError(f"Another application already occupies {destination}.")
    with TemporaryDirectory(dir=applications, prefix=".hands-client-") as temporary:
        bundle = Path(temporary) / destination.name
        contents = bundle / "Contents"
        binary = contents / "MacOS" / launcher.name
        binary.parent.mkdir(parents=True)
        _ = shutil.copy2(launcher, binary)
        resources = contents / "Resources"
        resources.mkdir()
        _ = (resources / "runtime.plist").write_bytes(
            plistlib.dumps({"executable": str(executable), "library": str(Path(libdir) / library)})
        )
        _ = (contents / "Info.plist").write_bytes(
            plistlib.dumps(
                {
                    "CFBundleIdentifier": IDENTIFIER,
                    "CFBundleName": NAME,
                    "CFBundleExecutable": binary.name,
                    "CFBundlePackageType": "APPL",
                    "CFBundleVersion": "1",
                    "CFBundleShortVersionString": version("hands"),
                    "LSMinimumSystemVersion": "12.0",
                    "LSUIElement": True,
                    "NSLocalNetworkUsageDescription": "Hands Client connects to your paired Hands hub to carry your voice call.",
                    "NSMicrophoneUsageDescription": "Hands Client uses your microphone when you hold the talk key to speak to your hub.",
                }
            )
        )
        signed = children.run_blocking("/usr/bin/codesign", "--force", "--sign", "-", str(bundle), limit=30.0)
        match signed:
            case Ran(ending=Exited(code=0)):
                pass
            case _:
                raise RuntimeError(f"Could not sign Hands Client: {said(signed)}")
        backup = Path(temporary) / "previous.app"
        if destination.exists():
            _ = destination.rename(backup)
        try:
            _ = bundle.rename(destination)
        except OSError:
            if backup.exists():
                _ = backup.rename(destination)
            raise
    return destination
