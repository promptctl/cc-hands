"""Rehearse delivery in a disposable root, without writing a receipt or joining a real login session."""

import fcntl
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from macpkg import Developer, digest, require_digest, run


def refused(*args: str | Path) -> str:
    result = subprocess.run(args, capture_output=True, text=True, timeout=60)
    if result.returncode == 0:
        raise AssertionError(f"Unexpected success from {args[0]}")
    return result.stderr


def delivery(package: Path, temp: Path) -> None:
    # Local transport identity only. The release check below must reject it even with a matching digest.
    key = Ed25519PrivateKey.generate()
    expected = digest(package)
    signature = key.sign(bytes.fromhex(expected))
    download = temp / "download.pkg"
    _ = shutil.copyfile(package, download)
    key.public_key().verify(signature, bytes.fromhex(digest(download)))
    with download.open("ab") as stream:
        _ = stream.write(b"changed after signing")
    try:
        key.public_key().verify(signature, bytes.fromhex(digest(download)))
    except InvalidSignature:
        pass
    else:
        raise AssertionError("A modified download retained the rehearsal signature")
    try:
        require_digest(download, expected)
    except ValueError:
        pass
    else:
        raise AssertionError("Accepted altered content")
    download.unlink()
    try:
        Developer("ABCDE12345", "Rehearsal").verify(package, expected)
    except (subprocess.CalledProcessError, ValueError):
        print("Developer ID check rejected the rehearsal installer")
    else:
        raise AssertionError("A local rehearsal passed the release check")
    print("Verified the rehearsal transfer and rejected changed bytes", expected)


def handoff(scripts: Path, app: Path, home: Path) -> str:
    # The fixture receives the real handoff arguments in place of launchctl. It can only run the unprivileged app.
    launcher = home / "session"
    _ = launcher.write_text("""#!/bin/sh
set -eu
uid=$(/usr/bin/id -u)
[ "$uid" != 0 ]
[ "$#" = 9 ] && [ "$1" = asuser ] && [ "$2" = "$uid" ] && [ "$3" = /usr/bin/sudo ] &&
    [ "$4" = -n ] && [ "$5" = -H ] && [ "$6" = -u ] && [ "$7" = "#$uid" ] &&
    [ "$8" = /usr/bin/open ] && [ "$9" = "$APP" ] || exit 2
exec "$9/Contents/MacOS/Hands" --setup-status
""")
    launcher.chmod(0o700)
    return subprocess.check_output(
        [
            "/bin/sh",
            "-ec",
            '. "$1"; open_setup "$2" "$3" "$4"',
            "sh",
            scripts / "policy.sh",
            str(os.getuid()),
            app,
            launcher,
        ],
        env={"PATH": "/usr/bin:/bin", "APP": str(app), "HOME": str(home), "HANDS_HOME": str(home / ".hands")},
        text=True,
        timeout=60,
    )


def exercise(package: Path, temp: Path) -> None:
    if os.getuid() == 0:
        raise RuntimeError("Rehearse as an ordinary user.")
    delivery(package, temp)
    # Ask Installer to evaluate the product. Never run Installer's commit operation on the builder.
    _ = run("/usr/sbin/installer", "-showChoicesXML", "-pkg", package, "-target", "/")
    expanded = temp / "expanded"
    _ = run("/usr/sbin/pkgutil", "--expand-full", package, expanded)
    component = expanded / "local.pkg"
    scripts = component / "Scripts"
    policy = scripts / "policy.sh"
    payload = component / "Payload/Hands.app"
    _ = run("/usr/bin/codesign", "--verify", "--strict", payload)
    target = temp / "startup"
    app = target / "Applications/Hands.app"
    app.parent.mkdir(parents=True)
    preflight = (scripts / "preinstall", package, "/Applications", target)
    assert "Free at least" in refused("/bin/sh", "-ec", '. "$1"; check_destination "$2" 1 2048 none', "sh", policy, app)
    assert "Sign in" in refused("/bin/sh", "-ec", '. "$1"; open_setup 0 "$2" /usr/bin/false', "sh", policy, app)
    _ = app.write_text("someone else's app")
    assert "backup" in refused(*preflight)
    assert app.read_text() == "someone else's app"
    app.unlink()
    app.symlink_to(payload)
    assert "backup" in refused(*preflight)
    app.unlink()

    home = temp / "developer"
    dev = home / ".hands"
    dev.mkdir(parents=True)
    _ = (dev / "voice").write_text("Original")
    _ = (dev / "history").write_text("Earlier project")
    with (dev / "hands.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _ = run(*preflight)
        # Emulate Installer's payload placement in a private Applications directory.
        _ = run("/usr/bin/ditto", payload, app)
        first = handoff(scripts, app, home)
        assert str(home / "Library/Application Support") in first
        _ = subprocess.run(
            [app / "Contents/Resources/runtime/bin/hands-attention", "finished", "full"],
            env={"HOME": str(home), "PATH": "/usr/bin:/bin"},
            check=True,
            capture_output=True,
        )
    # Development has stopped. Reopening and installing the same release retain the chosen home.
    _ = run(*preflight)
    backup = app.rename(temp / "first")
    _ = payload.rename(app)
    again = handoff(scripts, app, home)
    assert first.split("stay in ")[1] == again.split("stay in ")[1]
    settings = subprocess.check_output(
        [app / "Contents/Resources/runtime/bin/hands-attention"],
        env={"HOME": str(home), "PATH": "/usr/bin:/bin"},
        text=True,
    )
    assert "I tell each finished turn as it finishes" in settings
    assert (dev / "voice").read_text() == "Original"
    assert (dev / "history").read_text() == "Earlier project"
    assert set(dev.iterdir()) == {dev / "voice", dev / "history", dev / "hands.lock"}
    _ = run("/usr/bin/codesign", "--verify", "--strict", app)
    _ = (app / "Contents/Resources/runtime/bin/python3.12").unlink()
    assert "backup" in refused(*preflight)
    _ = refused("/usr/bin/codesign", "--verify", "--strict", app)
    _ = app.rename(temp / "damaged")
    _ = run(*preflight)
    _ = backup.rename(app)
    print(first.splitlines()[0])
    print("Setup resumed across replacement. Development and the backup survived. No system install was attempted.")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="hands-pkg-") as temporary:
        exercise(Path(sys.argv[1]).resolve(strict=True), Path(temporary))
