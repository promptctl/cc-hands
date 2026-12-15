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


def handoff(component: Path, app: Path, home: Path) -> str:
    # Replace only the expanded rehearsal's console and launchctl adapters. The actual package
    # chooses when to launch, which account, how to drop privileges and which app to open.
    scripts = component / "Scripts"
    _ = (scripts / "system.sh").write_text("""console_uid() { /usr/bin/id -u; }
free_kb() { /bin/df -k "$1" | /usr/bin/awk 'END {print $4}'; }
join_session() {
    uid=$(/usr/bin/id -u)
    [ "$uid" != 0 ] && [ "$#" = 9 ] && [ "$1" = asuser ] && [ "$2" = "$uid" ] &&
        [ "$3" = /usr/bin/sudo ] && [ "$4" = -n ] && [ "$5" = -H ] && [ "$6" = -u ] &&
        [ "$7" = "#$uid" ] && [ "$8" = /usr/bin/open ] && [ "$9" = /Applications/Hands.app ] || exit 2
    exec "$APP/Contents/MacOS/Hands" --setup-status
}
""")
    return subprocess.check_output(
        [scripts / "postinstall", component, "/Applications", app.parent.parent],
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
    system = scripts / "system.sh"
    payload = component / "Payload/Hands.app"
    _ = run("/usr/bin/codesign", "--verify", "--strict", payload)
    target = temp / "startup"
    app = target / "Applications/Hands.app"
    app.parent.mkdir(parents=True)
    preflight = (scripts / "preinstall", package, "/Applications", target)
    original = system.read_text()
    _ = system.write_text("free_kb() { echo 0; }\nconsole_uid() { echo 0; }\njoin_session() { exit 2; }\n")
    assert "Free at least" in refused(*preflight)
    absent = subprocess.run([scripts / "postinstall", *preflight[1:]], capture_output=True, text=True, check=True)
    assert "Sign in" in absent.stderr
    _ = system.write_text(original)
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
        fcntl.lockf(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _ = run(*preflight)
        # Exercise denied write authority on a disposable target before retrying. No system receipt is created.
        pending = temp / "pending.app"
        _ = run("/usr/bin/ditto", payload, pending)
        app.parent.chmod(0o500)
        try:
            _ = pending.rename(app)
        except PermissionError:
            assert not list(app.parent.iterdir())
            assert list(home.iterdir()) == [dev]
            assert (dev / "voice").read_text() == "Original"
        else:
            raise AssertionError("The read-only destination allowed an installation")
        finally:
            app.parent.chmod(0o700)
        _ = pending.rename(app)
        first = handoff(component, app, home)
        holder = run(
            sys.executable,
            "-c",
            "import sys; from hands.daemon.cli import holder; lock = open(sys.argv[1], 'r+'); print(holder(lock.fileno()))",
            dev / "hands.lock",
        )
        assert int(holder) == os.getpid()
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
    again = handoff(component, app, home)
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
