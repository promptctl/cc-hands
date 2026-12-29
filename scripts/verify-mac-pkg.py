"""Rehearse delivery in a disposable root, without writing a receipt or joining a real login session."""

import fcntl
import os
import plistlib
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from importlib.metadata import Distribution
from pathlib import Path

from candidate import digest
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from macpkg import INCOMING, Developer, rehearsal_requirement, require_digest, run

from hands.daemon.desktop import application_home, environment
from hands.sessions.attention import attention, set_attention
from hands.sessions.home import Home, default_home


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


# [LAW:effects-at-boundaries] release-mac.sh runs the signed startup probe. Rehearse
# the installer's login-session requests without launching each disposable copy.
SESSION = """console_uid() { /usr/bin/id -u; }
free_kb() { /bin/df -k "$1" | /usr/bin/awk 'END {print $4}'; }
join_session() {
    uid=$(/usr/bin/id -u)
    [ "$uid" != 0 ] && [ "$1" = asuser ] && [ "$2" = "$uid" ] &&
        [ "$3" = /usr/bin/sudo ] && [ "$4" = -n ] && [ "$5" = -H ] && [ "$6" = -u ] &&
        [ "$7" = "#$uid" ] || exit 2
    if [ "$8" = "$APP/Contents/MacOS/Hands" ]; then
        [ "$#" = 9 ] && [ "$9" = --open-install ] || exit 3
        # Even a same-version repair must open the file that passed the probe.
        [ "$probed" = "$(/usr/bin/stat -f '%d:%i' "$8")" ] || exit 7
        echo "$9" >> "$REQUESTS"
        case "$FAULT" in
            busy) return 75 ;;
            open) return 1 ;;
        esac
    else
        [ "$#" = 10 ] && [ "$8" = "$STAGE/Contents/MacOS/Hands" ] && [ "$9" = --check-install ] || exit 4
        number=$(/usr/bin/plutil -extract CFBundleVersion raw "$STAGE/Contents/Info.plist") || exit 5
        [ "${10}" = "$number" ] || exit 6
        probed=$(/usr/bin/stat -f '%d:%i' "$8") || exit 7
        echo "$9" >> "$REQUESTS"
        [ "$FAULT" != runtime ]
    fi
}
"""


def clone(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    _ = run("/bin/cp", "-cR", source, target)


def hands_distribution(contents: Path) -> Path:
    distribution, = (contents / "Resources/runtime/lib/python3.12/site-packages").glob("hands-*.dist-info")
    return distribution


def earlier(payload: Path, old: Path) -> None:
    """Build an independently sealed earlier release with a different CLI and bundle version."""
    clone(payload, old)
    contents = old / "Contents"
    properties = contents / "Info.plist"
    info: dict[str, object] = plistlib.loads(properties.read_bytes())
    info.update(CFBundleVersion="1", CFBundleShortVersionString="0.0.1", HandsRelease="0.0.1")
    _ = properties.write_bytes(plistlib.dumps(info))
    metadata = hands_distribution(contents) / "METADATA"
    _ = metadata.write_text(re.sub("^Version: .*$", "Version: 0.0.1", metadata.read_text(), count=1, flags=re.MULTILINE))
    _ = run("/usr/bin/codesign", "--force", "--sign", "-", "--preserve-metadata=entitlements", old)


def verify_installed(app: Path, requirement: str) -> None:
    """[LAW:verifiable-goals] A same-build repair must restore the resources as well as the code identity."""
    _ = run("/usr/bin/codesign", "--verify", "--strict", "--deep", "-R", requirement, app)
    contents = app / "Contents"
    assert os.access(contents / "MacOS/Hands", os.X_OK)
    assert os.access(contents / "Resources/runtime/bin/python3.12", os.X_OK)
    info: dict[str, object] = plistlib.loads((contents / "Info.plist").read_bytes())
    assert Distribution.at(hands_distribution(contents)).version == info["HandsRelease"]


def exercise(package: Path, temp: Path) -> None:
    if os.getuid() == 0:
        raise RuntimeError("Rehearse as an ordinary user.")
    delivery(package, temp)
    _ = run("/usr/sbin/installer", "-showChoicesXML", "-pkg", package, "-target", "/")
    expanded = temp / "expanded"
    _ = run("/usr/sbin/pkgutil", "--expand-full", package, expanded)
    component = expanded / "local.pkg"
    scripts = component / "Scripts"
    system = scripts / "system.sh"
    payload = component / "Payload/Hands.app"
    target = temp / "startup"
    app = target / "Applications/Hands.app"
    app.parent.mkdir(parents=True)
    stage = target / INCOMING.relative_to("/") / "Hands.app"
    home = temp / "developer"
    dev = home / ".hands"
    dev.mkdir(parents=True)
    _ = (dev / "voice").write_text("Original")
    _ = (dev / "history").write_text("Earlier project")
    args = (package, "/Applications", target)
    preflight = (scripts / "preinstall", *args)
    env = {"PATH": "/usr/bin:/bin", "APP": str(app), "STAGE": str(stage), "HOME": str(home)}
    exe = app / "Contents/MacOS/Hands"

    def settings_home() -> Home:
        # [LAW:effects-at-boundaries] Reopen the account as a new command would, including the desktop handoff.
        desktop = application_home(home)
        selected = default_home(environment(env, desktop, app / "Contents/Resources/runtime"))
        assert selected.root == desktop.root
        return selected

    def commit(
        fault: str = "", *, failure: str | None = None, requests: tuple[str, ...] = ("--check-install", "--open-install"),
    ) -> None:
        trace = temp / "requests"
        _ = trace.write_text("")
        result = subprocess.run(
            [scripts / "postinstall", *args], env={**env, "FAULT": fault, "REQUESTS": str(trace)},
            text=True, capture_output=True, timeout=120,
        )
        if failure is None:
            assert result.returncode == 0, result.stderr
            print("Installer accepted the staged app")
        else:
            assert result.returncode != 0, result.stdout
            assert failure in result.stderr, result.stderr
        observed = tuple(trace.read_text().splitlines())
        assert observed == requests, (observed, result.stderr)

    _ = system.write_text("free_kb() { echo 0; }\nconsole_uid() { echo 0; }\njoin_session() { exit 2; }\n")
    assert "Free at least" in refused(*preflight)
    commit(failure="Sign in", requests=())
    _ = system.write_text(SESSION)
    _ = app.write_text("someone else's app")
    assert "backup" in refused(*preflight)
    assert app.read_text() == "someone else's app"
    app.unlink()
    app.symlink_to(payload)
    assert "backup" in refused(*preflight)
    app.unlink()

    old = temp / "earlier.app"
    earlier(payload, old)
    # The original policy must refuse a foreign signature even when the application ID matches.
    clone(old, app)
    assert "backup" in refused(*preflight)
    shutil.rmtree(app)
    # Treat exactly these two ad hoc releases as a publisher. Keep the real policy and swap helper.
    earlier_code, current_code = rehearsal_requirement(old), rehearsal_requirement(payload)
    policy = f"({earlier_code[1:]}) or ({current_code[1:]})"
    post = scripts / "postinstall"
    for script in (scripts / "preinstall", post):
        _ = script.write_text(re.sub("^policy=.*$", "policy=" + shlex.quote(policy), script.read_text(), flags=re.MULTILINE))
    latest = post.read_text()
    previous = re.sub("^build=.*$", "build=1", latest, flags=re.MULTILINE)
    with (dev / "hands.lock").open("w") as lock:
        fcntl.lockf(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _ = run(*preflight)
        clone(old, stage)
        _ = post.write_text(previous)
        commit()
        verify_installed(app, earlier_code)
        set_attention(settings_home(), {"finished": "full"})
        # Child interpreters need their own -B to leave the signed runtime intact.
        holder = run(
            sys.executable, "-IB", "-c",
            "import sys; from hands.daemon.cli import holder; lock = open(sys.argv[1], 'r+'); print(holder(lock.fileno()))",
            dev / "hands.lock",
        )
        assert int(holder) == os.getpid()

    _ = post.write_text(latest)
    # Preflight and commit both recheck a controller or a child which is still using the app.
    info = app / "Contents/Info.plist"
    with info.open("rb") as controller, info.open("rb") as child:
        for stream in (controller, child):
            fcntl.flock(stream, fcntl.LOCK_SH)
        assert "Quit Hands" in refused(*preflight)
        fcntl.flock(controller, fcntl.LOCK_UN)
        assert "Quit Hands" in refused(*preflight)
    assert "compatible Hands.pkg" in refused(scripts / "replace", "check", app, stage, policy, "2")
    with exe.open("rb"):
        assert "Quit Hands" in refused(*preflight)
    _ = run(*preflight)
    clone(payload, stage)
    commit("runtime", failure="unchanged", requests=("--check-install",))
    verify_installed(app, earlier_code)
    commit("open", failure="back in Applications")
    verify_installed(app, earlier_code)
    assert attention(settings_home()).finished == "full"
    # [LAW:behavior-not-structure] The native handoff separately proves exit 75 while setup may still hold its lock.
    commit("busy", failure="Could not confirm Hands has stopped")
    verify_installed(app, current_code)
    verify_installed(stage, earlier_code)
    # The fake has returned. Reset the two copies with the native helper before exercising a damaged stage.
    payload_info: dict[str, object] = plistlib.loads((payload / "Contents/Info.plist").read_bytes())
    data_format = payload_info["HandsDataFormat"]
    assert isinstance(data_format, str)
    _ = run(scripts / "replace", "restore", app, stage, policy, data_format)
    print("Unconfirmed setup left the new app installed and preserved the previous signed recovery copy")
    # A damaged download cannot be committed, while a damaged installed runtime is repairable.
    interpreter = "Contents/Resources/runtime/bin/python3.12"
    (stage / interpreter).unlink()
    commit(failure="missing", requests=())
    verify_installed(app, earlier_code)
    shutil.rmtree(stage)
    clone(payload, stage)
    commit()
    verify_installed(app, current_code)
    (app / interpreter).unlink()
    _ = run(*preflight)
    clone(payload, stage)
    commit()
    verify_installed(app, current_code)
    _ = run(*preflight)
    clone(old, stage)
    _ = post.write_text(previous)
    commit()
    verify_installed(app, earlier_code)
    assert attention(settings_home()).finished == "full"
    shutil.rmtree(app)
    assert (dev / "voice").read_text() == "Original"
    assert (dev / "history").read_text() == "Earlier project"
    assert set(dev.iterdir()) == {dev / "voice", dev / "history", dev / "hands.lock"}
    print("Repaired, rolled back and removed the app. Development survived. No system install was attempted.")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="hands-pkg-") as temporary:
        exercise(Path(sys.argv[1]).resolve(strict=True), Path(temporary))
