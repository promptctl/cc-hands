"""Build a local rehearsal or sign, notarize and check a Hands distribution on a release Mac."""

import argparse
import json
import plistlib
import re
import shlex
import shutil
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

from candidate import Build, digest, inspect, release_version
from macapp import APP_ID, binaries

PACKAGE_ID = APP_ID + ".staging"
SUPPORT = Path("/Library/Application Support") / APP_ID
INCOMING = SUPPORT / "Incoming.noindex"
INSTALL = Path("/Applications/Hands.app")


def run(*args: str | Path) -> bytes:
    """[LAW:effects-at-boundaries] Fail on the first unsuccessful Apple tool."""
    return subprocess.check_output(args)


def runtime_permissions(app: Path, *, distribution: bool) -> dict[Path, dict[str, bool]]:
    """[LAW:one-source-of-truth] Only the launcher and the speech subprocess host Python.
    LLVM uses mprotect for generated code. The MAP_JIT entitlement alone leaves macOS
    killing Numba at import. The launcher also records audio and reads the front tab.
    """
    grants: dict[str, bool] = plistlib.loads(
        (Path(__file__).resolve().parents[1] / "mac-app/Hands.entitlements").read_bytes()
    )
    if not distribution:
        return {app: grants}
    speech = {"com.apple.security.cs.allow-unsigned-executable-memory": True}
    return {app: grants | speech, app / "Contents/Resources/runtime/bin/python3.12": speech}


def check_permissions(app: Path, *, distribution: bool) -> None:
    info: dict[str, object] = plistlib.loads((app / "Contents/Info.plist").read_bytes())
    purpose = info.get("NSAppleEventsUsageDescription")
    if not isinstance(purpose, str) or not purpose.strip():
        raise ValueError("Hands.app needs an Apple Events usage description for terminal access.")
    for host, expected in runtime_permissions(app, distribution=distribution).items():
        signed = run("/usr/bin/codesign", "-d", "--entitlements", "-", "--xml", host)
        if plistlib.loads(signed) != expected:
            raise ValueError(f"Unexpected runtime entitlements on {host.name}.")


@dataclass(frozen=True)
class Developer:
    team: str
    publisher: str

    def __post_init__(self) -> None:
        if not re.fullmatch("[A-Z0-9]{10}", self.team) or not self.publisher.strip():
            raise ValueError("Supply a Developer ID publisher and ten-character Apple team identifier.")

    def identity(self, kind: str) -> str:
        return f"Developer ID {kind}: {self.publisher} ({self.team})"

    def require_identities(self, keychain: str) -> None:
        identities = set(re.findall(r'"([^"]+)"', keychain))
        for kind in ("Application", "Installer"):
            if self.identity(kind) not in identities:
                raise ValueError(f"Developer ID {kind} identity unavailable on the release Mac.")

    @property
    def requirement(self) -> str:
        return f'=identifier "{APP_ID}" and {self.publisher_rule}'

    @property
    def publisher_rule(self) -> str:
        return (
            f'anchor apple generic and certificate leaf[subject.OU] = "{self.team}" '
            "and certificate leaf[field.1.2.840.113635.100.6.1.13] exists"
        )

    def sign(self, app: Path) -> None:
        # [LAW:single-enforcer] Resources include Python extension modules. Sign each image before sealing its parent.
        def sign_code(path: Path, *options: str | Path) -> None:
            _ = run(
                "/usr/bin/codesign",
                "--force",
                "--options",
                "runtime",
                "--timestamp",
                "--sign",
                self.identity("Application"),
                *options,
                path,
            )

        hosts = runtime_permissions(app, distribution=True)
        for image in binaries(app):
            if image != app / "Contents/MacOS/Hands" and image not in hosts:
                sign_code(image)
        with tempfile.TemporaryDirectory() as directory:
            policy = Path(directory) / "entitlements.plist"
            # The application seals the signed interpreter and every extension.
            for host in sorted(hosts, key=lambda path: path == app):
                _ = policy.write_bytes(plistlib.dumps(hosts[host]))
                sign_code(host, "--entitlements", policy)
        _ = run("/usr/bin/codesign", "--verify", "--deep", "--strict", "-R", self.requirement, app)

    def verify(self, package: Path, expected: str) -> None:
        """Check a stapled candidate, including a copy retrieved through the download path."""
        require_digest(package, expected)
        signature = run("/usr/sbin/pkgutil", "--check-signature", package).decode()
        if not any(line.strip() == "1. " + self.identity("Installer") for line in signature.splitlines()):
            raise ValueError("The package is not signed by the expected Developer ID Installer.")
        _ = run("/usr/bin/xcrun", "stapler", "validate", package)
        _ = run("/usr/sbin/spctl", "--assess", "--type", "install", "--verbose=2", package)


def require_digest(package: Path, expected: str) -> None:
    if digest(package) != expected:
        raise ValueError("This download differs from the verified package. Download Hands.pkg again.")


def accepted(receipt: bytes) -> str:
    match plistlib.loads(receipt):
        case {"status": "Accepted", "id": str(reference)} if reference:
            return reference
        case _:
            raise ValueError("Apple did not accept the submitted installer. Check the notarization log.")


def installation_scripts(
    folder: Path, requirement: str, size_kb: int, version: str, data_format: str, developer: Developer | None,
) -> None:
    folder.mkdir()
    helper = folder / "replace"
    _ = run(
        "/usr/bin/clang", "-arch", "arm64", "-mmacosx-version-min=15.2", "-fobjc-arc",
        "-framework", "Foundation", "-framework", "Security", "-o", helper,
        Path(__file__).resolve().parents[1] / "mac-app/replace.m",
    )
    if developer:
        _ = run(
            "/usr/bin/codesign", "--force", "--options", "runtime", "--timestamp", "--sign",
            developer.identity("Application"), helper,
        )
    _ = shutil.copyfile(Path(__file__).resolve().parents[1] / "mac-app/install-policy.sh", folder / "policy.sh")
    _ = (folder / "system.sh").write_text("""console_uid() { /usr/bin/stat -f %u /dev/console; }
join_session() { /bin/launchctl "$@"; }
free_kb() { /bin/df -k "$1" | /usr/bin/awk 'END {print $4}'; }
""")
    start = """#!/bin/sh
set -eu
scripts=$(/usr/bin/dirname "$0")
. "$scripts/system.sh"
. "$scripts/policy.sh"
"""
    start += f"""app="${{3%/}}{INSTALL}"
incoming="${{3%/}}{INCOMING / 'Hands.app'}"
policy={shlex.quote(requirement.removeprefix('='))}
format={shlex.quote(data_format)}
build={shlex.quote(version)}
"""
    before = f'check_destination "$(free_kb "$3")" {size_kb}\n'
    after = 'install_release "$(console_uid)"\n'
    for name, script in [("preinstall", before), ("postinstall", after)]:
        path = folder / name
        _ = path.write_text(start + script)
        path.chmod(0o755)


def distribution(stage: Path, minimum: str, size_kb: int) -> Path:
    resources = stage / "resources"
    resources.mkdir()
    _ = (resources / "welcome.html").write_text(f"""<!DOCTYPE html><html lang="en"><meta charset="utf-8">
<style>body{{font:14px -apple-system;line-height:1.4}}h2{{font-size:19px}}</style>
<h2>Install Hands on this Mac</h2>
<p>Hands needs Apple silicon, macOS {minimum} or later and about {(size_kb + 1023) // 1024:,} MB for the app.
Allow space for speech models during setup.</p>
<p>Installer will ask for permission to add Hands to Applications. If you cancel, reopen Hands.pkg when you’re ready.
If space is low, free space on your startup disk and try again.</p>
<p>Updating or repairing? Finish your draft and any call first. Choose <b>Quit Hands</b> from the hand menu.
Quitting clears unsent drafts. Leave your project terminals open. Settings, sign-in and history stay in your home folder.</p>
<p>Move an unrelated app named Hands out of Applications first. Use a compatible earlier package to go back.
Installer leaves the current app in place if the data formats differ.</p>
<p>After installation, Hands opens to set up Claude Code, local speech and access to the microphone and talk key.</p></html>""")
    _ = (resources / "finish.html").write_text("""<!DOCTYPE html><html lang="en"><meta charset="utf-8">
<style>body{font:14px -apple-system;line-height:1.4}</style><h2>Continue in Hands</h2>
<p>If setup didn’t open, open <b>Hands</b> in Applications. Return there any time to resume setup.</p>
<p>Stay online for sign-in and speech downloads. When you see ✋ in the menu bar, you can close Installer.</p></html>""")
    path = stage / "Distribution"
    _ = path.write_text(f"""<?xml version="1.0" encoding="utf-8"?>
<installer-gui-script minSpecVersion="2">
  <title>Hands</title>
  <options customize="never" hostArchitectures="arm64" rootVolumeOnly="true" require-scripts="false"/>
  <domains enable_localSystem="true" enable_currentUserHome="false" enable_anywhere="false"/>
  <volume-check script="true"><allowed-os-versions><os-version min="{minimum}"/></allowed-os-versions></volume-check>
  <welcome file="welcome.html" mime-type="text/html"/>
  <conclusion file="finish.html" mime-type="text/html"/>
  <choices-outline><line choice="local"/></choices-outline>
  <choice id="local" title="Hands" visible="false"><pkg-ref id="{PACKAGE_ID}"/></choice>
  <pkg-ref id="{PACKAGE_ID}">#local.pkg</pkg-ref>
</installer-gui-script>
""")
    return path


def rehearsal_requirement(app: Path) -> str:
    """An ad hoc build can only replace its own exact build during a rehearsal."""
    description = subprocess.run(["/usr/bin/codesign", "-dvvv", app], capture_output=True, check=True, text=True)
    match = re.search(r"^CDHash=([a-f0-9]{40})$", description.stderr, re.MULTILINE)
    if not match:
        raise ValueError("Missing local code identity.")
    return f'=identifier "{APP_ID}" and cdhash H"{match[1]}"'


def build(source: Path, stage: Path, developer: Developer | None) -> Path:
    """Stage an app copy. Signing, a failed build and a retry leave the input intact."""
    payload = stage / "payload"
    payload.mkdir()
    app = payload / "Hands.app"
    _ = run("/usr/bin/ditto", source, app)
    # Never replace a damaged application’s signature with a distribution signature.
    _ = run("/usr/bin/codesign", "--verify", "--strict", "--deep", app)
    match plistlib.loads((app / "Contents/Info.plist").read_bytes()):
        case {
            "CFBundleIdentifier": bundle_id,
            "CFBundleVersion": str(version),
            "LSMinimumSystemVersion": str(minimum),
            "HandsDataFormat": str(data_format),
        } if bundle_id == APP_ID:
            pass
        case _:
            raise ValueError("Expected a versioned local Hands app.")
    if not version.isdecimal() or not re.fullmatch(r"\d+\.\d+(\.\d+)?", minimum):
        raise ValueError("Invalid build or minimum system version.")
    signing: list[str] = []
    if developer is not None:
        developer.sign(app)
        requirement = developer.requirement
        signing = ["--sign", developer.identity("Installer"), "--timestamp"]
    else:
        requirement = rehearsal_requirement(app)
    check_permissions(app, distribution=developer is not None)
    # [LAW:one-source-of-truth] Installer also accounts for the actual payload and staging overhead.
    size_kb = int(run("/usr/bin/du", "-sk", app).split()[0])
    scripts = stage / "scripts"
    installation_scripts(scripts, requirement, size_kb, version, data_format, developer)
    components = stage / "components.plist"
    _ = components.write_bytes(
        plistlib.dumps(
            [
                {
                    "RootRelativeBundlePath": app.name,
                    "BundleIsRelocatable": False,
                    "BundleHasStrictIdentifier": True,
                    "BundleIsVersionChecked": False,
                    "BundleOverwriteAction": "upgrade",
                }
            ]
        )
    )
    _ = run(
        "/usr/bin/pkgbuild",
        "--root",
        payload,
        "--component-plist",
        components,
        "--scripts",
        scripts,
        "--install-location",
        INCOMING,
        "--identifier",
        PACKAGE_ID,
        "--version",
        version,
        "--ownership",
        "recommended",
        stage / "local.pkg",
    )
    product = stage / "Hands.pkg"
    _ = run(
        "/usr/bin/productbuild",
        "--distribution",
        distribution(stage, minimum, size_kb),
        "--package-path",
        stage,
        "--resources",
        stage / "resources",
        *signing,
        product,
    )
    return product


def release(source: Path, stage: Path, developer: Developer, profile: str) -> Path:
    package = build(source, stage, developer)
    result = run(
        "/usr/bin/xcrun",
        "notarytool",
        "submit",
        package,
        "--keychain-profile",
        profile,
        "--wait",
        "--output-format",
        "plist",
    )
    print("Accepted notarization", accepted(result))
    _ = run("/usr/bin/xcrun", "stapler", "staple", package)
    developer.verify(package, digest(package))
    return package


def inspect_package(
    package: Path, expected: str, expanded: Path, build_id: Build, wheel: Path, sources: Path,
    developer: Developer | None,
) -> dict[str, object]:
    if developer:
        developer.verify(package, expected)
    else:
        require_digest(package, expected)
    _ = run("/usr/sbin/pkgutil", "--expand-full", package, expanded)
    component = expanded / "local.pkg"
    app = component / "Payload/Hands.app"
    rule = ["-R", developer.requirement] if developer else []
    _ = run("/usr/bin/codesign", "--verify", "--deep", "--strict", *rule, app)
    check_permissions(app, distribution=developer is not None)

    def verify(image: Path) -> None:
        if developer:
            _ = run("/usr/bin/codesign", "--verify", "--strict", "-R", "=" + developer.publisher_rule, image)

    verify(component / "Scripts/replace")
    details = inspect(app, build_id, wheel, sources, verify)
    return {
        "sha256": expected, **asdict(build_id), **details,
        "signer": developer.identity("Application") if developer else "local rehearsal",
    }


class Arguments(argparse.Namespace):
    operation: str
    app: Path
    package: Path
    team: str
    publisher: str
    notary_profile: str
    sha256: str
    revision: str
    version: str
    number: str
    wheel: Path
    sources: Path
    expanded: Path
    report: Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="operation", required=True)
    local = commands.add_parser("rehearse")
    local_check = commands.add_parser("inspect-rehearsal")
    trusted = commands.add_parser("release")
    verify = commands.add_parser("verify")
    for command in (local, trusted):
        _ = command.add_argument("app", type=Path)
    for command in (trusted, verify):
        _ = command.add_argument("--team", required=True)
        _ = command.add_argument("--publisher", required=True)
    _ = trusted.add_argument("--notary-profile", required=True)
    for check in (verify, local_check):
        _ = check.add_argument("package", type=Path)
        _ = check.add_argument("--sha256", required=True)
        for path in ("expanded", "report"):
            _ = check.add_argument("--" + path, type=Path, required=True)
    for check in (trusted, verify, local_check):
        for field in ("version", "number", "revision"):
            _ = check.add_argument("--" + field, required=True)
        for path in ("wheel", "sources"):
            _ = check.add_argument("--" + path, type=Path, required=True)
    args = parser.parse_args(namespace=Arguments())
    developer = None
    if args.operation in ("release", "verify"):
        _ = release_version("v" + args.version)
        developer = Developer(args.team, args.publisher)
    if args.operation in ("verify", "inspect-rehearsal"):
        report = inspect_package(
            args.package, args.sha256, args.expanded, Build(args.version, args.revision, args.number),
            args.wheel, args.sources, developer,
        )
        _ = args.report.write_text(json.dumps(report, sort_keys=True, indent=2) + "\n")
        print(args.operation, args.version, args.sha256, report["signer"])
        return
    destination = Path("dist/candidate" if args.operation == "release" else "build/rehearsal").resolve()
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination) as folder:
        if developer:
            developer.require_identities(run("/usr/bin/security", "find-identity", "-v").decode())
            expected = Build(args.version, args.revision, args.number)
            _ = inspect(args.app.resolve(), expected, args.wheel, args.sources, lambda _: None)
            product = release(args.app, Path(folder), developer, args.notary_profile)
        else:
            product = build(args.app, Path(folder), None)
        ready = product.replace(destination / product.name)
        print(f"{args.operation} {digest(ready)}  {ready}")


if __name__ == "__main__":
    main()
