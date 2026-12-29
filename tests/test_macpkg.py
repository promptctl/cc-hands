"""Only an identified, accepted submission and the exact retrieved bytes can advance."""

import plistlib
import tarfile
from pathlib import Path

import pytest
from candidate import Build, check_sources, digest, release_ancestry, release_version, verified_release
from macapp import binaries
from macpkg import Developer, accepted, check_permissions, require_digest, runtime_permissions


@pytest.mark.parametrize("status", ["Invalid", "In Progress", "Rejected", "Unknown"])
def test_a_finished_notary_process_is_not_enough_for_acceptance(status: str) -> None:
    with pytest.raises(ValueError, match="not accept"):
        _ = accepted(plistlib.dumps({"id": "submission", "status": status}))


def test_the_accepted_submission_can_be_identified_in_the_release_record() -> None:
    with pytest.raises(ValueError, match="not accept"):
        _ = accepted(plistlib.dumps({"status": "Accepted"}))
    assert accepted(plistlib.dumps({"status": "Accepted", "id": "submission"})) == "submission"


def test_only_the_launcher_can_record_audio_and_send_apple_events() -> None:
    app = Path("Example.app")
    speech = "com.apple.security.cs.allow-unsigned-executable-memory"
    audio = "com.apple.security.device.audio-input"
    automation = "com.apple.security.automation.apple-events"
    assert runtime_permissions(app, distribution=True) == {
        app: {audio: True, automation: True, speech: True},
        app / "Contents/Resources/runtime/bin/python3.12": {speech: True},
    }
    assert runtime_permissions(app, distribution=False) == {app: {audio: True, automation: True}}


def test_packaged_automation_requires_a_usage_description(tmp_path: Path) -> None:
    contents = tmp_path / "Hands.app" / "Contents"
    contents.mkdir(parents=True)
    _ = (contents / "Info.plist").write_bytes(plistlib.dumps({"CFBundleName": "Hands"}))
    with pytest.raises(ValueError, match="Apple Events usage description"):
        check_permissions(contents.parent, distribution=True)


def test_a_different_download_with_the_same_name_is_rejected(tmp_path: Path) -> None:
    package = tmp_path / "Hands.pkg"
    _ = package.write_bytes(b"candidate")
    expected = digest(package)
    require_digest(package, expected)
    _ = package.write_bytes(b"another package")
    with pytest.raises(ValueError, match="differs"):
        require_digest(package, expected)


@pytest.mark.parametrize(("team", "publisher"), [("", "Example"), ("ABCDE12345", "  "), ("* or true", "Example")])
def test_a_release_needs_a_specific_signing_identity(team: str, publisher: str) -> None:
    with pytest.raises(ValueError, match="Developer ID"):
        _ = Developer(team, publisher)


def test_an_unverified_revision_cannot_supply_the_wheel_or_signing_job() -> None:
    revision = "a" * 40
    assert verified_release("v1.2.3", revision, revision) == "1.2.3"
    for other in ("", "b" * 40):
        with pytest.raises(ValueError, match="successful"):
            _ = verified_release("v1.2.3", revision, other)
    for invalid in ("1.2.3", "v01.2.3", "v1.2.3-rc1", "v1.2.3\nv2.0.0"):
        with pytest.raises(ValueError, match=r"vX\.Y\.Z"):
            _ = release_version(invalid)


def test_the_wheel_gate_checks_the_selected_branch_ancestry() -> None:
    master = "a" * 40
    assert release_ancestry("master", master) == master
    assert release_ancestry("release/0.2", master) == "refs/remotes/origin/release/0.2"
    with pytest.raises(ValueError, match="Unsupported release source branch"):
        _ = release_ancestry("private-preview", master)


def test_retrieved_cli_and_native_app_must_agree_with_what_was_tested() -> None:
    expected = Build("1.2.3", "a" * 40, "400")
    info = {
        "CFBundleIdentifier": "com.promptctl.hands",
        "HandsRelease": expected.version,
        "HandsRevision": expected.revision,
        "CFBundleVersion": expected.number,
        "CFBundleShortVersionString": expected.version,
        "LSMinimumSystemVersion": "15.2",
    }
    cli = "hands 1.2.3"
    assert expected.check(info, expected.version, cli) == "15.2"
    for key in ("HandsRevision", "CFBundleVersion", "HandsRelease", "CFBundleShortVersionString"):
        with pytest.raises(ValueError, match="release"):
            _ = expected.check({**info, key: "other"}, expected.version, cli)
    for wheel, output in (("0.1", cli), (expected.version, "hands 0.1")):
        with pytest.raises(ValueError, match="release"):
            _ = expected.check(info, wheel, output)


def test_the_source_companion_must_match_the_sealed_downloads_and_notices(tmp_path: Path) -> None:
    notices = tmp_path / "Notices"
    notices.mkdir()
    source = tmp_path / "input.tar"
    _ = source.write_bytes(b"original source")
    _ = (notices / "sources.txt").write_text(f"{digest(source)}  https://example.test/input.tar\n")
    companion = tmp_path / "release.tar"

    def pack() -> None:
        with tarfile.open(companion, "w") as archive:
            archive.add(notices, "sources/Notices")
            archive.add(source, "sources/build/downloads/input.tar")

    pack()
    check_sources(companion, notices)
    _ = source.write_bytes(b"later revision")
    pack()
    with pytest.raises(ValueError, match="Source archive"):
        check_sources(companion, notices)
    _ = (notices / "sources.txt").write_text("other sources")
    with pytest.raises(ValueError, match="Notice differs"):
        check_sources(companion, notices)


def test_source_transfer_ignores_appledouble_metadata_and_checks_both_manifest_formats(tmp_path: Path) -> None:
    notices = tmp_path / "Notices"
    notices.mkdir()
    bottle = tmp_path / "gcc-16-arm64_sequoia.tar.gz"
    lock = tmp_path / "inputs.lock"
    _ = bottle.write_bytes(b"compiler")
    _ = lock.write_bytes(b"locked")
    _ = (notices / "sources.txt").write_text(
        f"{digest(bottle)}  https://ghcr.io/v2/example\n{digest(lock)} inputs.lock\n"
    )
    companion = tmp_path / "release.tar"

    def check() -> None:
        with tarfile.open(companion, "w") as archive:
            archive.add(notices, "sources/Notices")
            archive.add(lock, "sources/build/downloads/._" + bottle.name)
            archive.add(bottle, "sources/build/downloads/" + bottle.name)
            archive.add(lock, "sources/inputs.lock")
        check_sources(companion, notices)

    check()
    _ = lock.write_bytes(b"changed")
    with pytest.raises(ValueError, match=r"inputs\.lock"):
        check()
    _ = bottle.write_bytes(b"changed")
    with pytest.raises(ValueError, match="gcc-16"):
        check()


def test_a_mac_needs_both_release_identities_for_the_same_publisher() -> None:
    developer = Developer("ABCDE12345", "Hands Example")
    application = '1) hash "Developer ID Application: Hands Example (ABCDE12345)"'
    installer = '2) hash "Developer ID Installer: Hands Example (ABCDE12345)"'
    developer.require_identities(application + "\n" + installer)
    for unavailable in (application, installer, application + "\n" + installer.replace("Hands", "Another")):
        with pytest.raises(ValueError, match="identity unavailable"):
            developer.require_identities(unavailable)


def test_inventory_follows_a_temporary_directory_alias_and_counts_the_actual_image_once(tmp_path: Path) -> None:
    payload = tmp_path / "volume"
    payload.mkdir()
    alias = tmp_path / "temporary"
    alias.symlink_to(payload, target_is_directory=True)
    image = payload / "codec.1.dylib"
    _ = image.write_bytes(bytes.fromhex("cffaedfe"))
    (payload / "codec.dylib").symlink_to(image.name)
    assert [path.relative_to(alias) for path in binaries(alias)] == [Path(image.name)]
    (payload / "another").symlink_to(tmp_path)
    with pytest.raises(ValueError, match="External link"):
        _ = list(binaries(alias))
