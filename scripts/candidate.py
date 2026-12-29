"""Identity carried from the tested wheel to a downloaded Hands installer."""

import argparse
import hashlib
import os
import plistlib
import re
import subprocess
import tarfile
import tempfile
import zipfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

from macapp import APP_ID, binaries


def digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def release_version(tag: str) -> str:
    number = r"(?:0|[1-9][0-9]*)"
    if not re.fullmatch(rf"v{number}\.{number}\.{number}", tag):
        raise ValueError("Name the release vX.Y.Z.")
    return tag[1:]


def verified_release(tag: str, revision: str, tested: str) -> str:
    if not re.fullmatch("[0-9a-f]{40}", revision) or tested != revision:
        raise ValueError("Require a successful source-branch push test for the tagged revision.")
    return release_version(tag)


def release_ancestry(branch: str, dispatch_revision: str | None) -> str | None:
    """The branch tip the workflow saw. Local signing uses the exact push result."""
    if branch not in {"master", "release/0.2"}:
        raise ValueError(f"Unsupported release source branch {branch!r}.")
    if dispatch_revision is None or branch == "master":
        return dispatch_revision
    return f"refs/remotes/origin/{branch}"


def verified_push(tag: str, revision: str, branch: str, dispatch_revision: str | None) -> str:
    ancestry = release_ancestry(branch, dispatch_revision)
    if ancestry is not None:
        _ = subprocess.run(["git", "merge-base", "--is-ancestor", revision, ancestry], check=True)
    tested = subprocess.check_output(
        [
            "gh", "run", "list", "--workflow", "test.yml", "--event", "push", "--branch", branch,
            "--commit", revision, "--status", "success", "--limit", "1", "--json", "headSha",
            "--jq", ".[0].headSha // empty",
        ],
        text=True,
    ).strip()
    return verified_release(tag, revision, tested)


@dataclass(frozen=True)
class Build:
    version: str
    revision: str
    number: str

    def check(self, info: Mapping[str, object], wheel_version: str, cli: str) -> str:
        match info:
            case {
                "CFBundleIdentifier": bundle, "HandsRelease": version, "HandsRevision": revision,
                "CFBundleVersion": build, "CFBundleShortVersionString": short, "LSMinimumSystemVersion": str(floor),
            } if (
                bundle == APP_ID and version == self.version == wheel_version and revision == self.revision
                and build == self.number and short == self.version.split(".dev")[0] and cli == f"hands {self.version}"
            ):
                return floor
            case _:
                raise ValueError("The application, CLI, wheel or revision does not match the requested release.")


def wheel_version(wheel: Path) -> str:
    with zipfile.ZipFile(wheel) as archive:
        metadata, = [entry for entry in archive.namelist() if entry.endswith(".dist-info/METADATA")]
        fields = archive.read(metadata).decode().split("\n\n", 1)[0].splitlines()
    if "Name: hands" not in fields:
        raise ValueError("Expected a Hands wheel.")
    version, = [field.removeprefix("Version: ") for field in fields if field.startswith("Version: ")]
    return version


def member_digest(archive: tarfile.TarFile, name: str) -> str:
    stream = archive.extractfile("sources/" + name)
    if stream is None:
        raise ValueError(f"No source bytes for {name}")
    result = hashlib.sha256()
    with stream:
        while block := stream.read(1024 * 1024):
            result.update(block)
    return result.hexdigest()


def check_sources(companion: Path, notices: Path) -> None:
    """Match the downloaded archives to the inputs recorded inside the sealed application."""
    with tarfile.open(companion) as archive:
        for item in notices.rglob("*"):
            if item.is_file():
                path = item.relative_to(notices)
                if member_digest(archive, f"Notices/{path}") != digest(item):
                    raise ValueError(f"Notice differs from the installed app: {path}")
        for line in (notices / "sources.txt").read_text().splitlines():
            match = re.fullmatch(r"([0-9a-f]{64}) +(.+)", line)
            if not match:
                continue
            expected, origin = match.groups()
            if origin.startswith("https://ghcr.io/"):
                bottle, = [name for name in archive.getnames() if re.fullmatch(
                    r"sources/build/downloads/gcc-[^/]+-arm64_sequoia\.tar\.gz", name
                )]
                name = bottle.removeprefix("sources/")
            elif origin.startswith("https://"):
                name = "build/downloads/" + origin.rsplit("/", 1)[-1]
            else:
                name = origin
            if member_digest(archive, name) != expected:
                raise ValueError(f"Source archive differs from the installed record: {name}")


def inspect(
    app: Path, expected: Build, wheel: Path, companion: Path, verify: Callable[[Path], None],
) -> dict[str, object]:
    contents = app / "Contents"
    resources = contents / "Resources"
    notices = resources / "Notices"
    if digest(wheel) != (notices / "wheel.sha256").read_text().strip():
        raise ValueError("The Mac wheel is not the one used for this application.")
    info: dict[str, object] = plistlib.loads((contents / "Info.plist").read_bytes())
    with tempfile.TemporaryDirectory() as home:
        cli = subprocess.check_output(
            [resources / "runtime/bin/hands", "--version"], text=True, timeout=60,
            env={"HOME": home, "CFFIXED_USER_HOME": home, "PATH": "/usr/bin:/bin"},
        ).strip()
    floor = expected.check(info, wheel_version(wheel), cli)
    check_sources(companion, notices)
    # [LAW:verifiable-goals] Signing changes image hashes. Match the set and verify the final images.
    inventory = (notices / "native.tsv").read_text().splitlines()[1:]
    recorded = {line.split("\t")[3] for line in inventory}
    images: dict[str, str] = {}
    for image in binaries(app):
        verify(image)
        images[os.fspath(image.relative_to(app))] = digest(image)
    if not images or recorded != images.keys():
        raise ValueError("The downloaded native images differ from the build inventory.")
    return {
        "minimum_macos": floor, "data_format": info["HandsDataFormat"], "images": images,
        "wheel": digest(wheel), "sources": digest(companion),
    }


class Options(argparse.Namespace):
    tag: str
    revision: str
    branch: str
    dispatch_revision: str | None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Verify the exact GitHub push check for a release.")
    _ = parser.add_argument("tag")
    _ = parser.add_argument("revision")
    _ = parser.add_argument("branch")
    _ = parser.add_argument("--dispatch-revision")
    args = Options()
    _ = parser.parse_args(namespace=args)
    print(verified_push(args.tag, args.revision, args.branch, args.dispatch_revision))
