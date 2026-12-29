"""Verify the Hands distribution, publish its checked draft, or check the public downloads."""

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import BinaryIO, cast
from urllib.parse import quote
from urllib.request import urlopen

from candidate import Build, digest, release_version
from macpkg import Developer, inspect_package


def gh(*args: str) -> str:
    return subprocess.check_output(["gh", *args], text=True).strip()


def recorded_hashes(record: Path) -> dict[str, str]:
    return {name: sha for sha, name in (line.split() for line in record.read_text().splitlines())}


def verify_download(directory: Path, record: Path, build: Build, developer: Developer) -> set[str]:
    """Use the signing Mac's independent record even when the server supplies its own checksums."""
    if record.read_bytes() != (directory / "SHA256SUMS").read_bytes():
        raise ValueError("GitHub's checksums differ from the signing record.")
    hashes = recorded_hashes(record)
    names = {file.name for file in directory.iterdir()} - {"SHA256SUMS", ".DS_Store"}
    if names != hashes.keys():
        differences = ", ".join(sorted(names ^ hashes.keys()))
        raise ValueError(f"Missing or unexpected release files against the signing record: {differences}")
    for name, sha in hashes.items():
        if digest(directory / name) != sha:
            raise ValueError(f"Downloaded {name} differs from the signing record.")

    # [LAW:single-enforcer] Use the same Apple checks and source inventory as macpkg.py verify.
    wheel, = directory.glob("*macosx*arm64.whl")
    with tempfile.TemporaryDirectory() as scratch:
        report = inspect_package(
            directory / "Hands.pkg", hashes["Hands.pkg"], Path(scratch) / "expanded", build,
            wheel, directory / "Hands-sources.tar", developer,
        )
    if json.loads((directory / "Hands.json").read_text()) != report:
        raise ValueError("The signed package differs from the downloaded build report.")
    return set(hashes)


def require_distribution(files: set[str], version: str) -> None:
    # A six-file Mac preview can be installed before the two Linux wheels are ready.
    for architecture in ("aarch64", "x86_64"):
        if f"hands-{version}-py3-none-linux_{architecture}.whl" not in files:
            raise ValueError(f"Missing Linux {architecture} wheel.")
    if "constraints.txt" not in files:
        raise ValueError("Missing constraints.txt.")


def verify_public(build: Build, developer: Developer, record: Path, directory: Path) -> None:
    files = recorded_hashes(record)
    require_distribution(set(files), build.version)
    # [LAW:one-source-of-truth] The signing record names each file expected over the signed-out path.
    base = f"https://github.com/promptctl/cc-hands/releases/download/v{build.version}"
    for name in ("SHA256SUMS", *files):
        response = cast(BinaryIO, urlopen(f"{base}/{quote(name, safe='')}", timeout=60))
        with response, (directory / name).open("wb") as file:
            shutil.copyfileobj(response, file)
    _ = verify_download(directory, record, build, developer)
    print(f"Verified public Hands {build.version} ({build.number}) for {build.revision}: {base}/Hands.pkg", flush=True)


def transfer(
    build: Build, developer: Developer, record: Path, directory: Path, *, publish_id: int | None = None,
) -> None:
    tag = "v" + build.version
    # GitHub can return a branch in targetCommitish for an existing tag. The package carries the commit.
    draft: dict[str, object] = json.loads(gh("release", "view", tag, "--json", "databaseId,isDraft,tagName,url"))
    if not draft["isDraft"] or draft["tagName"] != tag:
        raise ValueError(f"Expected an unpublished draft for {tag}.")
    if publish_id is not None and draft["databaseId"] != publish_id:
        raise ValueError("The GitHub draft ID differs from the validated draft.")
    print(f"Draft {draft['databaseId']}  {draft['url']}", flush=True)
    _ = gh("release", "download", tag, "--dir", str(directory))
    files = verify_download(directory, record, build, developer)
    print(f"Verified Hands {build.version} ({build.number}) for {build.revision}", flush=True)
    if publish_id is None:
        return

    require_distribution(files, build.version)
    # [LAW:no-ambient-temporal-coupling] Address the accepted draft itself, even if its tag is reused.
    published: dict[str, object] = json.loads(gh(
        "api", "--method", "PATCH", f"repos/{{owner}}/{{repo}}/releases/{publish_id}",
        "-F", "draft=false", "-f", "make_latest=true",
    ))
    if published["draft"] or published["id"] != publish_id or published["tag_name"] != tag:
        raise ValueError(f"GitHub did not confirm publication of release {publish_id}.")
    print(f"Published {published['html_url']}")


class Arguments(argparse.Namespace):
    revision: str
    number: str
    record: Path
    publish: int | None
    verify: Path | None
    public: bool


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    _ = parser.add_argument("revision")
    _ = parser.add_argument("number")
    _ = parser.add_argument("record", type=Path)
    operation = parser.add_mutually_exclusive_group()
    _ = operation.add_argument("--publish", type=int, metavar="DRAFT_ID")
    _ = operation.add_argument("--verify", type=Path, metavar="DIRECTORY")
    _ = operation.add_argument("--public", action="store_true")
    args = parser.parse_args(namespace=Arguments())
    target = Build(release_version(os.environ["TAG"]), args.revision, args.number)
    signer = Developer(os.environ["TEAM"], os.environ["PUBLISHER"])
    if args.verify is not None:
        _ = verify_download(args.verify, args.record, target, signer)
        print(f"Verified {args.verify / 'Hands.pkg'}")
        raise SystemExit(0)
    with tempfile.TemporaryDirectory() as staging:
        destination = Path(staging)
        if args.public:
            verify_public(target, signer, args.record, destination)
            raise SystemExit(0)
        transfer(target, signer, args.record, destination, publish_id=args.publish)
        if args.publish is None:
            # A ticket worktree goes away. The installer and signing record need to outlive it.
            downloads = Path.home() / "Downloads"
            downloads.mkdir(exist_ok=True)
            folder = Path(tempfile.mkdtemp(prefix=f"Hands-{target.version}-", dir=downloads))
            _ = shutil.copyfile(args.record, folder / "SHA256SUMS")
            _ = shutil.move(destination / "Hands.json", folder)
            _ = shutil.move(destination / "Hands.pkg", folder)
            print(f"Installer: {folder / 'Hands.pkg'}")
