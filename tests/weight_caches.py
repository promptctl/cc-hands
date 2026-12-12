"""CI's cache of each group of the weights hands loads from the hub (src/hands/voice/hub.py): the key it is saved and restored
under, a digest of the group's pins and of the libraries that fetch them, and its paths, the group's repositories in the hub's
cache. outside.yml's `weights` jobs
fill the caches and its test jobs restore them (.github/actions/weights), each reading this with nothing installed:

    python3 -I tests/weight_caches.py github-output >> "$GITHUB_OUTPUT"
"""

import hashlib
import sys
import tomllib
from pathlib import Path
from typing import cast

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
# [LAW:one-source-of-truth] the pins, read from the tree by a run with nothing installed
from hands.voice import hub

# [LAW:one-source-of-truth] exception: where huggingface_hub keeps its cache when nothing in the environment moves it, as CI's
# runners leave it, and below in `directory` the folder it gives a model's repository there. Copied, since CI reads this module
# with huggingface_hub not installed; tests/test_weight_caches.py holds both to huggingface_hub's own.
CACHE = "~/.cache/huggingface/hub"
# [LAW:one-source-of-truth] exception: the libraries whose code chooses what of a repository a group's fetch writes into the hub's
# cache, as the voice modules fetch through them: mlx-audio's get_model_path takes the files its patterns match, and
# huggingface_hub fetches and lays them out. Named here, since CI reads this with neither installed. A key carries the version
# uv.lock pins of each, so a release that fetches other files is a new key, not a cache each test job makes up the rest of.
FETCHERS = ("huggingface-hub", "mlx-audio")
LOCK = Path(__file__).resolve().parent.parent / "uv.lock"


def directory(pin: hub.Pin) -> str:
    """Where the hub's cache keeps a pin's repository: its own blobs and the snapshots linking into them, so a repository's
    directory is cached and restored whole, apart from every other's."""
    return "models--" + pin.repo.replace("/", "--")


def locked(lock: str, names: tuple[str, ...]) -> tuple[str, ...]:
    """Each package of `names` at the version `lock`, uv.lock's text, pins, as `<name> <version>`: one, or the read fails
    naming the package and what the lock pins of it."""
    # (tomllib types what it read as Any: uv.lock's packages are tables)
    packages = cast(list[dict[str, object]], tomllib.loads(lock)["package"])
    lines: list[str] = []
    for name in names:
        match [package["version"] for package in packages if package["name"] == name]:
            case [str(version)]:
                lines.append(f"{name} {version}")
            case versions:
                raise ValueError(f"uv.lock pins {name} at {versions}: a key is made from exactly one version of it")
    return tuple(lines)


def fetchers(lock: str) -> str:
    """Each of FETCHERS at the version `lock` pins."""
    return "\n".join(locked(lock, FETCHERS))


def fingerprint(held: tuple[hub.Pin, ...], fetched_by: str) -> str:
    """A digest of what of each pin is fetched and what fetches it: a weight moved to another repository, revision or file,
    and a release of a library that fetches it, are each a new key."""
    return hashlib.sha256("\n".join([*(pin.what for pin in held), fetched_by]).encode()).hexdigest()[:16]


def key(group: hub.Group, lock: str) -> str:
    """The key of a group's cache, the one both outside.yml's `weights` job and the test jobs restoring it use."""
    return f"weights-{group}-{fingerprint(hub.GROUPS[group], fetchers(lock))}"


def github_output(lock: str) -> str:
    """Each group's cache key and the paths of its hub directories, in the format a step writes to $GITHUB_OUTPUT, which
    names `<group>_key` and `<group>_paths` to the steps after it."""
    lines: list[str] = []
    for group, pins in hub.GROUPS.items():
        lines.append(f"{group}_key={key(group, lock)}")
        lines.append(f"{group}_paths<<EOF")
        lines.extend(f"{CACHE}/{directory(pin)}" for pin in pins)
        lines.append("EOF")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    if sys.argv[1:] != ["github-output"]:
        sys.exit("usage: weight_caches.py github-output")
    _ = sys.stdout.write(github_output(LOCK.read_text()))
