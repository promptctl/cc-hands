"""CI's cache of each group of the weights hands loads from the hub (src/hands/voice/hub.py): the key it is saved and restored
under, a digest of the group's pins, and its paths, the group's repositories in the hub's cache. outside.yml's `weights` jobs
fill the caches and its test jobs restore them (.github/actions/weights), each reading this with nothing installed:

    python3 -I tests/weight_caches.py github-output >> "$GITHUB_OUTPUT"
"""

import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from hands.voice import hub  # noqa: E402  [LAW:one-source-of-truth] the pins, read from the tree by a run with nothing installed

# [LAW:one-source-of-truth] exception: where huggingface_hub keeps its cache when nothing in the environment moves it, as CI's
# runners leave it, and below in `directory` the folder it gives a model's repository there. Copied, since CI reads this module
# with huggingface_hub not installed; tests/test_weight_caches.py holds both to huggingface_hub's own.
CACHE = "~/.cache/huggingface/hub"


def directory(pin: hub.Pin) -> str:
    """Where the hub's cache keeps a pin's repository: its own blobs and the snapshots linking into them, so a repository's
    directory is cached and restored whole, apart from every other's."""
    return "models--" + pin.repo.replace("/", "--")


def fingerprint(held: tuple[hub.Pin, ...]) -> str:
    """A digest of what of each pin is fetched: a weight moved to another repository, revision or file is a new key."""
    return hashlib.sha256("\n".join(pin.what for pin in held).encode()).hexdigest()[:16]


def key(group: hub.Group) -> str:
    """The key of a group's cache, the one both outside.yml's `weights` job and the test jobs restoring it use."""
    return f"weights-{group}-{fingerprint(hub.GROUPS[group])}"


def github_output() -> str:
    """Each group's cache key and the paths of its hub directories, in the format a step writes to $GITHUB_OUTPUT, which
    names `<group>_key` and `<group>_paths` to the steps after it."""
    lines: list[str] = []
    for group, pins in hub.GROUPS.items():
        lines.append(f"{group}_key={key(group)}")
        lines.append(f"{group}_paths<<EOF")
        lines.extend(f"{CACHE}/{directory(pin)}" for pin in pins)
        lines.append("EOF")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    if sys.argv[1:] != ["github-output"]:
        sys.exit("usage: weight_caches.py github-output")
    sys.stdout.write(github_output())
