"""The step outputs CI's caches of what the run fetches are given (fetches.CACHES): run by the testbed action and by
outside.yml, each of whose cache steps takes its path and its key whole from them. Python writes them to GITHUB_OUTPUT
itself, so whatever an import prints on stdout cannot become part of a key."""

import os

from fetches import CACHES, outputs

if __name__ == "__main__":
    with open(os.environ["GITHUB_OUTPUT"], "a") as step:
        _ = step.write(outputs(CACHES))
