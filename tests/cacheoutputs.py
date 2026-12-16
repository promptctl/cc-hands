"""CI's caches of what the run fetches into pytest's cache (fetches.IN_PYTEST_CACHE), as the environment of the job's
later steps: run once a job by the testbed action, each of whose cache steps, and outside.yml's, takes its path and its
key whole from it. Python writes them to GITHUB_ENV itself, so whatever an import prints on stdout cannot become part of
a key. The speech models' caches are tests/caches.py's."""

import os

from fetches import IN_PYTEST_CACHE, outputs

if __name__ == "__main__":
    with open(os.environ["GITHUB_ENV"], "a") as step:
        _ = step.write(outputs(IN_PYTEST_CACHE))
