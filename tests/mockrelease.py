"""The mock of Anthropic's API the brain's end-to-end tests run against, on the Mac and on Linux, at the release they were
written against, and its install."""

import subprocess
from collections.abc import Mapping
from pathlib import Path, PurePosixPath

MOCK_MODULE = "github.com/promptctl/mock-anthropic"
MOCK_RELEASE = "v0.1.0"
# [LAW:one-source-of-truth] the mock as `go install` names it: what every reader installs, keeps it under and keys it on.
MOCK = f"{MOCK_MODULE}@{MOCK_RELEASE}"
# The executable `go install` makes of it, named, as Go names a command, for its import path's last element.
EXECUTABLE = PurePosixPath(MOCK_MODULE).name


def installed(executable: Path, environment: Mapping[str, str]) -> Path:
    """`executable`, the mock as `go install` builds it into the directory it is in, unless it is there already: built
    with `environment`, the machine's own toolchain and caches. [LAW:no-silent-failure] an install that leaves nothing
    there raises, naming MOCK and where it looked."""
    if not executable.is_file():
        executable.parent.mkdir(parents=True, exist_ok=True)
        _ = subprocess.run(["go", "install", MOCK], check=True, env={**environment, "GOBIN": str(executable.parent)})
    if not executable.is_file():
        raise FileNotFoundError(f"`go install {MOCK}` made no {executable}")
    return executable
