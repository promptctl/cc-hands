"""Everything the run fetches, fetched before any test in a process of its own (conftest): the test process neither
connects past loopback nor resolves a name, before it goes offline or after. macOS's resolver holds its connection to
mDNSResponder for the life of the process that first resolves a name, and the sandbox refuses only new connections, so
a run that resolved a name to fetch would go on resolving names once it is offline.

Warm, each fetch is a look at what is already there. The process reads its Fetches on stdin, writes a line for each
fetch, and fails naming what it could not fetch and why. What CI keeps of it across runs is tests/caches.py's."""

import argparse
import asyncio
import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import TypedDict, cast

import httpx
import huggingface_hub.constants
import pytest
from caches import CLAUDE_CODE, DTLN_AEC, IN_PYTEST_CACHE, MOCK_ANTHROPIC, NLTK_DATA, ONNXRUNTIME_WEB, WAKE_WORD, Cache
from huggingface_hub.errors import RevisionResolutionError
from huggingface_hub.utils.tqdm import disable_progress_bars
from mockrelease import MOCK, executable, installed
from npm_registry import REGISTRY
from sentences import INSTALL_FAILURES, PUNKT_TAB, install

from hands.brain import pinned
from hands.clock import SYSTEM
from hands.voice import deskdriver, dtln, hub, ortweb, streaming, transcription, voiceprints
from hands.voice.hub import Group
from hands.voice.pinnedfile import PinnedCache, Unserved
from hands.voice.wakemodels import WakeModels
from hands.voice.wakeword import HEY_HANDS

# [LAW:one-source-of-truth] each group fetched by the module that loads it, with the call its load fetches by, so the run
# fetches what a load would: the pins of each group are src/hands/voice/hub.py's.
LOADS: Mapping[Group, Callable[[], object]] = {
    "streaming": streaming.weights,
    "smart_turn": deskdriver.weights,
    "whisper": transcription.weights,
    "voiceprint": voiceprints.weights,
}


# Every group of weights: what a run fetches when it is not told which its tests load.
EVERY = frozenset(hub.GROUPS)
# [LAW:parse-dont-validate] each group by its name, the one reading of a name a run's --weights or a test's mark gives.
NAMED: Mapping[str, Group] = {group: group for group in hub.GROUPS}


def groups(text: str) -> frozenset[Group]:
    """A `--weights` value: group names of hands/voice/hub.py, comma-separated, or `none`, the tests that load none."""
    if text == "none":
        return frozenset()
    names = text.split(",")
    if unknown := sorted(name for name in names if name not in NAMED):
        raise argparse.ArgumentTypeError(
            f"--weights names {unknown}: it takes {', '.join(NAMED)}, comma-separated, or none"
        )
    return frozenset(NAMED[name] for name in names)


class Written(TypedDict):
    """Fetches as `written` writes them, which `read` reads back."""

    directories: dict[str, str]
    machine: dict[str, str]
    weights: list[str] | None


@dataclass(frozen=True)
class Fetches:
    """What the run's fetches need: the directory of each cache in pytest's cache, by its name, the hub's weights going to
    the Hugging Face cache the process's environment names; the machine's environment, which the mock is built with; and
    the groups of weights (hands/voice/hub.py) the run fetches, with all else an outside test reads. None for a run held
    to nothing outside the process (tests/offline.py): of all this, its tests read only the sentence tokenizer, so that is
    all it fetches. The rest is a weight it cannot read or a process it cannot start."""

    directories: dict[str, Path]
    machine: dict[str, str]
    weights: frozenset[Group] | None

    @staticmethod
    def made(mkdir: Callable[[str], Path], machine: dict[str, str], weights: frozenset[Group] | None) -> "Fetches":
        """[LAW:one-source-of-truth] the directory of every cache IN_PYTEST_CACHE names, made by `mkdir` (pytest's
        `config.cache.mkdir`) by that name."""
        return Fetches({cache.name: mkdir(cache.name) for cache in IN_PYTEST_CACHE}, machine, weights)

    def of(self, cache: Cache) -> Path:
        return self.directories[cache.name]

    def mock_binary(self) -> Path:
        return executable(self.of(MOCK_ANTHROPIC))

    def written(self) -> str:
        return json.dumps(
            {**asdict(self), "weights": None if self.weights is None else sorted(self.weights)}, default=str
        )

    @staticmethod
    def read(text: str) -> "Fetches":
        read = cast("Written", json.loads(text))
        named = read["weights"]
        return Fetches(
            {name: Path(directory) for name, directory in read["directories"].items()},
            read["machine"],
            None if named is None else frozenset(NAMED[name] for name in named),
        )


def fetching[T](
    write: Callable[[str], object], what: str, failures: tuple[type[Exception], ...], fetch: Callable[[], T]
) -> T:
    """What `fetch` gave, `what` it is written as it starts and how long it took once it is done, so a fetch that hangs
    is the one named last. [LAW:no-silent-failure] one that fails as a fetch does, in one of its `failures`, stops the
    run before any test, naming what it could not fetch and why, never a test timed out on it; anything else is a
    defect, raised as itself with its stack."""
    write(f"fetching {what}: ")
    started = time.monotonic()
    try:
        fetched = fetch()
    except failures as error:
        write("failed\n")
        raise pytest.UsageError(f"the run cannot fetch {what}: {type(error).__name__}: {error}") from error
    write(f"{time.monotonic() - started:.2f} s\n")
    return fetched


def fetch_weights(held: frozenset[Group], write: Callable[[str], object]) -> None:
    """The weights of the groups `held` (hands/voice/hub.py) into the hub's cache, each named by `write` as it goes: what a run
    fetches of them, and what outside.yml's `weights` jobs fetch to fill the cache of a group."""
    disable_progress_bars()
    for group in sorted(held):
        # The hub's failures are its client's, its own OSErrors, and a revision it could not resolve with nothing in the cache.
        fetching(
            write,
            f"{' and '.join(pin.what for pin in hub.GROUPS[group])} from the Hugging Face hub",
            (httpx.HTTPError, OSError, RevisionResolutionError),
            LOADS[group],
        )


def fetch_all(fetches: Fetches, write: Callable[[str], object]) -> None:
    """Every fetch the run makes, as `fetches` says, each named by `write` as it goes."""
    # The line each fetch writes says what the run is fetching; the hub's bars would break it.
    disable_progress_bars()
    fetching(
        write,
        f"NLTK's punkt_tab sentence tokenizer at {PUNKT_TAB.sha256[:12]}",
        INSTALL_FAILURES,
        partial(asyncio.run, install(PUNKT_TAB, fetches.of(NLTK_DATA), partial(pinned.download, pinned.STALL_SECONDS))),
    )
    if fetches.weights is None:
        return
    fetching(
        write,
        f"DTLN-aec's models at {dtln.REVISION[:12]}",
        (Unserved,),
        partial(dtln.fetched, fetches.of(DTLN_AEC)),
    )
    fetch_weights(fetches.weights, write)
    # The models the word hands ships is heard with: openWakeWord's two feature models, fetched, and its own, in the package.
    fetching(
        write,
        f"the {HEY_HANDS.phrase} wake word's models",
        (Unserved,),
        partial(asyncio.run, WakeModels(fetches.of(WAKE_WORD), SYSTEM).ensured(HEY_HANDS)),
    )
    # The runtime the phone's page runs the wake word on, which its page test has the page fetch from hands.
    fetching(
        write,
        f"ONNX Runtime Web {ortweb.VERSION}",
        (Unserved,),
        partial(
            asyncio.run,
            PinnedCache(fetches.of(ONNXRUNTIME_WEB), SYSTEM).ensured(file.pin for file in ortweb.BUILD.files),
        ),
    )
    fetching(
        write,
        f"Claude Code {pinned.PIN.version} from npm",
        (pinned.Uninstallable,),
        partial(asyncio.run, pinned.install(fetches.of(CLAUDE_CODE), pinned.PIN, REGISTRY)),
    )
    fetching(
        write,
        MOCK,
        (subprocess.CalledProcessError, OSError),
        partial(installed, fetches.of(MOCK_ANTHROPIC), fetches.machine),
    )


# The exit of a fetch process that could not fetch something, having said what and why: sysexits' "service unavailable",
# which Python never exits with of its own. Any other failure is a defect, whose stack the process wrote as it died.
CANNOT_FETCH = os.EX_UNAVAILABLE


def fetched_apart(fetches: Fetches) -> None:
    """[LAW:single-enforcer] every fetch the run makes, in a process of this module's own, all it writes on the terminal
    as it writes it, a fetch's reason or a defect's stack among it. One that fails stops the run. The process takes this
    one's environment, the hub's online, the run's own environment holding the hub offline for the tests, and the
    developer's Xet cache, which a fetch from the hub dedupes its chunks against."""
    done = subprocess.run(
        [sys.executable, __file__],
        input=fetches.written(),
        text=True,
        env={**os.environ, "HF_HUB_OFFLINE": "0", "HF_XET_CACHE": huggingface_hub.constants.HF_XET_CACHE},
    )
    if done.returncode:
        raise pytest.UsageError(failed(done.returncode))


def failed(returncode: int) -> str:
    """What a fetch process that exited `returncode`, not 0, did: could not fetch, was ended by a signal, or died of a
    defect, whose stack it wrote."""
    if returncode == CANNOT_FETCH:
        return "the run cannot fetch what it needs: why is above"
    if returncode < 0:
        return f"the run's fetches were ended by {signal.Signals(-returncode).name}"
    return f"the run's fetches failed with a defect (exit {returncode}): its stack is above"


class Told(argparse.Namespace):
    """What the command line tells the process: the groups whose weights alone it fetches, or None for every fetch of a run."""

    weights: frozenset[Group] | None


if __name__ == "__main__":
    arguments = argparse.ArgumentParser(
        description="Every fetch of the run whose Fetches are on stdin, as conftest's child is given them; with --weights, those groups' weights alone, as outside.yml's `weights` jobs fetch them to fill a group's cache."
    )
    _ = arguments.add_argument("--weights", type=groups, metavar="GROUPS")
    told = arguments.parse_args(namespace=Told()).weights
    try:
        if told is None:
            fetch_all(Fetches.read(sys.stdin.read()), partial(print, end="", flush=True))
        else:
            fetch_weights(told, partial(print, end="", flush=True))
    except pytest.UsageError as error:
        print(error, file=sys.stderr)
        sys.exit(CANNOT_FETCH)
