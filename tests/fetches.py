"""Everything the run fetches, fetched before any test in a process of its own (conftest): the test process neither
connects past loopback nor resolves a name, before it goes offline or after. macOS's resolver holds its connection to
mDNSResponder for the life of the process that first resolves a name, and the sandbox refuses only new connections, so
a run that resolved a name to fetch would go on resolving names once it is offline.

Warm, each fetch is a look at what is already there. The process reads its Fetches on stdin, writes a line for each
fetch, and fails naming what it could not fetch and why."""

import asyncio
import hashlib
import json
import os
import platform
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path, PurePosixPath
from typing import TypedDict, cast

import httpx
import huggingface_hub.constants
import pytest
from huggingface_hub.errors import RevisionResolutionError
from huggingface_hub.utils.tqdm import disable_progress_bars
from mlx_audio.utils import DEFAULT_ALLOW_PATTERNS, get_model_path
from mockrelease import MOCK, executable, installed
from npm_registry import REGISTRY
from sentences import INSTALL_FAILURES, PUNKT_TAB, install

from hands.brain import pinned
from hands.clock import SYSTEM
from hands.sessions.audit import jsonable
from hands.voice import deskdriver, dtln, ortweb, streaming, transcription, voiceprints, wakemodels
from hands.voice.pinnedfile import PinnedCache, Unserved
from hands.voice.wakemodels import WakeModels
from hands.voice.wakeword import HEY_HANDS


@dataclass(frozen=True)
class Snapshot:
    """Files of a repository on the Hugging Face hub at a revision: those `patterns` match, as the hub's allow_patterns
    matches them."""

    repo: str
    revision: str
    patterns: tuple[str, ...]


@dataclass(frozen=True)
class Weights:
    """A model's weights on the Hugging Face hub, at the revision hands pins it to: the snapshot of them that is fetched,
    and `fetch`, the call its load makes to fetch it, so the run fetches what a load would."""

    snapshot: Snapshot
    fetch: Callable[[], object]

    @property
    def what(self) -> str:
        return f"{self.snapshot.repo} at {self.snapshot.revision}"


def loaded_by_mlx_audio(repo: str, revision: str) -> Weights:
    """Weights mlx_audio loads: the files its allow patterns match, fetched as its load fetches them."""
    snapshot = Snapshot(repo, revision, tuple(DEFAULT_ALLOW_PATTERNS))
    return Weights(
        snapshot,
        partial(get_model_path, snapshot.repo, revision=snapshot.revision, allow_patterns=list(snapshot.patterns)),
    )


# [LAW:one-source-of-truth] every speech weight a test loads from the Hugging Face hub, the one list the run fetches from
# it and CI keys its cache of the hub on (CACHES).
# [LAW:one-source-of-truth] exception: Whisper's and the voiceprint model's fetches are their loads' own, which read the
# pins their modules hold, and their snapshots say what those fetches take: Whisper's whole repository, and the voiceprint
# model's one file of a repository of many. A fetch built from the snapshot would be one no load makes.
WEIGHTS = (
    loaded_by_mlx_audio(streaming.MODEL, streaming.REVISION),
    loaded_by_mlx_audio(streaming.DIARIZATION, streaming.DIARIZATION_REVISION),
    loaded_by_mlx_audio(deskdriver.SMART_TURN, deskdriver.SMART_TURN_REVISION),
    Weights(Snapshot(transcription.MODEL, transcription.REVISION, ("*",)), transcription.weights),
    Weights(Snapshot(voiceprints.MODEL, voiceprints.REVISION, (voiceprints.FILE,)), voiceprints.weights),
)


@dataclass(frozen=True)
class Cache:
    """A directory the run fetches into, which CI keeps across runs (outside.yml, the testbed action): its name, where it
    is from the checkout, and the key CI keeps it under."""

    name: str
    directory: str
    key: str


def keyed(name: str, directory: str, *pins: object) -> Cache:
    """The cache `name` at `directory`, keyed on a digest of the pins of what it holds, each whole, every field of it, as
    the audit log encodes a value (jsonable): a pin that moves, or gains a field, is a new key, and the same pins are the
    same key in every process. One that is not a value, a function among them, raises here, as the module is imported."""
    digest = hashlib.sha256(json.dumps(jsonable(pins)).encode()).hexdigest()[:16]
    return Cache(name, directory, f"{name}-{digest}")


# Where pytest keeps a directory of its cache by name (`config.cache.mkdir`): `d` under its cache_dir, which this project
# leaves at pytest's default.
PYTEST_CACHE = PurePosixPath(".pytest_cache", "d")


def in_pytest_cache(name: str, *pins: object) -> Cache:
    return keyed(name, str(PYTEST_CACHE / name), *pins)


# [LAW:one-source-of-truth] every cache of what the run fetches, each keyed on the pins its fetch reads, read by import: a
# pin that moves takes its key with it, and one that cannot be imported fails `make check`, which imports this module, on
# the change that broke it. conftest makes the directories in pytest's cache by these names, and CI keeps each under its
# key (tests/cacheoutputs.py).
NLTK_DATA = in_pytest_cache("nltk-data", PUNKT_TAB)
DTLN_AEC = in_pytest_cache("dtln-aec", dtln.REPOSITORY, dtln.REVISION, dtln.PARTS)
WAKE_WORD = in_pytest_cache("wake-word", wakemodels.OPENWAKEWORD)
ONNXRUNTIME_WEB = in_pytest_cache("onnxruntime-web", ortweb.BUILD)
# Claude Code's build and the mock's executable are each one platform's.
CLAUDE_CODE = in_pytest_cache("claude-code", pinned.PIN.version, pinned.PIN.build(platform.machine()))
MOCK_ANTHROPIC = in_pytest_cache("mock-anthropic", MOCK, platform.system(), platform.machine())
IN_PYTEST_CACHE = (NLTK_DATA, DTLN_AEC, WAKE_WORD, ONNXRUNTIME_WEB, CLAUDE_CODE, MOCK_ANTHROPIC)
# The whole hub: a model's directory holds only links into the hub's shared store of blobs, where its weights are.
HUGGINGFACE_HUB = keyed(
    "huggingface-hub", huggingface_hub.constants.HF_HUB_CACHE, *(weights.snapshot for weights in WEIGHTS)
)
CACHES = (*IN_PYTEST_CACHE, HUGGINGFACE_HUB)


def outputs(caches: Iterable[Cache]) -> str:
    """The step outputs CI's caches are given, as GITHUB_OUTPUT takes them: for each of `caches`, `<name>-path` and
    `<name>-key`."""
    return "".join(f"{cache.name}-path={cache.directory}\n{cache.name}-key={cache.key}\n" for cache in caches)


class Written(TypedDict):
    """Fetches as `written` writes them, which `read` reads back."""

    directories: dict[str, str]
    machine: dict[str, str]
    unit: bool


@dataclass(frozen=True)
class Fetches:
    """What the run's fetches need: the directory of each cache in pytest's cache, by its name, the hub's weights going to
    the Hugging Face cache the process's environment names; and the machine's environment, which the mock is built with."""

    directories: dict[str, Path]
    machine: dict[str, str]
    # The run is the unit layer's, held to nothing outside the process (tests/offline.py): of all this, its tests read only
    # the sentence tokenizer, so that is all it fetches. The rest is a weight it cannot read or a process it cannot start.
    unit: bool = False

    @staticmethod
    def made(mkdir: Callable[[str], Path], machine: dict[str, str], unit: bool) -> "Fetches":
        """[LAW:one-source-of-truth] the directory of every cache IN_PYTEST_CACHE names, made by `mkdir` (pytest's
        `config.cache.mkdir`) by that name."""
        return Fetches({cache.name: mkdir(cache.name) for cache in IN_PYTEST_CACHE}, machine, unit)

    def of(self, cache: Cache) -> Path:
        return self.directories[cache.name]

    def mock_binary(self) -> Path:
        return executable(self.of(MOCK_ANTHROPIC))

    def written(self) -> str:
        return json.dumps(asdict(self), default=str)

    @staticmethod
    def read(text: str) -> "Fetches":
        read = cast("Written", json.loads(text))
        return Fetches(
            {name: Path(directory) for name, directory in read["directories"].items()}, read["machine"], read["unit"]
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
    if fetches.unit:
        return
    fetching(
        write,
        f"DTLN-aec's models at {dtln.REVISION[:12]}",
        (Unserved,),
        partial(dtln.fetched, fetches.of(DTLN_AEC)),
    )
    for weights in WEIGHTS:
        # The hub's failures are its client's, its own OSErrors, and a revision it could not resolve with nothing in the cache.
        fetching(
            write,
            f"{weights.what} from the Hugging Face hub",
            (httpx.HTTPError, OSError, RevisionResolutionError),
            weights.fetch,
        )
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


if __name__ == "__main__":
    try:
        fetch_all(Fetches.read(sys.stdin.read()), partial(print, end="", flush=True))
    except pytest.UsageError as error:
        print(error, file=sys.stderr)
        sys.exit(CANNOT_FETCH)
