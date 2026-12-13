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

import httpx
import huggingface_hub.constants
import pytest
from huggingface_hub.errors import RevisionResolutionError
from huggingface_hub.utils.tqdm import disable_progress_bars
from mlx_audio.utils import get_model_path
from mockrelease import EXECUTABLE, MOCK, installed
from npm_registry import REGISTRY
from sentences import INSTALL_FAILURES, PUNKT_TAB, install

from hands.brain import pinned
from hands.clock import SYSTEM
from hands.voice import deskdriver, dtln, ortweb, pinnedfile, streaming, transcription, voiceprints, wakemodels
from hands.voice.pinnedfile import PinnedCache, Unserved
from hands.voice.wakemodels import WakeModels
from hands.voice.wakeword import HEY_HANDS


@dataclass(frozen=True)
class Weights:
    """A model's weights on the Hugging Face hub, at the revision hands pins it to: what is at `path` in the repository,
    the whole of it at its root, "", as the hub's paths name it; and `fetch`, the call its load makes to fetch them, so
    the run fetches what a load would."""

    repo: str
    revision: str
    path: str
    fetch: Callable[[], object]

    @property
    def what(self) -> str:
        at = f"{self.repo} at {self.revision}"
        return f"{self.path} from {at}" if self.path else at


def loaded_by_mlx_audio(repo: str, revision: str) -> Weights:
    return Weights(repo, revision, "", partial(get_model_path, repo, revision=revision))


# [LAW:one-source-of-truth] every speech weight a test loads from the Hugging Face hub, the one list the run fetches from
# it and CI keys its cache of the hub on (CACHES).
WEIGHTS = (
    loaded_by_mlx_audio(streaming.MODEL, streaming.REVISION),
    loaded_by_mlx_audio(streaming.DIARIZATION, streaming.DIARIZATION_REVISION),
    loaded_by_mlx_audio(deskdriver.SMART_TURN, deskdriver.SMART_TURN_REVISION),
    Weights(transcription.MODEL, transcription.REVISION, "", transcription.weights),
    # The voiceprint model is one file of a repository of many, so only it is fetched.
    Weights(voiceprints.MODEL, voiceprints.REVISION, voiceprints.FILE, voiceprints.weights),
)


@dataclass(frozen=True)
class Cache:
    """A directory the run's fetches go in, which CI keeps across runs (outside.yml): its name, where it is from the
    checkout, and the pins of what it holds, which its key is a digest of, so a pin moved is a new key."""

    name: str
    directory: str
    holds: tuple[str, ...]

    @property
    def key(self) -> str:
        return f"{self.name}-{hashlib.sha256(json.dumps(self.holds).encode()).hexdigest()[:16]}"


# Where pytest keeps a directory of its cache by name (`config.cache.mkdir`): `d` under its cache_dir, which this project
# leaves at pytest's default.
PYTEST_CACHE = PurePosixPath(".pytest_cache", "d")


def in_pytest_cache(name: str, *holds: str) -> Cache:
    return Cache(name, str(PYTEST_CACHE / name), holds)


def pinned_files(*pins: pinnedfile.Pin) -> tuple[str, ...]:
    return tuple(held for pin in pins for held in (pin.url, pin.digest))


# [LAW:one-source-of-truth] every cache of what the run fetches, each read off its pins by import: a pin that moves, or is
# written another way, takes its key with it, and one that cannot be imported fails `make check`, which imports this
# module, on the change that broke it. conftest makes the directories in pytest's cache by these names.
NLTK_DATA = in_pytest_cache("nltk-data", PUNKT_TAB.url, PUNKT_TAB.sha256)
DTLN_AEC = in_pytest_cache("dtln-aec", dtln.REPOSITORY, dtln.REVISION, *(held for part in dtln.PARTS for held in part))
WAKE_WORD = in_pytest_cache(
    "wake-word", *pinned_files(wakemodels.OPENWAKEWORD.melspectrogram, wakemodels.OPENWAKEWORD.embedding)
)
ONNXRUNTIME_WEB = in_pytest_cache("onnxruntime-web", *pinned_files(*(file.pin for file in ortweb.BUILD.files)))
# Claude Code's build and the mock's executable are each one platform's.
CLAUDE_CODE = in_pytest_cache("claude-code", pinned.PIN.version, pinned.PIN.build(platform.machine()).checksum)
MOCK_ANTHROPIC = in_pytest_cache("mock-anthropic", MOCK, platform.system(), platform.machine())
# The whole hub: a model's directory holds only links into the hub's shared store of blobs, where its weights are.
HUGGINGFACE_HUB = Cache(
    "huggingface-hub",
    huggingface_hub.constants.HF_HUB_CACHE,
    tuple(held for weights in WEIGHTS for held in (weights.repo, weights.revision, weights.path)),
)
CACHES = (NLTK_DATA, DTLN_AEC, WAKE_WORD, ONNXRUNTIME_WEB, CLAUDE_CODE, MOCK_ANTHROPIC, HUGGINGFACE_HUB)


def outputs(caches: Iterable[Cache]) -> str:
    """The step outputs CI's caches are given (outside.yml), as GITHUB_OUTPUT takes them: for each of `caches`,
    `<name>-path` and `<name>-key`."""
    return "".join(f"{cache.name}-path={cache.directory}\n{cache.name}-key={cache.key}\n" for cache in caches)


@dataclass(frozen=True)
class Fetches:
    """What the run's fetches need: where each goes in pytest's cache, but the hub's weights, which go to the Hugging Face
    cache the process's environment names; and the machine's environment, which the mock is built with."""

    nltk_data: Path
    wake_word: Path
    claude_code: Path
    mock: Path
    dtln: Path
    runtime: Path
    machine: dict[str, str]
    # The run is the unit layer's, held to nothing outside the process (tests/offline.py): of all this, its tests read only
    # the sentence tokenizer, so that is all it fetches. The rest is a weight it cannot read or a process it cannot start.
    unit: bool = False

    @staticmethod
    def made(mkdir: Callable[[str], Path], machine: dict[str, str], unit: bool) -> "Fetches":
        """Each fetch's directory, made by `mkdir` (pytest's `config.cache.mkdir`) by its cache's name."""
        return Fetches(
            mkdir(NLTK_DATA.name),
            mkdir(WAKE_WORD.name),
            mkdir(CLAUDE_CODE.name),
            mkdir(MOCK_ANTHROPIC.name),
            mkdir(DTLN_AEC.name),
            mkdir(ONNXRUNTIME_WEB.name),
            machine,
            unit,
        )

    def mock_binary(self) -> Path:
        """The mock, in a directory of its own module and release."""
        return self.mock / MOCK / EXECUTABLE

    def written(self) -> str:
        return json.dumps(asdict(self), default=str)

    @staticmethod
    def read(text: str) -> "Fetches":
        read = json.loads(text)
        return Fetches(
            Path(read["nltk_data"]),
            Path(read["wake_word"]),
            Path(read["claude_code"]),
            Path(read["mock"]),
            Path(read["dtln"]),
            Path(read["runtime"]),
            read["machine"],
            read["unit"],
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
        partial(asyncio.run, install(PUNKT_TAB, fetches.nltk_data, partial(pinned.download, pinned.STALL_SECONDS))),
    )
    if fetches.unit:
        return
    fetching(
        write,
        f"DTLN-aec's models at {dtln.REVISION[:12]}",
        (Unserved,),
        partial(dtln.fetched, fetches.dtln),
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
        partial(asyncio.run, WakeModels(fetches.wake_word, SYSTEM).ensured(HEY_HANDS)),
    )
    # The runtime the phone's page runs the wake word on, which its page test has the page fetch from hands.
    fetching(
        write,
        f"ONNX Runtime Web {ortweb.VERSION}",
        (Unserved,),
        partial(asyncio.run, PinnedCache(fetches.runtime, SYSTEM).ensured(file.pin for file in ortweb.BUILD.files)),
    )
    fetching(
        write,
        f"Claude Code {pinned.PIN.version} from npm",
        (pinned.Uninstallable,),
        partial(asyncio.run, pinned.install(fetches.claude_code, pinned.PIN, REGISTRY)),
    )
    fetching(
        write,
        MOCK,
        (subprocess.CalledProcessError, OSError),
        partial(installed, fetches.mock_binary(), fetches.machine),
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
