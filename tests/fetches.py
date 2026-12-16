"""Everything the run fetches, fetched before any test in a process of its own (conftest): the test process neither
connects past loopback nor resolves a name, before it goes offline or after. macOS's resolver holds its connection to
mDNSResponder for the life of the process that first resolves a name, and the sandbox refuses only new connections, so
a run that resolved a name to fetch would go on resolving names once it is offline.

[LAW:one-source-of-truth] what a run fetches is what the tests it runs need, read off their marks (tests/marks.py): the
sentence tokenizer for any test, what the outside tests share for an outside one, and each speech model a test says it
loads. So the process is started before the run goes offline and told what to fetch once collection has said which tests
run: a run that runs none fetches nothing.

Warm, each fetch is a look at what is already there. The process reads its Fetches on stdin, writes a line for each
fetch, and fails naming what it could not fetch and why."""

import asyncio
import json
import os
import platform
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import partial
from pathlib import Path, PurePosixPath
from typing import TypedDict, cast

import httpx
import huggingface_hub.constants
import pytest
from caches import MODELS, Cache, Model, keyed
from huggingface_hub.errors import RevisionResolutionError
from huggingface_hub.utils.tqdm import disable_progress_bars
from marks import models, needs_the_outside
from mockrelease import MOCK, executable, installed
from npm_registry import REGISTRY
from sentences import INSTALL_FAILURES, PUNKT_TAB, install

from hands.brain import pinned
from hands.clock import SYSTEM
from hands.voice import dtln, ortweb, wakemodels
from hands.voice.pinnedfile import PinnedCache, Unserved
from hands.voice.wakemodels import WakeModels
from hands.voice.wakeword import HEY_HANDS

# Where pytest keeps a directory of its cache by name (`config.cache.mkdir`): `d` under its cache_dir, which this project
# leaves at pytest's default.
PYTEST_CACHE = PurePosixPath(".pytest_cache", "d")


def in_pytest_cache(name: str, *pins: object) -> Cache:
    return keyed(name, (str(PYTEST_CACHE / name),), *pins)


# [LAW:one-source-of-truth] every cache of what the run fetches into pytest's cache, each keyed on the pins its fetch
# reads, read by import: a pin that moves takes its key with it, and one that cannot be imported fails `make check`, which
# imports this module, on the change that broke it. conftest makes the directories in pytest's cache by these names, and
# CI keeps each under its key (tests/cacheoutputs.py). The speech models' caches are tests/caches.py's, one to a model.
NLTK_DATA = in_pytest_cache("nltk-data", PUNKT_TAB)
DTLN_AEC = in_pytest_cache("dtln-aec", dtln.REPOSITORY, dtln.REVISION, dtln.PARTS)
WAKE_WORD = in_pytest_cache("wake-word", wakemodels.OPENWAKEWORD)
ONNXRUNTIME_WEB = in_pytest_cache("onnxruntime-web", ortweb.BUILD)
# Claude Code's build and the mock's executable are each one platform's.
CLAUDE_CODE = in_pytest_cache("claude-code", pinned.PIN.version, pinned.PIN.build(platform.machine()))
MOCK_ANTHROPIC = in_pytest_cache("mock-anthropic", MOCK, platform.system(), platform.machine())
IN_PYTEST_CACHE = (NLTK_DATA, DTLN_AEC, WAKE_WORD, ONNXRUNTIME_WEB, CLAUDE_CODE, MOCK_ANTHROPIC)
# What every outside test is given, whichever it is: fetched for a run that runs any outside test.
SHARED_OUTSIDE = frozenset(cache.name for cache in IN_PYTEST_CACHE if cache != NLTK_DATA)


def outputs(caches: Iterable[Cache]) -> str:
    """CI's caches of what the run fetches into pytest's cache, as GITHUB_ENV takes them: for each of `caches`,
    `CACHE_<NAME>_PATH`, its path whole in GITHUB_ENV's form for a value of many lines, and `CACHE_<NAME>_KEY`, its name
    upper-cased with `-` as `_`."""
    return "".join(
        f"CACHE_{cache.name.upper().replace('-', '_')}_PATH<<{PATH_ENDS}\n{cache.path}\n{PATH_ENDS}\n"
        f"CACHE_{cache.name.upper().replace('-', '_')}_KEY={cache.key}\n"
        for cache in caches
    )


# The line GITHUB_ENV's form for a value of many lines ends a cache's path with: one no directory is named.
PATH_ENDS = "END_OF_CACHE_PATH"


def needs(item: pytest.Item) -> frozenset[str]:
    """The names of the fetches `item` needs, read off its marks: the sentence tokenizer, which any test may split a reply
    with; for an outside test, what the outside tests share; and each speech model it says it loads."""
    shared = SHARED_OUTSIDE if needs_the_outside(item) else frozenset()
    return frozenset({NLTK_DATA.name}) | shared | {model.name for model in models(item)}


class Written(TypedDict):
    """Fetches as `written` writes them, which `read` reads back."""

    directories: dict[str, str]
    machine: dict[str, str]
    needed: list[str]


@dataclass(frozen=True)
class Fetches:
    """What the run's fetches need: the directory of each cache in pytest's cache, by its name, the speech models going to
    the Hugging Face cache the process's environment names; the machine's environment, which the mock is built with; and
    the names of what the run's tests need fetched (`needs`), which are all the process fetches."""

    directories: dict[str, Path]
    machine: dict[str, str]
    needed: frozenset[str] = frozenset()

    @staticmethod
    def made(mkdir: Callable[[str], Path], machine: dict[str, str]) -> "Fetches":
        """[LAW:one-source-of-truth] the directory of every cache IN_PYTEST_CACHE names, made by `mkdir` (pytest's
        `config.cache.mkdir`) by that name, with nothing needed yet."""
        return Fetches({cache.name: mkdir(cache.name) for cache in IN_PYTEST_CACHE}, machine)

    def of(self, cache: Cache) -> Path:
        return self.directories[cache.name]

    def mock_binary(self) -> Path:
        return executable(self.of(MOCK_ANTHROPIC))

    def written(self) -> str:
        return json.dumps(
            {
                "directories": {name: str(directory) for name, directory in self.directories.items()},
                "machine": self.machine,
                "needed": sorted(self.needed),
            }
        )

    @staticmethod
    def read(text: str) -> "Fetches":
        read = cast("Written", json.loads(text))
        return Fetches(
            {name: Path(directory) for name, directory in read["directories"].items()},
            read["machine"],
            frozenset(read["needed"]),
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


@dataclass(frozen=True)
class Fetch:
    """One thing a run may fetch: the name a test needs it by, what it is said to be as it is fetched, the failures that
    are its fetch failing, and the fetch, given where the run keeps what it fetches."""

    name: str
    what: str
    failures: tuple[type[Exception], ...]
    fetch: Callable[[Fetches], object]


def hub(model: Model) -> Fetch:
    """`model` fetched as its load fetches it, into the hub cache the process's environment names. The hub's failures are
    its client's, its own OSErrors, and a revision it could not resolve with nothing in the cache."""
    return Fetch(
        model.name,
        f"the {model.name} model, {', '.join(model.repositories)}, from the Hugging Face hub",
        (httpx.HTTPError, OSError, RevisionResolutionError),
        lambda _fetches: model.fetch(),
    )


def sentences(fetches: Fetches) -> object:
    return asyncio.run(install(PUNKT_TAB, fetches.of(NLTK_DATA), partial(pinned.download, pinned.STALL_SECONDS)))


def echo_canceller(fetches: Fetches) -> object:
    return dtln.fetched(fetches.of(DTLN_AEC))


def wake_word(fetches: Fetches) -> object:
    """The models the word hands ships is heard with: openWakeWord's two feature models, fetched, and its own, in the
    package."""
    return asyncio.run(WakeModels(fetches.of(WAKE_WORD), SYSTEM).ensured(HEY_HANDS))


def wake_word_runtime(fetches: Fetches) -> object:
    """The runtime the phone's page runs the wake word on, which its page test has the page fetch from hands."""
    return asyncio.run(
        PinnedCache(fetches.of(ONNXRUNTIME_WEB), SYSTEM).ensured(file.pin for file in ortweb.BUILD.files)
    )


def claude_code(fetches: Fetches) -> object:
    return asyncio.run(pinned.install(fetches.of(CLAUDE_CODE), pinned.PIN, REGISTRY))


def mock(fetches: Fetches) -> object:
    return installed(fetches.of(MOCK_ANTHROPIC), fetches.machine)


# [LAW:one-source-of-truth] every fetch a run can make, each by the name a test needs it by (`needs`), in the order a run
# makes them.
FETCHES = (
    Fetch(
        NLTK_DATA.name, f"NLTK's punkt_tab sentence tokenizer at {PUNKT_TAB.sha256[:12]}", INSTALL_FAILURES, sentences
    ),
    Fetch(DTLN_AEC.name, f"DTLN-aec's models at {dtln.REVISION[:12]}", (Unserved,), echo_canceller),
    *(hub(model) for model in MODELS),
    Fetch(WAKE_WORD.name, f"the {HEY_HANDS.phrase} wake word's models", (Unserved,), wake_word),
    Fetch(ONNXRUNTIME_WEB.name, f"ONNX Runtime Web {ortweb.VERSION}", (Unserved,), wake_word_runtime),
    Fetch(CLAUDE_CODE.name, f"Claude Code {pinned.PIN.version} from npm", (pinned.Uninstallable,), claude_code),
    Fetch(MOCK_ANTHROPIC.name, MOCK, (subprocess.CalledProcessError, OSError), mock),
)


def fetch_all(fetches: Fetches, write: Callable[[str], object]) -> None:
    """Every fetch `fetches` says the run's tests need, each named by `write` as it goes."""
    # The line each fetch writes says what the run is fetching; the hub's bars would break it.
    disable_progress_bars()
    for each in (each for each in FETCHES if each.name in fetches.needed):
        fetching(write, each.what, each.failures, partial(each.fetch, fetches))


# The exit of a fetch process that could not fetch something, having said what and why: sysexits' "service unavailable",
# which Python never exits with of its own. Any other failure is a defect, whose stack the process wrote as it died.
CANNOT_FETCH = os.EX_UNAVAILABLE


class Fetching:
    """[LAW:single-enforcer] every fetch the run makes, in a process of this module's own, all it writes on the terminal
    as it writes it, a fetch's reason or a defect's stack among it. The process is started before the run goes offline,
    and is told what to fetch once (`fetched`). It takes this one's environment, the hub's online, the run's own
    environment holding the hub offline for the tests, and the developer's Xet cache, which a fetch from the hub dedupes
    its chunks against."""

    def __init__(self) -> None:
        self._process = subprocess.Popen(
            [sys.executable, __file__],
            stdin=subprocess.PIPE,
            text=True,
            env={**os.environ, "HF_HUB_OFFLINE": "0", "HF_XET_CACHE": huggingface_hub.constants.HF_XET_CACHE},
        )
        # [LAW:no-ambient-temporal-coupling] whether the process has been told what to fetch: it is told once.
        self._told = False

    def fetched(self, fetches: Fetches) -> None:
        """What `fetches` says the run needs, fetched. One that fails stops the run. [LAW:no-silent-failure] the process
        is told once, and a second telling, which it would never read, is refused."""
        if self._told:
            raise RuntimeError("the run's fetch process was told what to fetch already, and reads it once")
        self._told = True
        _ = self._process.communicate(fetches.written())
        if self._process.returncode:
            raise pytest.UsageError(failed(self._process.returncode))

    def ended(self, fetches: Fetches) -> None:
        """The process ended as the run does: told `fetches`, which needs nothing, if the run started no test to tell it
        what they need (`fetched`), as a run that only collects, or stops in its collection, starts none."""
        if not self._told:
            self.fetched(fetches)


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
