#!/usr/bin/env bash
# Fill the model cache verify-linux-hub.sh reads: the pinned Claude Code, the hub's CPU Whisper and voice, and the
# sentence tokenizer's data. outside.yml runs it in a job of its own, before the job that starts the hub, so that job
# fetches nothing and a job cancelled at its limit never leaves the cache half kept. The caller supplies the cache and an
# installed hands environment on PATH.
set -euo pipefail
cache=${1:?usage: fill-linux-hub-cache.sh CACHE}
mkdir -p "$cache/whisper" "$cache/nltk"
cache=$(cd "$cache" && pwd)
repo=$(cd "$(dirname "$0")/.." && pwd)
root=$(mktemp -d)
trap 'rm -rf "$root"' EXIT
# Only public model data is kept: whatever a fetch writes to a home is this run's.
export HOME="$root" HF_HUB_CACHE="$cache/huggingface"
HANDS_HOME="$cache" hands install-brain
PYTHONPATH="$repo/tests" python - "$cache" <<'PY'
import asyncio
import sys
from functools import partial
from pathlib import Path

from hands.brain import pinned
from hands.clock import SYSTEM
from hands.voice.cpuwhisper import cpu_whisper
from hands.voice.voicechoice import DEFAULT
from hands.voice.voices import hands_tts
from sentences import PUNKT_TAB, install

cache = Path(sys.argv[1])

async def fill():
    async with cpu_whisper(cache / "whisper", SYSTEM, lambda _: None):
        pass
    hands_tts(SYSTEM, DEFAULT)
    await install(PUNKT_TAB, cache / "nltk", partial(pinned.download, pinned.STALL_SECONDS))

asyncio.run(fill())
PY
