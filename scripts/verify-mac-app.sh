#!/bin/bash
# Exercise the artifact in isolation, including a move away from the directory in which it was built.
set -euo pipefail
[[ $# == 1 ]] || { echo "usage: $0 Hands.app" >&2; exit 2; }
fresh=$(mktemp -d /tmp/hands.XXXXXXXX)
trap 'rm -rf "$fresh"' EXIT
app="$fresh/Local Applications/Hands.app"
mkdir -p "$(dirname "$app")" "$fresh/home"
ditto "$1" "$app"
cd "$fresh"
codesign --verify --strict "$app"
main="$app/Contents/MacOS/Hands"
bin="$app/Contents/Resources/runtime/bin"
stranger() {
    env -i HOME="$fresh/home" PATH=/usr/bin:/bin LANG=en_US.UTF-8 "$@"
}
version=$(stranger "$bin/hands" --version)
echo "$version"
setup=$(stranger DYLD_PRINT_LIBRARIES=1 "$main" --setup-status 2>images)
[[ "$setup" == *"$fresh/home/.hands"* ]]
grep -Fq 'Hands.app/Contents/Resources/runtime/lib/libpython' images
grep -Fq 'portaudio-binaries/libportaudio.dylib' images
if grep -E '/opt/homebrew/|/usr/local/|/\.venv/' images; then
    echo "A developer library reached the installed app" >&2
    exit 1
fi
stranger "$bin/hands" devices >devices
grep -q 'To hear on:' devices
grep -q 'To play on:' devices
stranger "$bin/hands-attention" | grep 'Finished turns'

# Resolve modules the way the restarted process does and require real native computation.
stranger "$bin/python3.12" -IB - <<'PY'
import os, subprocess, sys
from pathlib import Path
from hands.daemon.desktop import application_home, environment
home = application_home(Path.home())
os.environ.update(environment(os.environ, home, Path(sys.prefix)))
from hands.daemon.run import echo_cache
assert echo_cache(os.environ).is_relative_to(home.root)
from importlib.metadata import version
child = subprocess.check_output([sys.executable, "-P", "-m", "hands.daemon", "--version"], text=True)
assert child.strip() == "hands " + version("hands")
import mlx.core as mx
import pyaudio, torch, hands, mlx_whisper
from hands.sessions.wrapper import PACKAGED
from ai_edge_litert.interpreter import Interpreter
from hands.voice import dtln
from hands.brain.process import PLUGIN_SKILLS
assert PLUGIN_SKILLS
root = Path(sys.executable).resolve().parents[1]
for module in (pyaudio, torch, hands, mx, mlx_whisper, dtln):
    assert Path(module.__file__).resolve().is_relative_to(root), module
assert PACKAGED.resolve().is_relative_to(root)
assert mx.sum(mx.arange(4)).item() == 6
assert torch.arange(4).sum().item() == 6
print("Local speech runtime loaded and Apple silicon computation succeeded")
PY

# A real pseudo-terminal and private socket. Neither contacts a user's server or runs Claude.
socket="$fresh/server"
stranger "$bin/tmux" -S "$socket" -f /dev/null new-session -d -s sample /bin/cat
stranger "$bin/tmux" -S "$socket" has-session -t sample
stranger "$bin/tmux" -S "$socket" kill-server
if stranger "$bin/tmux" -S "$socket" list-sessions 2>server-error; then
    echo 'The sample server is still running' >&2
    exit 1
fi
grep -Eq 'no server running|No such file or directory' server-error
stranger "$bin/python3.12" -IB -c '
import os, pty
from hands.sessions.wrapper import PACKAGED
status = pty.spawn([str(PACKAGED), "--", "/bin/sh", "-c", "test -S \"$FRITTER_SOCKET\" && exit 7"])
assert os.waitstatus_to_exitcode(status) == 7, status
' </dev/null

# Seed distinguishable developer data, plus a module that would intercept a non-isolated Python.
mkdir -p dev/.hands dev/custom dev/checkout
printf '%s\n' 'raise SystemExit("imported a development checkout")' > dev/checkout/hands.py
for home in dev/.hands dev/custom; do
    printf '%s\n' "$home" > "$home/voice"
    env -i HOME="$fresh/dev" PATH="$fresh/dev/checkout:/usr/bin:/bin" VIRTUAL_ENV="$fresh/dev" \
        PYTHONPATH="$fresh/dev/checkout" HANDS_HOME="$fresh/$home" "$main" --setup-status >setup
    grep -Fq "$fresh/dev/Library/Application Support/com.promptctl.hands/Data" setup
    [[ "$(cat "$home/voice")" == "$home" ]]
done
codesign --verify --strict "$app"

# Damage only the relocated copy. The CLI and Finder share the launcher's failure path.
mv "$bin/python3.12" "$fresh/removed"
if stranger "$main" --version 2>missing; then
    echo "Hands launched without its own interpreter" >&2
    exit 1
fi
grep -q 'repair Hands' missing
mv "$fresh/removed" "$bin/python3.12"
plutil -replace LSMinimumSystemVersion -string 999.0 "$app/Contents/Info.plist"
if stranger "$main" --version 2>unsupported; then
    echo "Hands launched below its declared minimum" >&2
    exit 1
fi
grep -q 'macOS 999.0' unsupported
echo "Verified $version under isolated clean and development accounts"
