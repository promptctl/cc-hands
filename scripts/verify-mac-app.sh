#!/bin/bash
# Exercise the artifact in isolation, including a move away from the directory in which it was built.
set -euo pipefail
[[ $# == 1 ]] || { echo "usage: $0 Hands.app" >&2; exit 2; }
terminal_check="$(cd "$(dirname "$0")" && pwd)/verify-mac-terminal.py"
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
stranger "$bin/python3.12" -IB "$terminal_check"

# Resolve modules the way the restarted process does and require real native computation.
stranger "$bin/python3.12" -IB - <<'PY'
import os, subprocess, sys
from pathlib import Path
from hands.daemon.desktop import application_home, environment
home = application_home(Path.home())
os.environ.update(environment(os.environ, home, Path(sys.prefix)))
from hands.daemon.run import echo_cache
assert echo_cache(home).is_relative_to(home.root)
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
from av import AudioFrame
from aiortc.codecs.opus import OpusEncoder, OpusDecoder, TIME_BASE
from aiortc.jitterbuffer import JitterFrame
frame = AudioFrame(format="s16", layout="mono", samples=960)
frame.planes[0].update(bytes(frame.planes[0].buffer_size))
frame.sample_rate, frame.pts, frame.time_base = 48000, 0, TIME_BASE
[payload], timestamp = OpusEncoder().encode(frame)
[decoded] = OpusDecoder().decode(JitterFrame(payload, timestamp))
assert decoded.samples == frame.samples
print("Local speech runtime, Apple silicon computation and Opus round trip succeeded")

# Use the server the app would choose alongside a disposable default server of the same user.
import shlex
from hands.brain import pane, process
from hands.sessions.waitstatus import Exited
os.environ["TMUX_TMPDIR"] = str(Path.cwd())
(Path.home() / ".tmux.conf").write_text("set -s exit-unattached on\n")
def run(*argv):
    return subprocess.check_output(argv, text=True, timeout=12).strip()
def socket(program):
    path = Path(run(program, "display-message", "-pt", "sample", "#{socket_path}"))
    assert path.resolve().is_relative_to(Path.cwd()), path
    return path
run("tmux-server", "-f", "/dev/null", "new-session", "-d", "-s", "sample", "/bin/cat")
try:
    dev = socket("tmux-server")
    run("tmux", "new-session", "-d", "-s", "sample", "/bin/cat")
    try:
        installed = socket("tmux")
        assert dev != installed
        assert run("tmux", "-S", dev, "display-message", "-pt", "sample", "#{socket_path}") == str(dev)
        workspace = Path.cwd() / "pane"
        workspace.mkdir()
        command = [str(PACKAGED), "--", "/bin/sh", "-c", 'test -S "$FRITTER_SOCKET" && exit 7']
        process.ready_workspace(workspace, pane.PaneCommand(command, dict(os.environ)))
        launch = shlex.join(process.pane_launch(workspace))
        signal_done = shlex.join([str(root / "bin/tmux"), "-S", str(installed), "wait-for", "-S", "finished"])
        run("tmux", "new-window", "-d", "-t", "sample:", "/bin/sh", "-c", launch + " ; " + signal_done)
        run("tmux", "wait-for", "finished")
        status = pane.status_read((workspace / pane.Told.STATUS).read_text())
        assert status == pane.Ran(Exited(7), None), (status, (workspace / pane.ERR).read_text())
    finally:
        run("tmux", "kill-session", "-t", "sample")
    run("tmux-server", "has-session", "-t", "sample")
finally:
    run("tmux-server", "kill-session", "-t", "sample")
print("Installed pane and fritter exited. The developer session stayed available.")
PY

# A real virtual environment and a checkout that would intercept a non-isolated Python.
stranger "$bin/python3.12" -IB -m venv --without-pip "$fresh/venv"
mkdir checkout
printf '%s\n' 'raise SystemExit("imported a development checkout")' > checkout/hands.py
cp checkout/hands.py venv/lib/python3.12/site-packages/
for home in default/.hands custom/elsewhere; do
    account="$fresh/${home%/*}"
    mkdir -p "$home/brain" "$home/sessions"
    for data in voice attention.json brain/login history keys sessions/project; do
        printf '%s\n' "$home/$data" > "$home/$data"
    done
    cp -R "$home" reference
    developer_shell() {
        env -i HOME="$account" PATH="$fresh/venv/bin:$fresh/checkout:/usr/bin:/bin" VIRTUAL_ENV="$fresh/venv" \
            PYTHONEXECUTABLE="$fresh/venv/bin/python" __PYVENV_LAUNCHER__="$fresh/venv/bin/python" \
            PYTHONPATH="$fresh/checkout" HANDS_HOME="$fresh/$home" "$@"
    }
    [[ "$(developer_shell "$bin/hands" --version)" == "$version" ]]
    developer_shell "$main" --setup-status >setup
    case "$home" in
        default/*) grep -Fq "$account/Library/Application Support/com.promptctl.hands/Data-" setup ;;
        custom/*) grep -Fq "$account/.hands" setup ;;
    esac
    developer_shell "$bin/hands-attention" finished full >settings
    developer_shell "$bin/hands-attention" | grep -q 'I tell each finished turn as it finishes'
    diff -r reference "$home"
    mv reference "$account/before"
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
