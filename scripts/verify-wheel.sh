#!/bin/sh
# verify-wheel.sh WHEEL CONSTRAINTS VERSION: install the wheel as a stranger would, within the locked versions
# CONSTRAINTS names, with no Go and a fresh uv tool directory, and check that the hands it gives prints VERSION, the fritter inside its package runs a program, and install-fritter puts
# that fritter and its claude in the stranger's hands home, and the console script the plugin's attention skill runs,
# hands-attention, is on the stranger's PATH and runs hands. The stranger has Homebrew's portaudio, which PyAudio builds against.
set -eu
[ $# -eq 3 ] || { echo "verify-wheel: usage: verify-wheel.sh WHEEL CONSTRAINTS VERSION (given: $*)" >&2; exit 2; }
wheel=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
constraints=$(cd "$(dirname "$2")" && pwd)/$(basename "$2")
expected=$3
uv=$(command -v uv)
fresh=$(mktemp -d)
trap 'rm -rf "$fresh"' EXIT
# Mirror the system commands without Go when the runner's base image ships it.
system_path=/usr/bin:/bin
if PATH=$system_path command -v go >/dev/null 2>&1; then
  system_path="$fresh/system-bin"
  mkdir "$system_path"
  for executable in /usr/bin/* /bin/*; do
    name=${executable##*/}
    [ "$name" != go ] && [ -f "$executable" ] && [ -x "$executable" ] || continue
    [ -e "$system_path/$name" ] || ln -s "$executable" "$system_path/$name"
  done
fi
stranger_path="$fresh/bin:$system_path"
# Of this machine's environment, only how it reaches the network passes: its certificates and its proxy.
# Each passes as one word, whatever spaces or globs its value holds.
stranger() {
  for name in SSL_CERT_FILE SSL_CERT_DIR HTTPS_PROXY HTTP_PROXY https_proxy http_proxy NO_PROXY no_proxy; do
    value=$(printenv "$name") && set -- "$name=$value" "$@"
  done
  env -i HOME="$fresh/home" PATH="$stranger_path" UV_TOOL_DIR="$fresh/tools" UV_TOOL_BIN_DIR="$fresh/bin" UV_CACHE_DIR="$fresh/cache" UV_PYTHON_INSTALL_DIR="$fresh/python" "$@"
}
mkdir -p "$fresh/home"
stranger sh -c '! command -v go' >/dev/null || { echo "verify-wheel: go is still on the stranger's PATH" >&2; exit 1; }
# A Mac has its own Python, 3.9, which uv would otherwise take; hands needs 3.12, which uv fetches.
set -- --quiet --python 3.12 --constraints "$constraints" "$wheel"
case "$(uname -s)" in Linux) set -- --torch-backend cpu "$@" ;; esac
stranger "$uv" tool install "$@"
said=$(stranger hands --version)
[ "$said" = "hands $expected" ] || { echo "verify-wheel: hands --version said '$said', not 'hands $expected'" >&2; exit 1; }
if [ "$(uname -s)" = Darwin ]; then
  # Exercise the packaged library and weights under the installer's Python, outside the checkout.
  stranger "$fresh/tools/hands/bin/python" -I - <<'PYTHON'
from hands.voice.echo import EchoCanceller

room = EchoCanceller()
for step in range(4):
    room.add_reference(bytes(960), 24_000, 1, (), step * 0.020)
    result = room.cancel(bytes(640), 16_000, 1, step * 0.020)
    assert result is not None and len(result.audio) == 640
PYTHON
  stranger hands install-client
  app="$fresh/home/Applications/Hands Client.app"
  /usr/bin/codesign --verify --strict "$app"
  stranger "$fresh/tools/hands/bin/python" "$(dirname "$0")/verify-mac-client.py" "$app"
fi
# Where install-fritter copies from, as hands itself names it, so the check is of the path hands uses.
fritter=$(stranger "$fresh/tools/hands/bin/python" -c 'from hands.sessions.wrapper import PACKAGED; print(PACKAGED)')
# fritter puts its own terminal into raw mode, so it runs under script's pseudo-terminal. The program checks that
# fritter published its socket, and exits 7 so that fritter is seen handing the program's own exit code back.
set +e
stranger "$fresh/tools/hands/bin/python" -c 'import os, pty, sys; sys.exit(os.waitstatus_to_exitcode(pty.spawn(sys.argv[1:])))' \
  "$fritter" -- /bin/sh -c 'test -S "$FRITTER_SOCKET" || exit 1; exit 7' </dev/null >/dev/null
code=$?
set -e
[ "$code" = 7 ] || { echo "verify-wheel: the packaged fritter at $fritter exited $code, not the program's 7" >&2; exit 1; }
# The home's bin first on PATH, as the README has the stranger put it, so install-fritter finds its claude and exits 0.
# A later PATH= in env's arguments wins over stranger's own.
stranger PATH="$fresh/home/.hands/bin:$stranger_path" hands install-fritter >/dev/null
cmp -s "$fritter" "$fresh/home/.hands/bin/fritter" || { echo "verify-wheel: install-fritter did not copy the packaged fritter to the home's bin" >&2; exit 1; }
# What the plugin in this repository runs from PATH, as Claude Code finds it on the stranger's: the attention skill's
# command prints what is set. Its hooks run the OS's sh on a script in the plugin, and need nothing installed.
attended=$(stranger HANDS_HOME="$fresh/home/.hands" hands-attention)
case $attended in "Finished turns"*) ;; *) echo "verify-wheel: hands-attention said '$attended', not what is set" >&2; exit 1;; esac
echo "verify-wheel: $(basename "$wheel") installs without go, prints hands $expected, its fritter runs, install-fritter installs it, and the plugin's hands-attention runs"
