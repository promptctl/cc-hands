#!/bin/bash
# Exercise only an isolated copy. The observer and test inputs never enter the distribution.
set -euo pipefail
[[ $# == 1 || $# == 4 ]] || { echo "usage: $0 Hands.app [speech-cache claude mock-anthropic]" >&2; exit 2; }
baseline=$(cd "$1" && pwd -P)
shift
driver=verify-mac-lifecycle.py
if [[ $# == 3 ]]; then
    driver=rehearsal_desk.py
    set -- "$(realpath "$1")" "$(realpath "$2")" "$(realpath "$3")"
fi
cd "$(dirname "$0")/.."
codesign --verify --strict "$baseline"
mkdir -p build
stage=$(mktemp -d "$PWD/build/lifecycle.XXXXXXXX")
trap 'rm -rf "$stage"' EXIT
app="$stage/Hands.app"
cp -cR "$baseline" "$app"
site="$app/Contents/Resources/runtime/lib/python3.12/site-packages/hands/daemon"
mv "$site/desktop.py" "$site/installed_guide.py"
cp scripts/verify-mac-lifecycle.py "$site/desktop.py"
cp scripts/rehearsal_desk.py "$site/../../rehearsal_desk.py"
clang -arch arm64 -fobjc-arc -dynamiclib -framework AppKit -o "$app/Contents/MacOS/Observe.dylib" scripts/observe-hand.m
codesign --force --sign - "$app/Contents/MacOS/Observe.dylib"
codesign --force --sign - --entitlements mac-app/Hands.entitlements "$app"
env -i HOME="$stage" CFFIXED_USER_HOME="$stage" PATH=/usr/bin:/bin \
    /usr/bin/sandbox-exec -f tests/offline.sb "$baseline/Contents/Resources/runtime/bin/python3.12" \
    -IB "scripts/$driver" "$app" "$@"
