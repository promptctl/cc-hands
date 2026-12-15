#!/bin/bash
# Run only in the protected release job on an ephemeral Mac with an active desktop.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${TAG:?}" "${REVISION:?}" "${TEAM:?}" "${PUBLISHER:?}" "${PROFILE:?}"
: "${HANDS_PHONE_ZONE:?}" "${PHONE_OPERATOR:?}" "${PHONE_EVIDENCE:?}"
: "${SPEECH_CACHE:?}" "${PINNED_CLAUDE:?}" "${MOCK_ANTHROPIC:?}"
[[ "$(git rev-parse HEAD)" == "$REVISION" ]]
[[ "$(git rev-parse --verify "refs/tags/$TAG^{commit}")" == "$REVISION" ]]
git diff --exit-code HEAD --quiet
export UV_CACHE_DIR="$RUNNER_TEMP/uv" GOCACHE="$RUNNER_TEMP/go" GOMODCACHE="$RUNNER_TEMP/modules"
export UV_CONCURRENT_BUILDS=2 GOMAXPROCS=3 RAYON_NUM_THREADS=3

wheel=(inputs/*.whl)
[[ "${#wheel[@]}" == 1 ]]
number=$(git rev-list --count HEAD)
identity=(--team "$TEAM" --publisher "$PUBLISHER" --version "${TAG#v}" --revision "$REVISION"
          --number "$number" --zone "$HANDS_PHONE_ZONE" --wheel "${wheel[0]}")
scripts/build-mac-app.sh "${wheel[0]}"
# Check the packaged phone listener with a new identity. The operator's independent
# evidence covers quota, older clients and recovery, which one order cannot prove.
dist/Hands.app/Contents/Resources/runtime/bin/python3.12 -IB scripts/verify-phone-service.py "$HANDS_PHONE_ZONE"
python3.12 scripts/macpkg.py release dist/Hands.app "${identity[@]}" --sources dist/Hands-sources.tar \
    --notary-profile "$PROFILE"

out="$PWD/dist/candidate"
mv dist/Hands-sources.tar "$out/"
sha=$(shasum -a 256 "$out/Hands.pkg" | awk '{ print $1 }')
python3.12 scripts/macpkg.py verify "$out/Hands.pkg" "${identity[@]}" --sources "$out/Hands-sources.tar" \
    --sha256 "$sha" --expanded "$RUNNER_TEMP/expanded" --report "$out/Hands.json"
app="$RUNNER_TEMP/expanded/local.pkg/Payload/Hands.app"
runtime="$app/Contents/Resources/runtime"
account=$(mktemp -d "$RUNNER_TEMP/home.XXXXXXXX")
isolated() {
    env -i HOME="$account" CFFIXED_USER_HOME="$account" PATH="/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin" \
        OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 /usr/bin/sandbox-exec -f tests/offline.sb "$@"
}
# Only the signed launcher binds the native permission functions used by the installer probe.
isolated "$app/Contents/MacOS/Hands" --check-install "$number"
isolated "$app/Contents/MacOS/Hands" --setup-status
isolated "$runtime/bin/python3.12" -IB scripts/verify-mac-discovery.py "$PINNED_CLAUDE" "$MOCK_ANTHROPIC"
isolated "$runtime/bin/python3.12" -IB scripts/verify-mac-commands.py
python3.12 scripts/verify-mac-speech.py "$app" --from-cache "$SPEECH_CACHE"
PYTHONDONTWRITEBYTECODE=1 "$runtime/bin/python3.12" -B scripts/verify-mac-pkg.py "$out/Hands.pkg"
clang -arch arm64 -fobjc-arc -Werror -framework AppKit -framework AVFoundation \
    -o "$RUNNER_TEMP/check-menu" scripts/verify-mac-menu.m
"$RUNNER_TEMP/check-menu"
scripts/verify-mac-lifecycle.sh "$app" "$SPEECH_CACHE" "$PINNED_CLAUDE" "$MOCK_ANTHROPIC"
printf 'Checked %s %s  Hands.pkg\n' "$REVISION" "$sha"
