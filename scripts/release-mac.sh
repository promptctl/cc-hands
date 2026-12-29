#!/bin/bash
# Build locally with Apple credentials. Keep a signed output for retries of the checks and transfer.
set -euo pipefail
cd "$(dirname "$0")/.."
case ${1:-} in
    candidate|sign|check|draft|download|publish|public|verify) ;;
    *) echo "Usage: $0 candidate|sign|check|draft|download|publish|public|verify" >&2; exit 2 ;;
esac
: "${TAG:?}" "${TEAM:?}" "${PUBLISHER:?}"
export UV_CONCURRENT_BUILDS=2 GOMAXPROCS=3 RAYON_NUM_THREADS=3
export GH_REPO=promptctl/cc-hands GH_PROMPT_DISABLED=1 GIT_TERMINAL_PROMPT=0
if [[ "$1" == download || "$1" == verify || "$1" == public ]]; then
    : "${EXPECTED:?Use the SHA256SUMS saved before upload}"
    revision=$(git rev-parse --verify "refs/tags/$TAG^{commit}")
    number=$(git rev-list --count "$revision")
    if [[ "$1" == verify ]]; then
        exec python3.12 scripts/release_draft.py "$revision" "$number" "$EXPECTED" --verify "${2:?Supply the download directory}"
    fi
    if [[ "$1" == public ]]; then
        exec python3.12 scripts/release_draft.py "$revision" "$number" "$EXPECTED" --public
    fi
    exec python3.12 scripts/release_draft.py "$revision" "$number" "$EXPECTED"
fi

revision=$(git rev-parse HEAD)
git diff --exit-code HEAD --quiet
tested=$(gh run list --workflow test.yml --event push --branch master --commit "$revision" \
    --status success --limit 1 --json headSha --jq '.[0].headSha')
version=$(python3.12 scripts/candidate.py "$TAG" "$revision" "$tested")
if [[ "$1" == candidate ]]; then
    : "${PROFILE:?}" "${SPEECH_CACHE:?}" "${PINNED_CLAUDE:?}" "${MOCK_ANTHROPIC:?}"
    git show-ref --verify --quiet "refs/tags/$TAG" || git tag "$TAG" "$revision"
fi
[[ "$(git rev-parse --verify "refs/tags/$TAG^{commit}")" == "$revision" ]] || {
    echo "$TAG does not point to $revision." >&2
    exit 1
}
if [[ "$1" == candidate ]]; then
    git push origin "refs/tags/$TAG"
    # [LAW:no-ambient-temporal-coupling] Watch this dispatch even when another release starts at the same time.
    RUN=$(gh api --method POST "repos/$GH_REPO/actions/workflows/release.yml/dispatches" \
        -H "X-GitHub-Api-Version: 2026-03-10" -f ref=master -f "inputs[tag]=$TAG" --jq '.workflow_run_id // empty')
    : "${RUN:?GitHub did not return the release run ID}"
    export RUN
    echo "TAG=$TAG RUN=$RUN REVISION=$revision"
    gh run watch "$RUN" --exit-status
    scripts/release-mac.sh sign
    exec scripts/release-mac.sh draft
fi

: "${RUN:?}"
remote=$(gh api "repos/$GH_REPO/commits/$TAG" --jq .sha)
[[ "$remote" == "$revision" ]] || {
    echo "GitHub resolves $TAG to $remote, expected $revision." >&2
    exit 1
}
result=$(gh run view "$RUN" --json workflowName,headBranch,conclusion \
    --jq '[.workflowName,.headBranch,.conclusion] | join(" ")')
[[ "$result" == "release master success" ]] || {
    echo "Expected a successful release run on master. Run $RUN returned '$result'." >&2
    exit 1
}

work="$PWD/build/release-$TAG-$RUN"
out="$work/assets"
number=$(git rev-list --count HEAD)
identity=(--team "$TEAM" --publisher "$PUBLISHER" --version "$version" --revision "$revision" --number "$number")
if [[ "$1" == publish ]]; then
    : "${DRAFT:?Use the validated draft ID}" "${EXPECTED:?Use the accepted SHA256SUMS}"
    cmp "$EXPECTED" "$work/SHA256SUMS"
    python3.12 scripts/release_draft.py "$revision" "$number" "$EXPECTED" --publish "$DRAFT"
    exec python3.12 scripts/release_draft.py "$revision" "$number" "$EXPECTED" --public
fi
if [[ "$1" != draft ]]; then
    : "${SPEECH_CACHE:?}" "${PINNED_CLAUDE:?}" "${MOCK_ANTHROPIC:?}"
fi
case ${1:-} in
    sign)
        : "${PROFILE:?}"
        mkdir -p "$work"
        [[ ! -e "$out" ]] || { echo "Already signed. Use check or draft." >&2; exit 1; }
        inputs=$(mktemp -d "$work/inputs.XXXXXXXX")
        # [LAW:one-source-of-truth] The wheel jobs name their outputs with the tested commit,
        # which can be older than the dispatch's own SHA.
        for artifact in wheel-ubuntu-24.04 wheel-ubuntu-24.04-arm constraints; do
            gh run download "$RUN" --name "$artifact-$revision" --dir "$inputs"
        done
        [[ -f "$inputs/constraints.txt" ]]
        (
            if [[ -n ${BUILD_DEVELOPER_DIR:-} ]]; then
                export DEVELOPER_DIR="$BUILD_DEVELOPER_DIR"
                export PATH="$DEVELOPER_DIR/usr/bin:$PATH"
                SDKROOT=$(xcrun --sdk macosx --show-sdk-path)
                export SDKROOT
            fi
            # [LAW:no-ambient-temporal-coupling] Rebuild native helpers that checkout may have removed or left from another tag.
            uv sync --locked --reinstall-package hands
            # [LAW:effects-at-boundaries] The signing Mac gates its signed output on the full native source checks.
            time -p env CI=true make check-unit SHARD=1/1
            python3.12 tests/costs.py .pytest_cache/check-unit-log.jsonl > "$work/native-unit-costs.txt"
            CI=true make check-types check-native-adapters
            uv build --wheel --out-dir "$inputs"
            wheels=("$inputs"/*.whl)
            [[ ${#wheels[@]} == 3 ]]
            wheel=("$inputs"/*macosx*arm64.whl)
            [[ ${#wheel[@]} == 1 && -f "${wheel[0]}" ]]
            scripts/verify-wheel.sh "${wheel[0]}" "$inputs/constraints.txt" "$version"
            scripts/build-mac-app.sh "${wheel[0]}"
        )
        wheel=("$inputs"/*macosx*arm64.whl)
        python3.12 scripts/macpkg.py release dist/Hands.app "${identity[@]}" --wheel "${wheel[0]}" \
            --sources dist/Hands-sources.tar --notary-profile "$PROFILE"
        mv dist/candidate/Hands.pkg dist/Hands-sources.tar "$inputs/"
        (cd "$inputs" && shasum -a 256 Hands.pkg Hands-sources.tar *.whl constraints.txt) > "$work/inputs.sha256"
        mv "$inputs" "$out"
        ;;
    check|draft)
        (cd "$out" && shasum -a 256 --check "$work/inputs.sha256")
        ;;
esac

if [[ "$1" == draft ]]; then
    # No rebuild on retry. The completed checks bound the report and every asset to this exact package.
    (cd "$out" && shasum -a 256 --check "$work/SHA256SUMS")
    python3.12 scripts/release_notes.py "$TAG" "$revision" "$out" > "$work/introduction.txt"
    # [LAW:one-source-of-truth] Transfer exactly the files checked above, even after a retry.
    assets=("$work/SHA256SUMS")
    while read -r _ file; do
        assets+=("$out/$file")
    done < "$work/SHA256SUMS"
    gh release create "$TAG" --draft --verify-tag --target "$revision" --title "Hands $version" --notes-file "$work/introduction.txt" \
        "${assets[@]}"
    exec python3.12 scripts/release_draft.py "$revision" "$number" "$work/SHA256SUMS"
fi

rm -f "$work/SHA256SUMS"
scratch=$(mktemp -d "$work/check.XXXXXXXX")
trap 'rm -rf "$scratch"' EXIT
sha=$(awk '$2 == "Hands.pkg" { print $1 }' "$work/inputs.sha256")
python3.12 scripts/macpkg.py verify "$out/Hands.pkg" "${identity[@]}" --wheel "$out"/*macosx*arm64.whl \
    --sources "$out/Hands-sources.tar" --sha256 "$sha" --expanded "$scratch/expanded" --report "$scratch/Hands.json"
app="$scratch/expanded/local.pkg/Payload/Hands.app"
runtime="$app/Contents/Resources/runtime"
account=$(mktemp -d "$scratch/home.XXXXXXXX")
isolated() {
    env -i HOME="$account" CFFIXED_USER_HOME="$account" PATH="/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin" \
        OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 /usr/bin/sandbox-exec -f tests/offline.sb "$@"
}
# [LAW:one-source-of-truth] Probe the signed launcher against the same independent Git build as the installer.
isolated "$app/Contents/MacOS/Hands" --check-install "$number"
isolated "$app/Contents/MacOS/Hands" --setup-status
isolated "$runtime/bin/python3.12" -IB scripts/verify-mac-discovery.py "$PINNED_CLAUDE" "$MOCK_ANTHROPIC"
isolated "$runtime/bin/python3.12" -IB scripts/verify-mac-commands.py
python3.12 scripts/verify-mac-speech.py "$app" --from-cache "$SPEECH_CACHE"
"$runtime/bin/python3.12" -EsB scripts/verify-mac-pkg.py "$out/Hands.pkg"
clang -arch arm64 -fobjc-arc -Werror -framework AppKit -framework AVFoundation -framework CoreServices \
    -o "$scratch/check-menu" scripts/verify-mac-menu.m
"$scratch/check-menu"
scripts/verify-mac-lifecycle.sh "$app" "$SPEECH_CACHE" "$PINNED_CLAUDE" "$MOCK_ANTHROPIC"

mv "$scratch/Hands.json" "$out/"
(cd "$out" && shasum -a 256 --check "$work/inputs.sha256" && shasum -a 256 Hands.json > "$scratch/report.sha256")
cat "$work/inputs.sha256" "$scratch/report.sha256" > "$scratch/SHA256SUMS"
mv "$scratch/SHA256SUMS" "$work/"
printf 'Checked %s %s  Hands.pkg\n' "$revision" "$sha"
