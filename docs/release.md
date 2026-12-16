# From a tested commit to a Hands installer

GitHub builds and checks the wheels. The [release script](../scripts/release-mac.sh)
runs on an Apple silicon Mac and uploads a draft. Only the last promotion
step makes the installer public.

## Prepare the Mac

Use a full checkout with tags, Xcode and its notarization tools, Python
3.12, Go 1.26 or later, uv, pkg-config and an authenticated GitHub CLI.
Use a matching Developer ID Application and Installer pair in the local
Keychain. Check them with `security find-identity -v`. Export `TEAM`
and `PUBLISHER` from those identities and `PROFILE` with the name of
the saved notarytool profile. Keep the credentials on this Mac.

Export absolute paths for `SPEECH_CACHE` (a rehearsal’s speech data
directory), `PINNED_CLAUDE` (the supported Claude Code binary) and
`MOCK_ANTHROPIC` (the test server). Use controlled accounts and a desktop
session for one menu smoke check. Set `BUILD_DEVELOPER_DIR` if compiling
the dependencies with a different toolchain, such as
`/Library/Developer/CommandLineTools`. Keep Xcode selected for notarization.

## Build once

Use a version tag on a master commit that passed the push run of
`test.yml`. The [workflow](../.github/workflows/release.yml) checks
that revision, installs and runs each wheel, and attaches the locked
constraints. Run these commands from a clean checkout of that tag.

```bash
export TAG=v1.2.3
gh workflow run release.yml --ref master -f tag="$TAG"
gh run list --workflow release.yml --limit 3
# Set RUN to the dispatch ID for this tag.
gh run watch "$RUN" --exit-status
export RUN
scripts/release-mac.sh sign
```

The Mac downloads the outputs labeled with the tagged commit, builds
Hands.app using that Mac wheel, signs the app and installer, submits
the installer to Apple and staples the ticket. It checks the signed
payload, launcher, speech, session discovery, commands, installation
recovery and a menu-to-voice turn. If a check needs repeating after
signing, run `scripts/release-mac.sh check` on those same bytes.

The local record is `build/release-$TAG-$RUN/SHA256SUMS`. Keep a copy
outside the upload and download folders. Save the commit, tag, run URL
and Apple submission ID alongside it. Inspect the inventory below before
preparing the unpublished draft.

```bash
export REVISION="$(git rev-parse HEAD)"
expected="$PWD/build/release-$TAG-$RUN/SHA256SUMS"
export CANDIDATE_SHA256="$(awk '$2 == "Hands.pkg" {print $1}' "$expected")"
export SOURCES_SHA256="$(awk '$2 == "Hands-sources.tar" {print $1}' "$expected")"
scripts/release-mac.sh draft
```

The draft command checks the saved digests before upload and again on
the files fetched through the GitHub CLI. If a transfer stops mid-upload,
keep the draft unpublished and complete it with the verified originals.

The build number is the full Git commit count. The
`Hands.json` report lists the signed payload's hashes and minimum macOS.
The build inventory in `Contents/Resources/Notices/native.tsv` records
hashes **before** signing. Inspect the package terms, wheel inventory and
source record alongside `Hands-sources.tar`. It includes the pinned
FFmpeg and static Opus inputs, PortAudio, libsndfile, GCC runtime build
materials, Python distribution, scripts, dependency locks and notices.
Resolve missing terms or unexplained inputs before promotion.

## Verify a browser download independently

On the verification Mac, use the tagged checkout, Apple tools, Python 3.12
and GitHub CLI. Copy the signing Mac’s saved checksum record independently
of GitHub and set the Bash variable `expected` to its absolute path.
Bring the signing record’s run ID (RUN), tag (TAG), full application
commit (REVISION), issuer (PUBLISHER) and team ID (TEAM) into this shell.
The Actions run supplies the wheels. The signing Mac records the installer
and source hashes. Keep that record outside the browser download folder.

Open the unpublished draft with authorized release access. Record its ID
and URL. Use a browser to download all eight attached files to an empty
directory (`DOWNLOAD`, absolute path). Keep quarantine. Ignore GitHub’s
two automatic source snapshots. The matching sources for Hands.pkg are in
**Hands-sources.tar**. Run the following in Bash from the tagged checkout.

```bash
set -euo pipefail
export GH_REPO=promptctl/cc-hands
test "$(gh run view "$RUN" --json workflowName,headBranch,conclusion \
  --jq '[.workflowName,.headBranch,.conclusion] | join(" ")')" = "release master success"
work=$(mktemp -d)
test -s "$expected"
CANDIDATE_SHA256="$(awk '$2 == "Hands.pkg" {print $1}' "$expected")"
SOURCES_SHA256="$(awk '$2 == "Hands-sources.tar" {print $1}' "$expected")"
draft=$(gh release view "$TAG" --json databaseId,isDraft --jq 'select(.isDraft) | .databaseId')
test -n "$draft"
echo "Draft $draft"
test "$(git rev-parse HEAD)" = "$REVISION"
test "$(git rev-parse "$TAG^{commit}")" = "$REVISION"
check_download() {
  cmp "$expected" "$1/SHA256SUMS"
  (cd "$1" && shasum -a 256 -c "$expected")
  grep -Fx "$CANDIDATE_SHA256  Hands.pkg" "$expected"
  grep -Fx "$SOURCES_SHA256  Hands-sources.tar" "$expected"
}
check_download "$DOWNLOAD"
python3.12 scripts/macpkg.py verify "$DOWNLOAD/Hands.pkg" \
  --publisher "$PUBLISHER" --team "$TEAM" --sha256 "$CANDIDATE_SHA256" \
  --version "${TAG#v}" --revision "$REVISION" --number "$(git rev-list --count HEAD)" \
  --wheel "$DOWNLOAD"/*macosx*arm64.whl \
  --sources "$DOWNLOAD/Hands-sources.tar" --expanded "$work/expanded" --report "$work/Hands.json"
cmp "$work/Hands.json" "$DOWNLOAD/Hands.json"
```

The verifier checks the package signature, staple, Gatekeeper assessment,
nested code, speech runtime permissions, microphone entitlement, CLI, wheel and companion
archive. It expands a separate copy. Leave the browser download intact
for the clean and upgrade Macs. Record the run, draft ID and URL, tag,
commit, package and source digests, Mac and browser versions and actual
first-use results on ticket 27.

For an upgrade, retain an earlier compatible installer signed by the
same publisher. Record its revision, package digest and data format.
Before the first public installer, use an earlier verified private build
from this release process. A wheel or a relabeled copy of the incoming
app cannot prove upgrade compatibility. Install that baseline, personalize
it and keep real project sessions open for the update. Check a failed
handoff, return to the baseline CLI and a successful retry.

The installer rehearsal uses a temporary startup volume and substitutes
the console session. The voice smoke check re-signs a copy to inject
sample sound. Neither establishes Finder launch, permission ownership,
a real account, physical audio or an ordinary phone connection.

## Promote the verified draft

Keep the preview while checking availability. Stop here unless **ticket 27
passed** for this exact run, tag, commit, draft ID, installer and source
digests. Confirm the recorded earlier installer is available for recovery.
Record the direct Wi-Fi and available Tailscale results with the candidate.

Read the draft as a visitor. The first link should offer **Hands.pkg** for
the right macOS version. Check the commit, checksum and source links.
Each download must contain `/releases/download/$TAG/` with the actual tag.
Retain the signing record and the downloaded files beyond Actions retention.

Immediately before publication, use the same shell and the values from
the accepted record. If resuming on another machine, repeat the independent
download checks above and compare the draft ID with the one on 27.

```bash
test "$(gh api "repos/$GH_REPO/commits/$TAG" --jq .sha)" = "$REVISION"
test "$(gh release view "$TAG" --json databaseId,isDraft \
  --jq 'select(.isDraft) | .databaseId')" = "$draft"
gh release download "$TAG" --dir "$work/current"
check_download "$work/current"
```

Only after every check passes, [publish that draft](https://cli.github.com/manual/gh_release_edit)
with `gh release edit "$TAG" --draft=false --latest`. Keep its tag and
assets. A repair needs a new version and fresh verification. A browser
can serve an older download if bytes are replaced at the same address.

## Start at the public repository

1. Signed out, open [Hands](https://github.com/promptctl/cc-hands), follow
   **Releases**, check **Latest** and follow **Download Hands.pkg**.
   Check the versioned URL and save the public assets in a fresh directory.
   Run `check_download "$PUBLIC_DOWNLOAD"` and repeat the package and
   report verification above with the new directory and a fresh expansion.
2. Open that browser download on a clean Mac. Open Settings, sign in,
   fetch speech data, grant access and start voice. Press ⌘Q. Check that
   the hand stays, the Dock icon disappears and the terminal keeps focus.
   Ask which sessions are open, hear the session name, correct the Shop draft, send
   once and hear the answer. Check the terminal and `hands recall`.
   Use the same download to upgrade the earlier installation. Confirm
   settings, sign-in, live sessions and return to development. Check fresh
   phone pairing and a previously configured Mac on ordinary Wi-Fi.
3. If those steps pass, remove the README preview, link the versioned
   package and state the verified macOS floor. Keep the walkthrough and
   **How to use Hands** help. Describe the project command alongside
   development, the app data folder and the phone privacy details
   from the release. Retire resolved [setup gaps](setup-gaps.md). Keep
   source setup clearly separate for contributors. Visit the landing page
   again to check the final links.
4. Record the public release URL, draft ID, run, full revision, digests,
   machines and redacted observations for install, update and both phone
   paths in the epic. Close only after the public route works.

## Withdraw a broken release

Before publication, leave a failed candidate in draft. After publication,
restore the preview and remove the failed download link immediately. Put
**Withdrawn — do not install** in the failed release title. Replace its
download invitation with the affected version, symptoms and verified
recovery instructions. Save that notice as `notice.txt` and run

```bash
gh release edit "$TAG" --title "Withdrawn — do not install Hands ${TAG#v}" \
  --notes-file notice.txt --prerelease --latest=false
```

This changes the recommendation. Old direct links can still work.
[GitHub immutable releases](https://docs.github.com/en/code-security/concepts/supply-chain-security/immutable-releases)
allow title, notes and status changes while preserving the tag and files.

- **First installer.** Keep or restore the preview and
  [manual setup](setup-gaps.md#using-the-current-code-on-a-mac). v0.2.0
  has a wheel and constraints only. For people already running Hands,
  provide access to the separately verified, compatible same-publisher
  installer from 27 with its digest, matching sources and
  [rollback steps](setup-gaps.md#update-repair-or-remove-hands).
- **Later installers.** Recheck the earlier public version against its
  saved run, verify compatibility with current data and repeat the visitor
  check. Only then run `gh release edit "$GOOD_TAG" --latest` and restore
  its versioned link. If none works, use the preview route.

Check the landing page, Releases and the failed release link in the same
browser and a signed-out session. Verify where each sends a new visitor
and what someone with Hands installed can do. Record the result and hold
the next promotion until the affected journeys pass.
