# From a tested tag to a Hands installer

This guide is for the release operator. The [workflow](../.github/workflows/release.yml)
ends with an unpublished GitHub draft. A rehearsal installer belongs on
a test machine only.

## Prepare the release environment

1. Record the phone operator, production zone and [service checks](phone-service.md).
   Use a new installation to exercise issuance and another to retry while
   the first order is in flight. Check renewals, recovery after an outage
   and the oldest supported client before switching a deployment. Record
   provider limits, expected enrollment and the cost of keeping the service
   available. Keep the earlier clients' endpoint, DNS and ACME state in place.
2. Restrict the GitHub runner group `hands-release` to
   `promptctl/cc-hands/.github/workflows/release.yml@refs/heads/master`.
   Restrict the `hands-release` environment to master. Use a fresh
   Apple silicon Mac with a signed-in disposable desktop, an APFS volume
   and no development instance running. Keep signing identities off shared
   runners. Discard the runner and its caches after the job.
3. Install the current Apple build and notarization tools, Python 3.12,
   Go 1.26 or later, uv and pkg-config on the runner. Provide the Developer ID
   Application and Installer identities for one team in its keychain, plus
   the saved notarytool profile. Set these environment variables in GitHub.

   | Variable | Value |
   | --- | --- |
   | `APPLE_TEAM`, `APPLE_PUBLISHER` | Team ID and publisher as shown in both certificates |
   | `NOTARY_PROFILE` | Name of the local profile |
   | `HANDS_PHONE_ZONE` | Deployed lowercase DNS zone |
   | `PHONE_OPERATOR`, `PHONE_EVIDENCE` | Responsible operator and reference to the dated service results |

   Supply absolute paths on the runner for `SPEECH_CACHE` (the verified
   speech data directory), `PINNED_CLAUDE` (the app's supported Claude Code)
   and `MOCK_ANTHROPIC` (the test server executable). Use test credentials only.

## Build once

From the repository, dispatch the workflow for an existing tag, for
example with `gh workflow run release.yml --ref master -f tag=v1.2.3`.
Use the actual release version throughout. The commit must belong to
master and have a successful master push run of `test.yml`.

The three wheel jobs install their own output with the locked constraints.
The [Mac job](../scripts/release-mac.sh) takes that exact Mac wheel and
checks the operator route with a new key before signing. This consumes
a real certificate. A missing operator record, failed probe, identity
mismatch, rejected submission or failed install check stops the draft.
An upload interrupted after draft creation can leave an incomplete draft.
Keep that draft unpublished.

Save the successful run URL, revision, notary submission ID and checksum
table separately. The build number is the full Git commit count. The
`Hands.json` report lists the signed payload's hashes and minimum macOS.
The build inventory in `Contents/Resources/Notices/native.tsv` records
hashes **before** signing. Inspect the package terms, wheel inventory and
source record alongside `Hands-sources.tar`. It includes the pinned
FFmpeg and static Opus inputs, PortAudio, libsndfile, GCC runtime build
materials, Python distribution, scripts, dependency locks and notices.
Resolve missing terms or unexplained inputs before promotion.

## Verify a browser download independently

Use a separate verification Mac with the tagged checkout, Apple tools,
Python 3.12 and GitHub CLI. In the successful `release` run on master, save
the run ID (`RUN`), tested tag (`TAG`), full **tested commit** (`REVISION`),
and installer and source hashes (`CANDIDATE_SHA256`, `SOURCES_SHA256`).
The dispatch itself can be newer than the tested commit. Use the operator
and signing values above. Keep this evidence outside the download folder.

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
gh run download "$RUN" --name release-checksums --dir "$work/run"
expected="$work/run/SHA256SUMS"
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
  --publisher "$APPLE_PUBLISHER" --team "$APPLE_TEAM" --sha256 "$CANDIDATE_SHA256" \
  --version "${TAG#v}" --revision "$REVISION" --number "$(git rev-list --count HEAD)" \
  --zone "$HANDS_PHONE_ZONE" --wheel "$DOWNLOAD"/*macosx*arm64.whl \
  --sources "$DOWNLOAD/Hands-sources.tar" --expanded "$work/expanded" --report "$work/Hands.json"
cmp "$work/Hands.json" "$DOWNLOAD/Hands.json"
```

The verifier checks the package signature, staple, Gatekeeper assessment,
nested code, microphone entitlement, installed CLI, wheel and companion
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
Check the [phone service](phone-service.md) twice, once with a new
installation and once with a still-valid address. An existing phone can
keep working during an enrollment outage.

Read the draft as a visitor. The first link should offer **Hands.pkg** for
the right macOS version. Check the commit, checksum and source links.
Each download must contain `/releases/download/$TAG/` with the actual tag.
Retain the run artifact and the downloaded files beyond Actions retention.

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
2. Open that browser download on a clean Mac. Complete setup, sign in,
   fetch speech data, hear the session name, correct the Shop draft, send
   once and hear the answer. Check the terminal and `hands recall`.
   Use the same download to upgrade the earlier installation. Confirm
   settings, sign-in, live sessions and return to development. Check fresh
   phone pairing and a previously configured Mac on ordinary Wi-Fi.
3. If those steps pass, remove the README preview, link the versioned
   package and state the verified macOS floor. Keep the walkthrough and
   **Check setup** help. Describe **Project Terminal…** alongside development,
   the data folder shown in the voice check and the phone privacy details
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
- **Phone service.** Keep the endpoint, DNS records and certificate
  renewal state for installed builds. Recover the operator service separately
  and verify new enrollment as well as a still-valid route.

Check the landing page, Releases and the failed release link in the same
browser and a signed-out session. Verify where each sends a new visitor
and what someone with Hands installed can do. Record the result and hold
the next promotion until the affected journeys pass.
