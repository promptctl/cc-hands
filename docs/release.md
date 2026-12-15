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

Use a separate verification Mac with the tagged checkout and Apple tools.
Download the draft assets into a new directory with a browser and retain
quarantine. Save the checksum table from the successful run as
`expected.sha256` outside that directory. Compare the downloaded
`SHA256SUMS` with it. Set `DOWNLOAD` to the absolute directory, `TAG`
to the tested tag, `REVISION` to the run's full commit, `CANDIDATE_SHA256`
to its package hash and use the operator and signing values above.

```bash
set -euo pipefail
test "$(git rev-parse HEAD)" = "$REVISION"
test "$(git rev-parse "$TAG^{commit}")" = "$REVISION"
cmp expected.sha256 "$DOWNLOAD/SHA256SUMS"
(cd "$DOWNLOAD" && shasum -a 256 -c SHA256SUMS)
work=$(mktemp -d)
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
for the clean and upgrade Macs. Record the tag, package digest, link,
Mac and browser versions and the actual first-use results on ticket 27.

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

## Keep recovery possible

Use a distinct tag and asset address for each release. Replacing bytes at
one URL can serve an older installer from the browser cache. Retain the
last working package, its checksums, matching source bundle and service
configuration. Promote the verified draft only after ticket 27 passes.
If a download or service fails, stop directing new visitors to it, verify
the last compatible installer again and follow the
[rollback instructions](setup-gaps.md#update-repair-or-remove-hands).
Keep the preview in place when there is no earlier working installer.
