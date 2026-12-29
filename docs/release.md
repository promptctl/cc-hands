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
`MOCK_ANTHROPIC` (the test server). Use a desktop session for the automated
menu smoke check. Set `BUILD_DEVELOPER_DIR` if compiling
the dependencies with a different toolchain, such as
`/Library/Developer/CommandLineTools`. Keep Xcode selected for notarization.

## Cut a candidate

An agent with the Mac’s existing GitHub CLI and Git access runs the whole
release. The person trying Hands needs only **Hands.pkg**. No one has to
sign in to the GitHub website, select a run, or press a release button.

If hosted macOS capacity stalls, run the `master` push checks and Mac wheel
job in a disposable Apple silicon guest with a unique runner label. Require
approval for all external contributors on this repository before registering
the temporary runner. Hold outside workflow approvals until it is gone. Set
the repository variable `HANDS_MACOS_RUNNER` to the label before the next
`master` push. Check the runner assignment on that push and the wheel run.
Once the wheels are available, remove the runner and variable before
restoring the previous approval setting.

From a clean checkout of a master commit that passed the push run of
`test.yml`, choose a new version and run

```bash
export TAG=v1.2.3
scripts/release-mac.sh candidate
```

This **pushes a version tag**. The installer stays in a private draft.
The command [dispatches the wheel workflow](https://docs.github.com/en/rest/actions/workflows#create-a-workflow-dispatch-event)
on master and watches the returned run ID. The [workflow](../.github/workflows/release.yml)
checks that the tag points to a tested master commit and tests each wheel
with the locked constraints. The Mac downloads those exact inputs, signs,
notarizes, staples and checks Hands, then creates the draft. It downloads
the assets again through the authenticated GitHub CLI and prints the
verified installer path in Downloads.

Save the printed tag, revision, run ID and draft ID, plus the Apple submission
ID and the signing record at `build/release-$TAG-$RUN/SHA256SUMS`. The
installer folder also contains that independent record and `Hands.json`.
Keep them beyond the lifetime of the checkout. The build number is the
commit count at the tag. Check the terms and wheel inventory in
`Contents/Resources/Notices` against **Hands-sources.tar**. It includes
FFmpeg and static Opus inputs, PortAudio, libsndfile, GCC runtime build
materials, Python distribution, scripts, locks and notices. The native
inventory contains hashes from before signing. Resolve unexplained inputs
or missing terms before promotion.

### Resume without rebuilding

Use the printed `TAG` and `RUN` as exported variables. If the workflow is
still running, use `gh run watch "$RUN" --exit-status`. After a successful
run, `scripts/release-mac.sh sign` builds and checks the installer. If signing
already succeeded, use `scripts/release-mac.sh check` to repeat only its checks.
Use `scripts/release-mac.sh draft` to upload the checked files once. If a
transfer stops after draft creation, complete the missing assets with
`gh release upload "$TAG" <missing-file>` using the verified originals.
If the draft already exists and retrieval failed, skip creation and run
the download command below with `EXPECTED="$PWD/build/release-$TAG-$RUN/SHA256SUMS"`.

For an existing draft, including a Mac-only preview, use the signing Mac’s
tag and checksum record. A local tag is sufficient for this download.
Set `TEAM` and `PUBLISHER` as above. No signing keys or workflow run are
needed to retrieve a copy.

```bash
export TAG=v1.2.3
export EXPECTED=/absolute/path/to/saved/SHA256SUMS
scripts/release-mac.sh download
```

The verifier compares the manifest and every file, checks Developer ID,
notarization, Gatekeeper, native code, entitlements, CLI, wheel and sources,
then compares the regenerated build report with **Hands.json**.

## Automated release checks

The exact revision must pass `test.yml`, including both sides of the phone
pairing API contract. The provider runs with isolated dependencies. The
consumer sends the same declared interactions through the JavaScript the
phone uses. The [testing guide](testing.md) describes the separate WebRTC
smoke coverage.

Before writing the signing manifest, the release script checks the shipped
launcher and CLI, runs the installer scripts in an isolated target, and
checks the native setup handoff. It exercises install, failed upgrade,
repair, rollback and return to development. A small packaged smoke check
exercises the assembled menu and voice path with controlled speech and a
test server.

Keep an earlier compatible installer signed by the same publisher for
recovery, with its revision, package digest and data format. Use the
device scenarios in ticket 27 to investigate changes or reports involving
physical microphones, macOS permissions, real accounts or phone networks.

## Promote the verified draft

Run promotion after the automated checks pass for the exact revision and
signed files. Keep the README preview until the public path works.

Use the same clean tagged checkout, `TAG`, `TEAM` and `PUBLISHER`. Set
`RUN` and `DRAFT` to the recorded numeric IDs and `EXPECTED` to the
independent checksum file for the accepted download. If reconstructing the
checkout, restore the saved signing record at
`build/release-$TAG-$RUN/SHA256SUMS`. Check that the draft opens with the
versioned installer link and that its source and checksum links use the
same tag. Read the notes with `gh release view "$TAG" --json body --jq .body`.

```bash
scripts/release-mac.sh publish
```

The script checks the tag and successful runs, compares the saved records,
and downloads and verifies the full distribution again. It requires the
Mac wheel, both Linux wheels and constraints. It [publishes the identified
draft](https://docs.github.com/en/rest/releases/releases#update-a-release)
as Latest, then downloads all eight files over the unauthenticated
versioned URLs and verifies them against the signing record.

If publication succeeded and public download verification was interrupted,
resume the download check using the same `TAG`, `TEAM`, `PUBLISHER` and
`EXPECTED`.

```bash
scripts/release-mac.sh public
```

Once the public check passes, link the versioned installer from the README
and state its macOS floor. Keep the walkthrough and separate contributor
setup. Record the public URL, draft ID, run, full revision and digests in
the release ticket. A repair needs a new version and fresh verification.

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
  installer with its digest, matching sources and
  [rollback steps](setup-gaps.md#update-repair-or-remove-hands).
- **Later installers.** Recheck the earlier public version with `public`
  and its saved record, then verify compatibility with current data.
  Run `gh release edit "$GOOD_TAG" --latest` and restore
  its versioned link. If none works, use the preview route.

Check that the repository links point to the verified recovery installer
or preview setup. Record the result and verify the affected behavior before
promoting another package.
