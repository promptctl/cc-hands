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
verified installer path in Downloads. Share that local path with the tester.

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
then compares the regenerated build report with **Hands.json**. Keep the
browser download and quarantine check for the public link below.

## Try the installer

1. Leave a Claude Code project open in your usual terminal. To upgrade,
   finish any draft or call and choose **✋ → Quit Hands**.
2. Open the downloaded **Hands.pkg**, finish Installer and open Hands in
   Applications. On upgrade, check that the account, voice and completed
   speech downloads carried over.
3. In **Claude Code**, choose **Refresh projects**. Check that the open
   project appears. Grant iTerm2 access if offered. If the plugin was just
   enabled in an existing session, run `/reload-plugins` there, send a
   prompt and refresh.
4. Start voice from **Home** if needed. Press **⌘Q**. Settings and the Dock
   icon should disappear while the hand stays in the menu bar. Hold the
   talk key (right Shift by default), ask “Which sessions are open?” and
   release. Compare the answer with your terminal.

Record the build and the first unexpected result. Ticket 27 tracks the
full live checks, including a clean Mac, permissions, delivery, phone and
upgrade. A temporary install and a voice smoke test with sample sound
cannot establish Finder launch, real accounts or physical audio.

For an upgrade, keep an earlier compatible installer signed by the same
publisher. Record its revision, package digest and data format. Before the
first public installer, use a verified private baseline. Install it,
personalize it and keep real project sessions open for the update. Check a
failed handoff, return to the baseline CLI and a successful retry.

## Promote the verified draft

The agent runs this separate command only after ticket 27 passes for the
exact package and sources. Check that the prior installer is available
for recovery. Keep the README preview until the public path works.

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
as Latest without rebuilding or replacing files. A repair needs a new
version and fresh verification. Browsers can cache a reused download URL.

## Start at the public repository

1. Signed out, open [Hands](https://github.com/promptctl/cc-hands), follow
   **Releases**, check **Latest** and follow **Download Hands.pkg**.
   Check the versioned URL and save the public assets in a fresh directory.
   Preserve quarantine. Download the eight assets into an empty directory
   and ignore GitHub’s generated source snapshots. Compare the public
   files with the accepted record from the release checkout.

   ```bash
   scripts/release-mac.sh verify /absolute/path/to/browser/downloads
   ```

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
