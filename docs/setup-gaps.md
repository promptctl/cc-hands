# What it takes to deliver the Hands quickstart

The [README](../README.md) describes the intended Mac experience. **There is
no public Hands.pkg yet.** [Release v0.2.0](https://github.com/promptctl/cc-hands/releases/tag/v0.2.0)
contains a Python wheel and a constraints file. The source tree has since
gained features that the release predates. The notes below describe the
source tree as of December 15, 2026.

## Using the current code on a Mac

Use these steps for a development checkout. The checkout has its own
settings and login under `~/.hands` by default. Only one voice service
can use the microphone and talk key at a time.

1. On an Apple silicon Mac, start with native Claude Code, a working Claude
   login, Apple’s Command Line Tools and Homebrew. Use Go 1.26 or later.
   If you need the build and audio dependencies, run
   `brew install go uv portaudio tmux`.
2. In the root of a checkout of `promptctl/cc-hands`, run

   ```sh
   uv sync --locked --python 3.12
   source .venv/bin/activate
   export PATH="$HOME/.hands/bin:$PATH"
   hands_plugin="$PWD/plugin"
   hands install-fritter
   ```

   In each new development terminal, repeat the `source`, `export` and
   `hands_plugin` lines from the checkout before changing directories.
3. Use Claude Code 2.1.308 or newer. Open a second terminal for your
   project and set it up as in step 2. The command in step 6 loads the
   checkout plugin just for that session. Projects you start by voice
   load it automatically. Your account’s plugin registrations stay in
   place.

4. Run `hands install-brain`, then `hands login`. Complete Claude Code’s
   first-run screens, sign in with your Claude plan and exit that setup
   session. For API billing, use `hands login --console` and select the
   matching option during sign-in.
5. Run `hands run` and keep that terminal open. Allow microphone access.
   If Hands stops for Input Monitoring, enable it for your terminal app in
   **System Settings → Privacy & Security → Input Monitoring**. Quit and reopen
   the terminal app. Repeat step 2’s three shell settings in both windows.
   Run `hands run` again and wait for the spoken startup message.
6. In the project terminal from step 3, change to your project directory
   and start the session.

   ```sh
   CLAUDE_CODE_PLUGIN_DIRS="$hands_plugin" claude
   ```

   Review any project trust prompt there. In another development shell,
   run `hands check -v`. Look for the project under **these are typed into**.
   Try the [first prompt](../README.md#send-your-first-prompt). Press `q`
   in the terminal running Hands to quit.

For a phone, run `hands phone` while Hands is running. Use the private QR
code only on a phone that can reach the address and trusts its certificate.
If the browser warns about the certificate, stay on the Mac for now.

## What still has to change

Each section pairs a promise in the guide with a way to check it on a real
installation. The first three are prerequisites for the first conversation.

### 1. Open one installer

The [release workflow](../.github/workflows/release.yml) prepares a draft
installer alongside the wheels. It still needs a protected Mac, authorized
signing and notarization, and a deployed phone address service.
The [wheel check](../scripts/verify-wheel.sh) already proves that the wheel
can run without Go, but starts with uv and PortAudio available. A source
install also builds a Go executable and a native launcher with Clang.
`hands install-client` creates [Hands Client](../src/hands/client/app.py),
which needs an existing hub. It cannot run the whole setup on a new Mac.
The [source updater](../src/hands/daemon/update.py) builds from `master`.
The installed app directs you to Hands.pkg instead.

#### Update, repair or remove Hands

Finish your draft and end any call. Choose **Quit Hands** from the hand
menu. Closing the window leaves voice running. Keep project terminals open.
Reopen Hands.pkg to update or repair, or open an earlier compatible package
to go back. The installer checks the staged runtime before switching apps.
The installer waits for the setup window to appear. If the new app stalls
before setup, the installer stops that launch and restores the previous
app after the process exits. If macOS can’t confirm that Hands stopped,
the installer leaves both copies in place. Quit Hands or restart the Mac
before retrying. Other running copies still block replacement.

Setup rechecks the Terminal connection. Choose **Review setup** if it
changed. A different plugin version may need **Repair connection**.
Apps with different data formats cannot replace one another. Sign-in,
settings, speech files and history stay in the selected home. A phone
needs a fresh code.

To remove an ordinary Terminal connection, choose **Check setup → Check
projects → Stop voice and review setup**. Continue to **Remove commands**,
then **Review plugin → Remove session plugin**. Hands leaves independently
managed or disabled plugins in place. If you used a separate test terminal,
close that window when you finish. Quit Hands and move Hands from Applications
to the Trash. Your local data stays on the Mac.

On an Apple silicon build machine with the tools in the manual route
and `pkg-config` (Homebrew `pkgconf`), run `scripts/build-mac-app.sh` to
create `dist/Hands.app`. The build fetches
pinned sources and packages the locked Python environment, PortAudio,
tmux, fritter and an audio build of FFmpeg with Opus. The bundle’s
`Contents/Resources/Notices` lists native images, package terms and
source archives. The build puts the matching downloads, scripts, notices
and toolchain record in `dist/Hands-sources.tar`. The build reads the minimum macOS version from the bundled
binaries (currently 15.2). The development signature is for local testing.
Run `scripts/verify-mac-app.sh dist/Hands.app` to check a relocated copy with
temporary accounts, including one with existing development data.

The first page lists the microphone and speakers without recording.
You can close setup and resume later. The app creates its own data folder
under `~/Library/Application Support/com.promptctl.hands/`. Setup shows
the location and remembers it across launches, repairs and updates.

**Upgrading a local prototype?** An early build could store app data
in `~/.hands`. If it did, the new app starts fresh. That folder may
contain data from more than one installation, so setup leaves it untouched.
Sign in again and complete setup in the new folder. Existing private
app folders keep their sign-in, preferences and history.

#### Rehearse installation on a build machine

After building the app, run these commands from the checkout.

```sh
uv run --locked python scripts/macpkg.py rehearse dist/Hands.app
dist/Hands.app/Contents/Resources/runtime/bin/python3.12 -EsB scripts/verify-mac-pkg.py build/rehearsal/Hands.pkg
```

The local package has no Developer ID Installer signature. Keep it off
the release page. The verifier asks Installer to evaluate the product,
expands the payload into a temporary folder and exercises replacement,
repair and rollback there. Use the same app that produced the package
so the verifier reads settings through that build’s Python runtime.
It simulates the login session and checks which copy setup would open.
The release job runs the signed app’s startup check. The authorization
dialog, privileged install and handoff into the login session still
need verification on a disposable Mac.

#### Verify a release build

Follow the [release guide](release.md) to check a tagged build and a
separate browser download. A local transfer verified the wheel, CLI,
entitlement, native inventory and source archives. The local installer
failed the Developer ID check as expected. Rehearsing an install inside a
temporary folder leaves macOS authorization and Finder handoff untested.

The public path still needs a normal download and double-click with
macOS protections on. Verify that setup opens as the signed-in user,
reopening the package leaves one working app, and the user can return
to an existing development installation without repairs.

#### Check speech without a microphone

After Claude answers, choose **Continue** and **Download speech**. A
fresh Mac needs about 4.61 GB for the current [speech files](../src/hands/voice/speechfiles.py).
Setup checks free space and shows the current download. Reopen Hands after
an interruption. It checks each completed file, keeps the good ones and
offers to download what’s missing. This step can resume without contacting
Claude or repeating the sign-in check. Choose **Check sign-in** on
the speech page to reconnect an expired account.

**Local speech is ready** means Hands recognized a built-in recording and
made a spoken reply without using your microphone or playing audio. The
check also exercises live transcription, turn detection, echo cancellation
and the Mac wake detector. Hands uses the public English voice Charles.
Other voices and the phone’s browser still need separate checks.

On the build machine, run
`uv run --locked python scripts/verify-mac-speech.py dist/Hands.app`
for an empty cache and a second launch with the network blocked. If the
model host is unreachable, add `--from-cache` followed by the data folder
from a previous rehearsal. This verifies the installed speech path offline.
Check the public downloads separately in the setup window.

**Ready when** a signed installer on a clean Mac supplies the runtime,
native Claude Code if needed, audio support, tmux and speech models. Show
download progress and offer a retry. Interrupt setup halfway, reopen the
installer, then install a newer version. A failed update should leave the
previous version usable. A successful one should preserve the account,
settings and a single working installation.

### 2. Connect a normal Claude Code session

Choose **Continue** after the audio check. Setup opens a temporary
login shell to see what a new Terminal window will run. It supports
Apple’s zsh and bash. If `claude` is missing, **Install Claude Code**
downloads a verified release for your account. If needed, **Set up
Terminal** adds `~/.local/bin` after the directories already searched
by your login shell. Setup shows which file it will change and checks
a fresh shell afterward. Close the window to decline either change.

Setup checks Anthropic’s signature before asking Claude Code for its
version and sign-in status. An alias or an unrelated program with the
same name needs attention before setup can continue. If a wrapper
already handles `claude`, setup checks the native command behind it
directly. It leaves the wrapper and its helper alone.
The first time you run `claude` in your project, sign in if prompted
and review the trust question there. The
[terminal rehearsal](../scripts/verify-mac-terminal.py) uses disposable
shells with controlled accounts. The real first sign-in and prompt
still need a clean Mac.

After the speech check, [Connect sessions](../src/hands/daemon/discovery.py)
asks permission to register the plugin bundled with this app. It uses the
ordinary Terminal account. No checkout is needed. Start a new session or use
`/reload-plugins` to pick it up. The plugin can report activity while Hands
is closed.

**Connect commands** asks before adding a guarded entry to your zsh or bash
login file. In a new window, `claude` starts your own Claude Code with a
[typing connection](../src/hands/sessions/wrapper.py). `hands recall` reads
this app’s history. **Remove commands** in setup restores the original
command search in new windows. The plugin still reports activity. A session
started before the change can become visible on reload. For typing, start
`claude` again in a new window, including inside tmux.

When your shell already has a wrapper, a `hands` command or an
enabled plugin, **Use a test terminal** opens a separate window for the
app’s commands and plugin. Other windows keep their current setup. The app
keeps its history and recordings under `audit/app` and `clips/app` within
its selected data folder.

The [plugin rehearsal](../scripts/verify-mac-discovery.py) runs real
Claude Code against a local test service and observes the submitted prompt
at the matching session hook. The [command rehearsal](../scripts/verify-mac-commands.py)
uses controlled interactive programs to inspect exactly which keys arrive in
two windows and an existing tmux pane. It holds a redraw after a keystroke,
moves the keyboard to another process, and checks ordinary login behavior
after disconnect. The app refuses a send when it can’t verify an empty
prompt. If you cancel keyboard input and Hands can’t verify that the prompt
was cleared, start a fresh session.

The rehearsals run the window command in disposable accounts. Opening
Terminal from Finder, personal sign-in and project trust still need a
live check on the release build.

**Ready when** an ordinary new terminal finds the correct `claude` and
`hands` without activation or PATH edits. Open two projects. Leave one
at the trust prompt and verify that Hands does not answer it for you.
After you accept it, Hands should name both sessions and deliver a
confirmed prompt only to the project you named. Check that an older,
unreachable session gets accurate recovery instructions.

### 3. Sign in and check the microphone

After checking Terminal, the development build of Hands.app offers
**Set up Claude for Hands**. It verifies a [private copy of Claude Code](../src/hands/brain/pinned.py).
Choose **Open sign-in** and follow Claude’s prompts in the temporary
Terminal window and browser. Review the request to trust the empty
Hands workspace. When you see Claude’s prompt, close that window and
choose **Check sign-in** in Hands.

[The guide](../src/hands/daemon/account.py) defaults to your Claude plan.
For an Anthropic Console account, choose **Use API billing** and select
Console in Claude’s window. Hands remembers your choice. You can switch
back with **Use Claude plan**.

Review the billing method, model and account details Claude reports before
choosing **Ask Claude**. This sends one short question. If the reported
account changes before you click, Hands shows the new choice for review.

[The packaged rehearsal](../scripts/verify-mac-account.py) uses the real
Claude Code release with a local test account and a simulated service.
The release still needs a live browser sign-in, model reply and recovery
from expiry. The command-line version still needs permissions for its
terminal and can [stop at Input Monitoring](../src/hands/daemon/cli.py).

#### Check your voice in the development app

Once Terminal is ready, choose **Continue** in Hands. Review what each
permission does before you allow it. Choose **Hands** for Microphone and
Input Monitoring. If you decline, choose **Open Settings** to change
your choice. Return to Hands and choose **Check again**. If macOS asks
you to quit, reopen Hands from Applications to resume the check.

Check the microphone and output names. **Sound settings** lets you
change your Mac’s devices and volume. Choose **Start check**, hold right
Shift by itself and wait for **Speak now**. Say a few words, then let
go. Hands plays the recording back on the output it showed you. Choose
**I heard myself** only if you heard the phrase clearly. Otherwise choose
**Try again**. This recording stays in memory until the check ends. It
never goes to Claude or your history.

The [installed rehearsal](../scripts/verify-mac-discovery.py) supplies
permission decisions, key events and sound at the device callbacks.
It checks the playback after both Terminal setup paths. The signed
release still needs a real permission prompt for each grant, a check
of the Settings panes and a round trip with the built-in microphone and
speakers. The [speech model check](#check-speech-without-a-microphone)
alone cannot establish that the microphone works.

**Ready when** setup guides the user through sign-in without copying
credentials, explains each permission, and resumes after a declined grant
or a relaunch. Withhold each permission in turn and check that the correct
settings pane opens. Hold right Shift, say a few words and hear them
played back on the selected speaker. Then ask a question and get a spoken
answer from Claude. Neither a heartbeat nor a successful audio library
import proves this works.

### 4. Review, correct and send a prompt

In the development app, listen for the destination and the whole draft
before saying “Send it.” If you started talking too early, ask Hands to
read the draft again. The [local confirmation](../src/hands/voice/directed.py)
applies to the version you heard. You can change projects on screen
without redirecting the send.

If Billing interrupts with a permission request, ask **“Repeat the
question from Billing.”** Listen to the end, then answer. **“Deny
that. Ask me before changing the database.”** goes straight to Billing.
Your Shop draft is still there. Ask Hands to read it again before
you say **“Send it.”**

To hear the result, ask **“What did Shop say?”** Hands uses Shop’s
[last finished turn](../src/hands/voice/answers.py), even if another
turn is underway. If the details are still loading, ask again in a
moment. **“Which tests failed in Shop?”** uses recorded results. A
suggested command alone gives Hands no results to report.

If you missed the confirmation and want to know whether your prompt
went through, run `hands recall` in a fresh project terminal. Read the
last exchange for that session. **You** marks what Hands heard.
**Hands** includes drafts and corrections. A readback alone leaves the
draft unsent.

- **sent to Shop** means Hands received confirmation for that send.
- **not sent to Shop** includes the reason the write failed.
- **maybe sent to Shop** means the write could have reached Shop.
  Check Shop’s terminal before trying again. Do the same if history is
  missing or unreadable.

**History incomplete** in the menu means Hands couldn’t save a record
during this run. Check free space and folder access. Later writes can
succeed, but they can’t restore the missing record. Check the project
terminal before sending again.

The [command rehearsal](../scripts/verify-mac-commands.py) checks the
corrected prompt in two controlled terminals and reads it back after
both close. The live check still needs two real projects. Have Billing
ask for a decision after Shop’s first readback. Answer Billing, correct
Shop’s question and check that only Shop gets the corrected prompt.
Listen for the result. Also try a discard and a missed confirmation.

### 5. Check setup, quit and reopen from the menu bar

In the development build of Hands.app, **I heard myself** starts voice.
Wait for **✋**. You can close the setup window and quit the installer.
Choose **Show Hands** to see what’s happening. **Project Terminal…** can
open another separate window when development owns your normal commands.
Use that window for both `claude` and `hands recall`. An ordinary new
terminal still belongs to development.

Hands checks the login shell it saw at startup. If you change shells,
reopen Hands under the new login and choose **Project Terminal…**.
If the connection is broken, choose **Stop voice and review setup**.
Hands checks for `claude` before it checks the plugin. You can leave
this repair and reopen Hands to use voice with your existing sign-in.

**Stopping voice clears unsent drafts.** This includes the local
microphone check, Terminal repair, signing in again and **Quit Hands**.
Finish editing or keep a copy first. Your project terminals stay open.
Open Hands in Applications to start again.

If another installation is using audio or the network port, quit it
normally. If [Hands Client](../src/hands/voice/talkkey.py) has right Shift,
disconnect it. Then choose **Try again**. If the Claude sign-in expires,
open the hand and choose **Stop voice to sign in**. After signing in,
ask a fresh question. Hands won’t repeat your last request.

Check clicks and Quit during a status read without opening a window.
The same check uses a helper to hold the application lock through a
failed launch. It checks the lock again before rollback can begin.

```sh
mkdir -p build
clang -arch arm64 -fobjc-arc -framework AppKit -framework AVFoundation \
    -o build/check-menu scripts/verify-mac-menu.m
build/check-menu
```

The installed smoke check opens one disposable copy of Hands. Run it
when you need to verify the assembled menu and voice pipeline. Supply
the prepared speech folder, the pinned Claude Code binary and the test
provider.

```sh
scripts/verify-mac-lifecycle.sh dist/Hands.app "$speech_data" "$claude" "$mock_anthropic"
```

This check uses local speech models, a disposable login and a
loopback server. It sends a recorded question through the microphone
callback, captures the speaker output and transcribes it after quitting
during the reply. It cannot verify the physical devices or a live account.

In the development package, choose **Check setup** from the hand or
the warning menu if voice has stopped. The menu names the first
repair to try. A busy talk key and a missing Input Monitoring grant
have different fixes.

- **Check voice → Stop for local check** gives the microphone and
  right Shift to setup. Try a phrase and confirm what you heard.
  Close and reopen Hands to leave an optional check without finishing it.
- **Check voice → Try Claude** uses the running voice service. Hold
  right Shift and ask “Which sessions are open?” After releasing the
  key, choose **Check result**. Hands reports whether Claude answered
  a new question. Only you can tell whether you heard the answer.
- **Check projects** inspects the plugin, commands and open prompts
  without typing. Review any trust question in Terminal yourself.
  An older terminal may need a fresh window. Finish or save an edit
  before asking Hands to send anything. Check the intended terminal
  before retrying a send, especially if history is incomplete.

Use `hands check -v` in the app’s terminal for more detail. It can’t
verify the app’s microphone and keyboard grants or confirm hearing.
In a checkout, `hands devices` lists inputs and outputs.
[`hands smoke`](../src/hands/daemon/smoke.py) uses a simulated phone
call that bypasses the Mac’s microphone and talk key.

**Still to verify on the signed build** · Exercise the Mac’s real grants,
audio routes, conflicting shortcut, disconnected terminal and expired
account. Quit, verify the microphone and key are free and ask a fresh
question in the same project after reopening.

### 6. Connect a phone on Wi-Fi

Choose **✋ → Connect phone** in a build configured for the
[phone address service](phone-service.md). The first code can take a
minute. Keep your Mac awake with the project sessions open. Put both
devices on the same Wi-Fi. Scan once before the time shown. Tap
**Connect** on the phone to start audio.

Anyone with the link can talk to your sessions. Choose **Hide code**
before sharing your screen. To cancel a code or end a pairing, choose
**Connect phone → Disconnect and revoke**. The old link stops working
even if someone scanned it just as you clicked. Choose **Show new code**
to switch phones or replace a closed tab. A dropped call can reconnect
in the same tab. Closing the call tab returns audio to your Mac. Other
tabs you opened from it, such as Conversation, can still have access.
**Disconnect and revoke** ends that access. Quitting Hands ends the
pairing too. If the connection drops before the phone hears that Hands
quit, close the tab to stop retries. The configured `hands phone` command
shares the same code and reports an existing pairing.

If the network changes, disconnect and scan a new code. Guest networks
can keep devices apart. If the browser shows a certificate warning,
close the page. The page, wake files, session controls and audio come
directly from the Mac. The operator receives the Mac’s LAN addresses and
certificate request.

In desktop Chrome, a scanned code worked once. The browser recovered from
microphone denial and a dropped call, kept the wake setting and stopped
audio on disconnect. Recorded speech reached the Mac for local
transcription. The tests used a simulated microphone. The trusted
listener and address service were checked separately. A deployed domain,
production chain, camera scans and two-way speech on iPhone and Android
still need verification.

An unconfigured development build keeps the existing
[tailnet and local addresses](../src/hands/voice/phoneaddress.py). The
tailnet name needs a reachable tailnet. The self-signed address alone
cannot establish normal browser trust.

**Ready when** a phone with no Tailscale setup can scan **Connect phone**,
open the page without a certificate warning, grant mic access and hear a
reply on the phone. End the call and verify that right Shift works at the
Mac again. Keep the pairing link out of screenshots and logs.

## What already works

The [desk controls](../src/hands/voice/desk.py) support hold-to-talk, a
five-second follow-up, the wake word and conversation mode. [Attention
settings](../src/hands/core/attention.py) keep routine summaries quiet by
default. Questions, permission requests and plans still need an answer.

### What stays on your Mac

Setup downloads speech models. The microphone check plays back your
sample and discards it. During normal use Hands transcribes speech on
the Mac and sends Claude the words and relevant session context.

- [Recordings](../src/hands/voice/recorder.py) go in `clips/app`.
  An opened clip can be saved even if the turn is discarded. Each run
  keeps WAV audio after echo cancellation, speaker audio when available
  and a JSON record of the clip. Hands removes the oldest complete runs
  first to stay near 2 GiB. The current run can exceed that limit.
- [History](../src/hands/sessions/audit.py) goes in `audit/app`.
  It includes speech, replies, tool activity and delivery records. Hands
  keeps the two newest log segments, normally up to 32 MiB each.
  `hands recall` shows up to 20 recent exchanges, oldest first. Try
  `hands recall -n 50 Shop` to look further back for one project.

These paths are relative to the app data folder shown in the voice check
under `~/Library/Application Support/com.promptctl.hands/`. Only the
owning account can enter new app data folders. Other programs running
as you can read these files.
Treat both folders as private project data. When development owns your
usual terminal, use **Project Terminal…** for the app’s history.
