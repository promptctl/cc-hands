# Hands on a Mac

The [quickstart](../README.md) describes the Mac candidate. Installation
puts Hands in Applications. The hand stays in the menu bar when you quit
Settings. You can return to the same controls at any time.

## What still needs live validation

The public release is the earlier command-line build. A private candidate
can establish what actually works for someone installing the package.
The release record lives on `promptctl-first-use-syin.7j0`. Record a real
download, installation and voice turn on `promptctl-first-use-syin.m3y`.

| Controlled evidence | Check with the downloaded candidate |
| --- | --- |
| The controller accepts or skips Help and opens each permanent setting. A partial 739 profile keeps its credentials, files and preferences. | Install from Finder on a clean Mac and upgrade the previous signed build. Confirm the hand appears promptly and the movable Settings window has a Dock icon. |
| A disposable Claude account exercises sign-in, cancellation, switching after a usage limit and a pasted key. | Check browser return with a real account. Confirm the login in the usual terminal still works. |
| Local speech fixtures exercise pause, cancellation, repair and resuming with completed files. Audio checks use controlled inputs. | Download from the public model hosts, grant microphone and Input Monitoring access, and try the selected voice on real speakers or headphones. |
| The window adapter exercises menu actions. Controlled projects receive a corrected draft once, after confirmation. | Close Settings with ⌘Q, keep your terminal in front, ask which sessions are open and listen for a real project name. Correct and send one harmless question, then hear the answer. Reopen Settings from the hand and use Quit Hands to stop voice. |
| The installed and development homes use distinct ports, locks and command paths. | Run both from their usual locations with distinct talk keys and confirm each reaches its own projects. |

## Using the current code on a Mac

Use these steps for a development checkout. The checkout has its own
settings and login under `~/.hands` by default. To run both copies, choose **Use left keys**
in the installed app’s **Talk key** pane and keep right Shift for the checkout.
If the app offers a project command, use it in the projects you want
to connect to that copy.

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

## Using the installed app

**Home** shows voice status, the current account, speech downloads,
permissions and connected projects. **How to use Hands** stays available
from the hand menu. It uses the name of a project ready to receive a draft.
The command-line tools in a checkout have their own installation path.

### Update, repair or remove Hands

Finish your draft and end any call. Choose **Quit Hands** from the hand
menu. Closing the window leaves voice running. Keep project terminals open.
Reopen Hands.pkg to update or repair, or open an earlier compatible package
to go back. The installer checks the staged runtime before switching apps.
The installer waits for the Settings window to appear. If the new app stalls
before showing Settings, the installer stops that launch and restores the previous
app after the process exits. If macOS can’t confirm that Hands stopped,
the installer leaves both copies in place. Quit Hands or restart the Mac
before retrying. Other running copies still block replacement.

Open **Settings → Claude Code** after an update. A changed plugin
version may need **Repair connection**. Compatible packages keep sign-in,
preferences, speech files and history. A phone needs a fresh code.

To undo changes to new shells, use **Remove commands**, then **Review
plugin → Remove session plugin**. A project opened with the separate
command disconnects when you exit Claude. Quit Hands from the hand
menu and move the app to the Trash to remove it. Your data stays on the Mac.

### Build and check a development copy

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
It simulates the login session and checks which copy macOS would open.
The release job runs the signed app’s startup check. The authorization
dialog, privileged install and handoff into the login session still
need verification on a disposable Mac.

#### Verify a release build

Follow the [release guide](release.md) to retrieve a candidate with the
authenticated GitHub CLI. The signing Mac verified the downloaded 0.2.4
installer, all 401 native images, the wheel and the companion sources.
The tester can open the verified copy in Downloads without GitHub access.
A temporary installation still leaves macOS authorization and Finder
handoff untested.

The public path still needs a normal download and double-click with
macOS protections on. Verify that setup opens as the signed-in user,
reopening the package leaves one working app, and the user can return
to an existing development installation without repairs.

### Local speech

**Downloads** lists the [speech files](../src/hands/voice/speechfiles.py)
and the remaining size before any transfer. The Mac needs both Nemotron
for live interruption detection and Whisper for the final transcript.
Pocket TTS provides the starting voice, Charles. Additional voices are
optional. The phone wake word files are separate from the Mac download.

You can pause or cancel, change panes or close the window. Cancelling
keeps completed files. An interrupted file starts over. With voice stopped,
**Check and repair** can check completed files and show the size of any
replacement before you download it. **Local speech is ready** means a
built-in recording produced a reply locally. Try **Audio → Play test
sound** to check your own output.

On the build machine, run
`uv run --locked python scripts/verify-mac-speech.py dist/Hands.app`
for an empty cache and a second launch with the network blocked. If the
model host is unreachable, add `--from-cache` followed by the data folder
from a previous rehearsal. This verifies the installed speech path offline.
Check the public downloads separately in Settings → Downloads.

### Projects and account access

**Account** controls the private Claude Code installation used for voice.
Sign in with a browser or paste an API key. **Test connection** sends a
short prompt when voice is stopped. A failed test leaves your sign-in and
other settings in place. Switching accounts stops the conversation and
clears unsent drafts. Remove a saved API key to use the browser login again.

**Claude Code** manages the command and plugin for your project sessions.
It can install Claude Code or connect an existing zsh or bash login.
Review the account and shell files it proposes to change. Open a new tab
in your own terminal afterwards. For a session-only connection, copy the
project command shown there. Existing prompts and shell commands stay
where they are. Use the displayed history command for that installation.

A session can be visible while Claude is busy. **Refresh projects** shows
ordinary open sessions waiting to connect and checks joined sessions for
draft readiness without sending anything. Check for unfinished input and
review any project trust decision in the terminal. The pane also checks
the app’s iTerm2 Automation grant. Use `hands check -v` for more terminal
and session detail.

### Microphone, talk key and output

**Audio** and **Talk key** show their own permissions. If macOS doesn’t
open a pane, go to System Settings → Privacy & Security and choose
Microphone or Input Monitoring. Enable Hands, adding it from Applications
if needed. Return to Settings to refresh. Use **Restart Hands** if macOS
needs a restart to apply access. You can keep working on other settings.

Changing the microphone or output restarts voice. **Show input level**
doesn’t require audible output. Use **Play test sound** or **Choose voice…**
for a preview. Leaving Audio stops a check. None of these actions is a
condition for using the rest of the app.

### Review, correct and send a prompt

Listen for the destination and the whole draft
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

### Connect a phone on Wi-Fi or Tailscale

Choose **✋ → Connect phone**. Keep the Mac awake with your sessions
open. Use the same Wi-Fi or connect both devices to Tailscale. If your
Mac has more than one address, **Try another address** shows the next
QR code. Each code opens the same invitation. Scan once before the time
shown and tap **Connect** to start audio.

Anyone with the link can talk to your sessions. Close Settings
before sharing your screen. To cancel a code or end a pairing, choose
**Connect phone → Disconnect and revoke**. The old link stops working
even if someone scanned it just as you clicked. Choose **Show new code**
to switch phones or replace a closed tab. A dropped call can reconnect
in the same tab. Closing the call tab returns audio to your Mac. Other
tabs you opened from it, such as Conversation, can still have access.
**Disconnect and revoke** ends that access. Quitting Hands ends the
pairing too. If the connection drops before the phone hears that Hands
quit, close the tab to stop retries. The installed `hands phone` command
shares the same code and reports an existing pairing.

If the network changes, disconnect and scan a new code. Guest networks
can keep devices apart. The phone connects directly to the Mac. The
local IP uses the existing self-signed certificate. A browser can warn
or block microphone access. A Tailscale name appears only when the Mac
can serve its certificate.

**Still to verify on the signed build** · Record what the phone browser
shows when scanning on ordinary Wi-Fi, whether it allows the microphone
and whether a reply comes back on the phone. End the call and check
right Shift on the Mac. Keep the pairing link out of screenshots and logs.

### What stays on your Mac

Hands transcribes speech on the Mac and sends Claude the words and
relevant session context.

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

These paths are relative to the app data folder
under `~/Library/Application Support/com.promptctl.hands/`. Only the
owning account can enter new app data folders. Other programs running
as you can read these files.
Treat both folders as private project data. When development owns your
usual terminal, use the history command in **Settings → Claude Code**.
