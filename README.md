# Hands

**Talk to Claude Code and Codex Desktop.** Ask what’s running, hear the
latest reply, and dictate the next prompt without switching windows.
Hands reads the prompt back with the session name so you can change it before
you send it.

## Install Hands

Download [Hands.pkg](https://github.com/promptctl/cc-hands/releases/latest/download/Hands.pkg)
and open it on an Apple silicon Mac with macOS 15.2 or later. Once you see the hand in the
menu bar, Hands is installed. Click **✋ → Settings…** whenever you want
to change something. The first time, **How to use Hands** offers a few
places to start. You can skip it and come back from the hand menu.

Hands understands spoken English. You’ll need a microphone, speakers
or headphones, and access to Claude. Your Mac’s built-in audio works.

## Get ready to talk

**Home** shows what’s ready. You can do these in any order.

| In Settings | What to do |
| --- | --- |
| **Downloads** | Review the files and start the download. A fresh Mac needs about **4.59 GB** for local speech. Most of that is used to hear and transcribe you. Pocket TTS supplies the spoken reply. Extra voices are optional. |
| **Account** | Sign in with your Claude plan or Anthropic Console account in a browser. **API key…** lets you paste a key directly. Hands keeps this account separate from the one you use in your terminal. |
| **Audio** | Allow Microphone. You can choose a microphone, output and speaking voice here. The input meter, test sound and voice previews are optional. |
| **Talk key** | Allow Input Monitoring so Hands can recognize the talk key while you work in another app. |

You can close Settings during a download. When you’re ready, choose
**Start voice** on Home. On later launches Hands starts voice when the
account, files and permissions are ready.

**Press ⌘Q in Settings.** The window and Dock icon disappear. Hands
keeps running in the menu bar. In your usual app, hold **right Shift**
on its own. When 🎙 appears beside the hand, ask **“Which sessions are
open?”** Release Shift and listen. You can ask this before connecting
a project.

## Connect a project

### Codex Desktop

Open a chat in Codex Desktop on the same Mac. Hands finds open chats
automatically. Your Claude account still powers the Hands voice interface.

Ask **“Which Codex chats are open?”** If two chats share a project,
use the title you hear. Try **“What did Receipts say?”** or **“Ask
Receipts to double-check the totals.”** Edit the draft or say **“Send it.”**
You’ll hear **“Queued”** when Codex accepts it. If Codex is busy, the
follow-up can wait until the current turn ends.

Keep the chat open. Ask **“What’s Receipts working on?”** for progress.
Start chats, stop a turn, and handle approvals in Codex Desktop.

### Claude Code

Run `claude` in your usual terminal. In **✋ → Claude Code…**, choose
**Refresh projects** to see what Hands can do with each open session.

- **Connected** means Hands can send keys through Fritter or the tmux
  pane where Claude Code is in the foreground.
- **Activity only** means the Hands plugin lets you follow the session.
  To send drafts too, run Claude Code under Fritter or in tmux.

If you need Claude Code, Hands offers to install it. **Connect sessions**
sets up the plugin and the included Fritter helper for new terminals.
Review any proposed changes first. To load a newly enabled plugin in an
open session, run `/reload-plugins` there and send your next prompt.

If your shell already has its own commands or plugin, you can keep them.
**Enable project command** gives you an optional way to start just one
session with both Fritter and the plugin.

If the pane reports **iTerm2 Automation denied**, open **System Settings →
Privacy & Security → Automation**, expand **Hands**, and enable **iTerm**.
Hands uses this access to identify the front iTerm2 tab when you ask about
the project on screen.

## Send your first prompt

Ask **“Which sessions are open?”** again. Use the name you hear in place
of *Shop* below. **Home** also lists connected projects. The **Claude
Code** pane tells you when a project is ready for a draft.

Hold right Shift for each turn and release to hear the reply. When Hands
asks you a question, you have **five seconds** to answer without the key.

> **You** — “Ask Shop how to run the tests. Don’t run them.”
>
> **Hands** — “Draft for Shop. How do I run the tests? Don’t run them.”
>
> **You** — “Make that just the unit tests.”
>
> **Hands** — “New draft for Shop. How do I run just the unit tests? Don’t run them.”
>
> **You** — “Send it.”
>
> **Hands** — “Sent the draft to Shop.”

Only the corrected prompt goes to Shop’s terminal. Before sending,
you can keep editing or say **“Discard that draft.”**

When Claude finishes, ask **“What did Shop say?”** Hands gives you the
short version. You’ll find Claude’s full answer in the terminal.

## Keep working by voice

| When you want to… | Try saying… |
| --- | --- |
| Catch up across projects | “What needs my attention?” |
| Hear the result without asking next time | “Tell me when Shop finishes a turn.” |
| Get more detail | “Which tests failed in Shop?” |
| Answer a permission request | “Deny that. Ask me before changing the database.” |
| Pick up after an interruption | “Go back to what you were saying.” |
| Choose a voice | “Let me hear the available voices.” |

By default, Hands stays quiet when a task finishes and speaks up when Claude
needs a decision. **An answer to a permission request takes effect right
away.** If you missed the question, ask Hands to repeat it before you answer.

### Keep an eye on Hands

The Mini Player appears when you address Hands or Hands speaks. It stays
while Hands works and fades after eight idle seconds. Listening in the
background leaves it hidden.

Choose **✋ → Mini Player** or use **…** on the player. **Stay Visible**
keeps it on screen. **Auto** resumes the idle timeout. **Hide** dismisses
it until the next exchange. You can also say “Hide the Mini Player” or
“Keep the Mini Player visible.”

Choose **Dot** for status alone, **Small** for controls, **Medium** for
the latest message or notice, or **Large** for the conversation.

Click the paw for **Conversation** or the stack button for **Sessions**.
Switch tabs to read **Notices**. All three panels are also in the Mini
Player menu, even when the player is hidden. An open panel pauses the
idle timeout. Click the down arrow or the paw to return to your chosen
size and resume Auto. **Stay Visible** stays on until you change it.

In **Sessions**, choose a running Claude Code session or an open Codex
chat on this Mac. The checkmark shows where new prompts go when you
leave out the session name. Changing sessions by voice moves the same
checkmark. **Clear** removes the default. Existing drafts keep their
destinations.

The microphone and speaker buttons mute Hands independently on this Mac.
You can still read replies with the speaker muted. Muting the microphone
discards input and leaves the device open, so macOS can still show its
microphone indicator. If you hide the player while muted, choose
**✋ → Mini Player → Show** to get it back. Each voice restart starts
with both mutes off, the small layout and Auto selected.

### Put the keyboard aside

- **Wake word** — Tap right Command three times, then say “Hey Hands, what’s running?”
- **Conversation** — Tap right Shift three times. Speak whenever you’re ready, without a wake word.

Repeat the same triple tap to return to push-to-talk. You can switch
both shortcuts to the left side of the keyboard in **Talk key**. To stop listening completely, choose **✋ → Quit Hands**.
Open **Hands** from Applications to start again.

### Take the conversation to your phone

Keep your Mac awake and your sessions open. Connect both devices to the same
Wi-Fi network or Tailscale. Choose **✋ → Connect phone** and scan the QR code. The phone listens for
“Hey Hands” by default during a call. Turn off **Phone wake word** if you
only want to use the button.

Tap **Connect** and allow microphone access. Keep your finger on **Hold to
talk** while you speak. Lift it to hear the reply on your phone. Close the
page to return to your Mac.

Keep the code and link private. Anyone with the link can talk to your sessions.

## If you don’t hear an answer

- **No 🎙 when you hold Shift?** Open **Settings → Home**. Check **Audio**
  and **Talk key**. If macOS doesn’t open the right pane, go to **System
  Settings → Privacy & Security → Input Monitoring** and enable Hands.
  Use **Restart Hands** in Talk key if macOS needs a restart.
- **Claude reached a limit?** Your sign-in is saved. Wait for the limit
  to reset or use **Account → Switch account**.
- **Can’t hear the reply?** Choose your output in **Audio**, turn up the
  volume and try **Play test sound**.
- **Project missing or busy?** Open **Claude Code** in Settings and choose
  **Refresh projects**. Check for a trust request or an unfinished prompt
  in the project’s terminal.
- **Unsure whether a prompt went through?** Check that session’s terminal
  before trying again. You can also run `hands recall` to see recent
  requests and replies.

## What gets saved

Hands transcribes speech on your Mac. Claude receives the words and session
context it needs to answer. Your app data folder is under
`~/Library/Application Support/com.promptctl.hands/`. Inside that folder,
`clips/app` holds audio recordings and `audit/app` holds a history of what
Hands heard, said, and sent. Treat both as private project data.
