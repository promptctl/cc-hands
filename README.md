# Hands

**Talk to your Claude Code sessions.** Ask which project needs you, hear what
Claude just finished, and dictate the next prompt without switching windows.
Hands reads the prompt back with the session name so you can change it before
you send it.

> This guide describes the experience we’re building. The Mac installer
> and some menu controls aren’t available yet. To try Hands today, follow
> the [manual setup guide](docs/setup-gaps.md#using-the-current-code-on-a-mac).

## Set up your Mac

You’ll need a Mac with Apple silicon, a microphone, and an account with
Claude Code access. The built-in mic and speakers are fine. Hands understands
spoken English.

1. Download **Hands.pkg** from [Releases](https://github.com/promptctl/cc-hands/releases)
   and open it. Setup installs Claude Code if you need it, connects Hands
   to your sessions, and downloads the speech models. Stay online until
   setup finishes.
2. **Sign in to Claude** when prompted. Hands has its own sign-in, even if
   you already use Claude Code in Terminal.
3. Allow **Microphone** so Hands can hear you and **Input Monitoring** so
   the talk key works in any app. Follow the voice check to hear your own
   words played back.

When **✋** appears in the menu bar, you can close the installer. To update
later, open the latest **Hands.pkg**. It keeps your settings and sign-in.

## Send your first prompt

Open a new terminal in a project that has tests. Run `claude` and wait for
the prompt. If Claude asks you to trust the folder, review it first.

**Hold the right Shift key** on its own until you see 🎙 beside the hand.
Say **“Which sessions are open?”** and release the key. Listen for your
session’s name. Use that name in place of *Shop* below.

For each turn, hold right Shift, speak, then release. You can skip the key
if you start speaking within **five seconds** after Hands finishes.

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

Only the corrected prompt should appear in Shop’s terminal. Before sending,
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

### Put the keyboard aside

- **Wake word** — Tap right Command three times, then say “Hey Hands, what’s running?”
- **Conversation** — Tap right Shift three times. Speak whenever you’re ready, without a wake word.

Repeat the same triple tap to return to push-to-talk. The five-second
follow-up still works. To stop listening completely, choose **✋ → Quit Hands**.
Open **Hands** from Applications to start again.

### Take the conversation to your phone

Keep your Mac awake and your sessions open. On the same Wi-Fi network,
choose **✋ → Connect phone** and scan the QR code. The phone listens for
“Hey Hands” by default during a call. Turn off **Phone wake word** if you
only want to use the button.

Tap **Connect** and allow microphone access. Keep your finger on **Hold to
talk** while you speak. Lift it to hear the reply on your phone. Close the
page to return to your Mac.

Keep the code and link private. Anyone with the link can talk to your sessions.

## If you don’t hear an answer

- **No 🎙 when you hold right Shift?** Choose **✋ → Check setup** to review
  permissions and try the microphone again.
- **Hands hears you but can’t find your project?** Start a fresh `claude`
  session in a new terminal, then ask “Which sessions are open?”
- **Unsure whether a prompt went through?** Check that session’s terminal
  before trying again. You can also run `hands recall` to see recent
  requests and replies.

## What gets saved

Hands transcribes speech on your Mac. Claude receives the words and session
context it needs to answer. The voice check shows your data folder under
`~/Library/Application Support/com.promptctl.hands/`. Inside that folder,
`clips/app` holds audio recordings and `audit/app` holds a history of what
Hands heard, said, and sent. Treat both as private project data.
