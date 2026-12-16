# cc-hands

Hands-free control of Claude Code. You speak; an agent, the brain, cleans up what you
said, types it into the right session, watches what comes back, and tells you about it.
It's your hands when your own hands are otherwise occupied.

## Installing on a new Mac

hands runs on macOS on Apple silicon. These steps take a Mac with none of it to a spoken
turn, in this order. `hands check` says of each one whether it is done and, of one that
is not, what does it; it exits 0 only when every step is done.

1. Claude Code, from its own installer:

   ```
   curl -fsSL https://claude.ai/install.sh | bash
   ```

   Then run `claude` once to answer what it asks only the first time, a theme and a
   login, and exit it.

2. Homebrew's PortAudio, which the microphone is opened through, and uv. A Mac without
   [Homebrew](https://brew.sh) gets it first, with `brew` on `PATH`:

   ```
   /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
   echo 'eval "$(/opt/homebrew/bin/brew shellenv)"' >> ~/.zprofile
   eval "$(/opt/homebrew/bin/brew shellenv)"
   ```

   Then, with Homebrew:

   ```
   brew install portaudio tmux
   curl -LsSf https://astral.sh/uv/install.sh | sh
   source $HOME/.local/bin/env      # puts uv on PATH in this terminal
   ```

3. hands, from a [release](https://github.com/brandon-fryslie/cc-hands/releases), with the
   versions it was tested on. Set `version` to the newest release's number:

   ```
   version=X.Y.Z
   release=https://github.com/brandon-fryslie/cc-hands/releases/download/v$version
   uv tool install --python 3.12 --constraints $release/constraints.txt $release/hands-$version-py3-none-macosx_12_0_arm64.whl
   uv tool update-shell       # puts ~/.local/bin, where hands is, on PATH; open a new terminal after
   ```

4. The `claude` that starts every session under fritter, first on `PATH`
   ([Wrapping every session](#wrapping-every-session)):

   ```
   hands install-fritter
   echo 'export PATH="$HOME/.hands/bin:$PATH"' >> ~/.zshrc     # then open a new terminal
   ```

5. The plugin, whose hooks join every session to hands ([Installing the hooks](#installing-the-hooks)):

   ```
   claude plugin marketplace add brandon-fryslie/cc-hands
   claude plugin install hands@cc-hands
   ```

6. The brain, the Claude Code of hands' own that hands talks through: the one release of Claude
   Code hands is pinned to, fetched into the brain's own directory, `~/.hands/brain` (about
   230 MB), and logged in on a Claude plan or, with `--console`, an Anthropic Console key. The
   login runs Claude Code's first screens there: answer them, log in, and `/exit`.

   ```
   hands install-brain
   hands login
   ```

7. The Input Monitoring grant for the terminal app hands runs in, so it hears the talk
   key from other apps: System Settings > Privacy & Security > Input Monitoring, then
   restart that app. `hands run` asks macOS to show the prompt when the grant is missing.

8. hands itself, in that terminal; then hold Right Shift in any app to talk. The
   microphone is off between turns; triple tap Right Command for the wake word, or Right
   Shift for conversation mode, and the same again to turn it off. Its first start
   fetches Whisper's model, about 1.6 GB, NVIDIA's Nemotron Speech Streaming, about
   2.3 GB, Nemotron 3 Diarization on MLX, about 190 MB, and Smart Turn on MLX, about
   32 MB, from the Hugging Face hub, and openWakeWord's two feature models, about
   2.4 MB, from its release; the wake word's own model ships with hands:

   ```
   hands run
   hands check        # in another terminal: every line ✓
   ```

   The phone's talk page listens for the wake word by default, Hey Hands, with
   one small button in its corner to turn that off and on; the choice stays in that
   browser. The phrase is heard on the phone itself, by the same three models the Mac
   hears it with, openWakeWord's two feature models and the word's own, running in
   the page, which hands serves to it on the first Connect with the wake word on
   (about 3 MB); with it off, none are fetched. Until the phrase is said,
   no microphone audio leaves the phone: hands is sent only a count of the silence, and
   what became of the detector, the score of a phrase it heard while a turn was open, and
   whether the screen is kept awake, none of which is audio. When
   it is said, the phone sends the second before it, then the rest as it comes, and
   hands ends the turn as it ends any other. Holding the button still talks, whether or
   not the wake word is loaded, off, or has failed; the page says when it is not
   listening and why. The phone keeps its screen awake while the wake word is on and the
   call is up, since a locked phone stops listening.

9. The smoke test, in another terminal while hands runs. It calls hands as the phone's
   page does and takes three spoken turns in macOS's voice: it asks hands to have a
   session it starts in `~/.hands/smoke` name the one file there, sends the draft, and
   asks what the session said. Each part of the pipeline gets an `ok` line, and the run
   stops at the first part that did not do its share and names it; it exits 0 only when
   every part did. It runs a model turn in that session, on your Claude Code login.

   ```
   hands smoke
   ```

   The first time, Claude Code asks there whether to trust the folder and, with
   `ANTHROPIC_API_KEY` set, whether to use that key (no keeps the turn on your login).
   The session cannot join hands until they are answered, so after a minute the run stops
   at `joined` with the end of what Claude Code showed. Run `claude` once in the folder
   that line names, answer, exit it, and run the smoke test again. While any other
   session is open in a folder named `smoke`, the run stops at `joined` and names it,
   since hands would call both sessions `smoke`.

## Running a Linux hub

On a 64-bit x86 or Arm Linux machine, `hands run` serves the brain, connected session hosts, and voice clients.
Talk from the browser on your phone or another computer. The hub performs speech recognition and synthesis on
the CPU for a browser caller. A client that supplies its own transcription or synthesis can use either independently.

Install uv, curl and tmux. The brain runs in tmux and uses curl to deliver its session hooks. From a release
that includes a wheel for your architecture, install Hands with that release’s constraints and the CPU build of PyTorch.

```sh
version=X.Y.Z
release=https://github.com/brandon-fryslie/cc-hands/releases/download/v$version
uv tool install --python 3.12 --torch-backend cpu --constraints "$release/constraints.txt" \
  "$release/hands-$version-py3-none-linux_$(uname -m).whl"
export PATH="$HOME/.local/bin:$HOME/.hands/bin:$PATH"
hands install-fritter
hands install-brain
hands login
hands run
```

Keep that PATH in the shell that starts Hands. In a second terminal, `hands status` reports readiness and
`hands phone` prints the talk-page address. The first voice startup fetches the English Whisper model and
Pocket TTS weights. Use `hands enroll` and `hands join` to connect the machines where your Claude Code sessions run.

## The brain

The brain makes the workflow eyes-free as well as hands-free: a full
voice-to-voice loop that needs neither hands nor eyes. The workflow has been tested and
works well in practice.

A basic hands-free workflow involves proofreading STT output and re-reading the original
when TTS output is garbled by special characters. The brain handles both. To
proofread a message before it goes to Claude, have the agent read it back. Claude's
output becomes an interactive surface you explore on demand. The brain is
designed to be fast.

Follow-up works the same way: you hear a summary and ask "give me the details of that
part." Summarization and Q&A are one stateful agent, so the thing that summarized still
holds what it summarized.

What it does, once built:

- Takes audio and writes the prompt for the coding session; reads a draft back until it
  is right, amends or discards it, and sends it by typing it into the session through
  fritter, the pty wrapper in `fritter/`.
- Lists the running sessions, reads what a session has done, starts and ends sessions,
  and switches which one you are talking to.
- Answers permission prompts, questions, and plan approvals by voice, and denies by
  default when you don't answer.
- Interrupts a session and runs its slash commands.
- Speaks what came back at summary depth, with the details, the exact text, or the
  test output on request, and answers follow-up questions about anything it said.

## Where the design lives

- [docs/needs.md](docs/needs.md): the nine things that must be true before a developer
  can leave the keyboard for a working session.
- [docs/architecture.md](docs/architecture.md): the daemon, its four packages, the
  types at every seam, the three speech channels, how hooks and transcripts are used,
  and how failure stays loud.
- [docs/features.md](docs/features.md): the epics that deliver the needs, each with the
  shape of done; `lit backlog` holds the build order.
- [fritter/README.md](fritter/README.md): the pty wrapper that types into a session,
  its protocol, and what was measured against Claude Code.
- [docs/failure-modes.md](docs/failure-modes.md): what goes wrong, observed and
  anticipated, and the rule each entry produced.
- [docs/barge-in.md](docs/barge-in.md): what speaking over hands does, as a decision tree,
  scenarios drawn as sequence diagrams and the standard voice-interface term for each of its words;
  the rubric, and the run that scores a change.
- [docs/happy-voice-reference.md](docs/happy-voice-reference.md): how Happy, the
  closest prior art, works, and what to copy and avoid.
- [design-docs/monetization/hosted-subscription.md](design-docs/monetization/hosted-subscription.md):
  what a paid hands can sell under Anthropic's terms, and what has to change first.

## Shape

One Python process, `hands`, run in a terminal, with a Pipecat voice pipeline on one
side and the Claude Code plumbing on the other, meeting through a pure core.

```
mic ──► gate ──► Whisper (MLX) ──► LLM ──► pocket-tts ──► speakers
                                    │   ▲
                         tool calls │   │ hook events, as frames
                                    ▼   │
                             sessions + core
                     registry · drafts · JSONL reader · audit log
                                    │
                     hook replies · fritter sockets
                                    ▼
                     target Claude Code sessions (any terminal, started any way)
                                    │
                  hook shims ──► unix socket ──► sessions
```

hands' settings are `~/.hands/config.toml`; with no file, every setting is its default. Save an
edit while hands runs and it restarts on it, keeping its sessions; an edit it cannot read, one
made while the brain has no login, or one naming a Claude model hands does not offer, is
said in `hands log`, and hands runs on as it was.
You can also ask hands by voice to change its own model ("switch yourself to Opus"). It says it is
switching, writes `model` into this file, and restarts on it. `hands run --model claude-opus-5-5`
runs on that model instead of the file's, until you quit it; while it does, hands refuses a model
chosen by voice, since the file's model would change nothing:

```toml
[llm]
backend = "claude"            # the brain: the default, and the one there is
model = "claude-opus-5-5"     # one of those below

[telemetry]
collector = "http://otel.example:4318"   # an OpenTelemetry collector's OTLP/HTTP address

[talk]
personality = "Dry and wry, with a bit of wit."   # how hands comes across, in your own words
wake_word = "Hey Computer"    # what the desk listens for in wake word mode: Hey Hands unless both of these name another
wake_word_model = "~/wake/hey_computer.onnx"   # the model trained on wake_word

[audio]
input_device = "MacBook Pro Microphone"   # auto (the default), a device's name, or off
output_device = "MacBook Pro Speakers"

[sample_lines]
charles = "Charles here. A session is waiting for you."   # what a voice says when you hear it
"vctk/p225_023_enhanced" = "And this is a voice from Kyutai's library."
```

`personality` changes hands' tone and choice of words, and nothing else: replies stay short and
spoken, and hands does only what you tell it to. Leave it out and hands talks in its own plain way.

The wake word is Hey Hands, whose model ships with hands. For any other phrase, train an ONNX model on it with
`uv run --project wake-training train-wake-word "Hey Computer"` ([docs/wake-word-training.md](docs/wake-word-training.md)),
and name both: `wake_word`, the phrase, and `wake_word_model`, the model.

`[sample_lines]` gives a voice the line it says when you hear it, in the gallery's Play or by asking hands to let you
hear voices, by the voice's name (`bill_boerst`) or, for a library voice, its path there. A voice given none says hands'
own line, its name and a line about a session waiting. The gallery's ✎ beside a voice opens its line in the voice's row:
its Play speaks the text as it stands, unsaved, and Save writes it into this file, every other line kept as written; a
line saved empty goes back to hands' own. A line is read each time a voice is heard, so changing one restarts nothing.

`input_device` and `output_device` choose the microphone and speaker hands uses at the Mac. `auto`, the default,
follows the system's default device as it changes. A device's name, as macOS shows it in Sound settings, keeps hands on
that device whatever the default is, so music can play through AirPlay or headphones while hands listens and speaks on
the Mac's own. While a named device is missing hands uses the default, says so, and goes back to the named one when it
returns. `off` opens no device for that side at the Mac: with the microphone off, a press of push-to-talk makes hands say
so (aloud, where the speaker is on), and nothing is heard at the Mac; with the speaker off, nothing is played there. The phone is unaffected by any of it.
`hands devices` prints the names a side can be given, those hands can hear on and those it can play on, with the system's default marked: copy the name alone, without its indent or ` (default)`, and exactly, since a name that differs by a character, as a straight apostrophe for the curly one macOS puts in `Studio’s AirPods`, is a device that is missing.

hands plays, pauses, and skips Spotify on this Mac, sets its volume, shuffle, and repeat, and says what it is
playing, through the AppleScript Spotify answers (`src/hands/spotify.py`); macOS asks once whether hands may control
Spotify. Only playing starts Spotify. To play something you name, hands searches Spotify's catalogue, which needs a
Spotify developer app's credentials ([developer.spotify.com/dashboard](https://developer.spotify.com/dashboard)) in its
environment as `SPOTIFY_CLIENT_ID` and `SPOTIFY_CLIENT_SECRET`; without them a search is refused, saying so.

With a collector set, each wide event `hands run` writes to its audit log is also sent there as a span, straight to that address and past any proxy, so it can be found in whatever stores and Grafana sit behind the collector. The log stays
the whole record either way, and each batch sent is an `Exported` line in it, naming its spans and, where the
collector did not take them, why.

hands talks through a harness it drives, never a model API called with a key: `claude`, the brain, is one long-lived
Claude Code of hands' own, on any login Claude Code takes from Anthropic, on the one of the models hands offers that
`model` names: `claude-sonnet-5-5`, the default, `claude-opus-5-5`, or `claude-fable-5-1`. Its requests go through
hands' proxy, and it reaches the sessions through hands' tools over MCP (`src/hands/brain/`). It takes no key; its
login lives in `~/.hands/brain`, and it does not start without one.
It runs one Claude Code release, the version `src/hands/brain/pinned.py` names, from hands' own copy in
`~/.hands/brain/pinned-claude`, never the `claude` your sessions run, which your install updates; it moves only with a
hands release that moves that pin. `hands install-brain` fetches it from Anthropic's release downloads, checked against
the checksum hands carries for it, and the brain does not start on a copy that is missing or does not match.
A restart resumes the brain's conversation rather than starting it over; to start it over, remove `~/.hands/brain/conversation`
before starting hands.
The brain runs in a tmux session of its own on your default tmux server, `hands-brain-` and eight characters: `tmux attach
-t hands-brain` (the whole name, from `tmux ls`, when more than one hands runs) shows what it is doing, and what you type there reaches it as from its keyboard. Detaching,
or switching your client to another session, as a tmux-resurrect restore does, leaves it running. It ends when hands
stops, restarts or dies, whether or not you are attached. It runs with no client attached, so hands refuses to start it
on a server set to exit once none is (`exit-unattached`, off by default).
`hands login` sets it up: it writes the brain's starting `settings.json` if it has none, never changing one that is
there; then, on a brain Claude Code has not finished its first run on, it runs that first run in the directory the brain
runs in, where you answer its first screens, its login among them, and `/exit`. On a brain that has been through it,
it logs the brain in again, or onto another account: a Claude plan, or with `hands login --console` an Anthropic Console
key. Either way it says which account the brain holds after, and how it is logged in.
On a Console key the brain runs with `CLAUDE_CODE_ENTRYPOINT=sdk-cli`, as the Agent SDK's CLI does; on a Claude plan
hands leaves Claude Code to name itself, whatever entrypoint hands' own shell holds.
Its tools, its permission rules and mode, and its MCP servers are that directory's, as for any Claude Code:
`~/.hands/brain/settings.json`, and `CLAUDE_CONFIG_DIR=~/.hands/brain claude mcp add -s user ...`; hands adds only its
own MCP server, which it may use without asking, and its hooks, and it keeps the account's claude.ai connectors out.
The mode `settings.json` names is said again on the brain's command line, the same mode, so Claude Code never offers to
change it at a keyboard nobody sits at; a mode Claude Code does not take stops hands from starting, naming the ones it
does, and the `brain.launch` event says which mode the brain started in.
Nobody sits at its keyboard to answer a dialog. A permission its settings ask about is put to the user by voice, in
the turn of theirs that led to it: hands says what the tool would do, and only a plain yes, said once the question has
played to its end, runs it. Anything else they say refuses it and is handed to the brain, and a permission nobody can
be asked, or nobody answers in the day its hook is held, is refused; a `brain.permission` event records how each was settled. Any
other dialog is refused: the brain asks its questions in its reply, and an MCP server asking for input gets a
`brain.elicitation` event. Its settings say `"defaultMode": "default"` with the tools it may use without asking in
`permissions.allow`, and `"syncClaudeAiSkills": false` and `"syncClaudeAiPlugins": false` keep the
account's skills and plugins out, which Claude Code reads from no other place. Each `brain.turn` event names the tools
the turn's latest request offered.
It works a project's backlog itself, with `lit` from its shell in the project's repository, as `lit quickstart` there
says; `read_backlog` names where in it to run `lit`.
It searches the web and reads pages with the `firecrawl` command from its shell, on that command's own login, as a
skill of its setup says: `~/.hands/brain/skills/firecrawl/SKILL.md`, with `"deny": ["WebSearch", "WebFetch"]` in its
settings so Firecrawl is its web. As a skill it adds one line to each request until it is used (about 110 bytes,
2026-10-03); Firecrawl's MCP server would add every one of its tools' descriptions to every request.
Its prompt names its setup's directory, so a skill you ask it by voice to install, change, or remove is a folder in
`~/.hands/brain/skills`, never in your `~/.claude`; it has a new skill from its next turn, with no restart.
Beside them, hands gives it skills of hands' own, shipped with the code they serve (`src/hands/brain/plugin`):
`hands:prompt` is how it writes a draft for a session from what you said, a small cut of `laws:prompt` made for that one job.
`hands:chat` is how it talks with you, a small cut of `laws:chat` made for replies you hear.
`hands:start` is how it starts a new session when you ask for one, with hands' `start_session` tool.
`hands:close` is how it closes the sessions you are finished with, by name or the ones that are done, with `close_session`.
`hands:update` is how it updates itself when you ask it to update or reinstall itself: it says it is updating, then runs `hands update` as hands' own interpreter and home run it, the command its instructions name.
`hands:restart` is how it restarts itself when you ask, or when hands is overloaded or stuck: it runs `hands restart` the same way, installing nothing, from wherever hands runs.
It is interactive Claude Code under hands' own fritter, never `claude -p`: hands types each turn into its input
and types nothing else into it; its hooks say when a turn was taken and when it ended.
What hands asks in the background, its summaries and the summary an old tool result goes as,
is asked of a second interactive Claude Code started for each question, with `/btw` and the question as its opening
prompt (`src/hands/brain/asides.py`), so a spoken turn never waits on one; each is a `brain.aside` wide event. It is the pipeline's LLM stage (`src/hands/brain/stage.py`): what
it says is spoken from its requests on the wire, never from its screen; each turn's `voice.turn` wide event names the
exchanges its words came from. A barge-in stops what is said of the turn and nothing of the brain's: the turn runs to
its own end unheard, and your next words reach the brain with a note of what you did not hear of it, so the brain judges
whether to go back to it. After `stay_silent`, hands answers the brain's next request itself, so the model is not asked
to go on. A turn you asked that did something is not let end that way: hands sends it on once to say what it did, and
if it still says nothing, the turn is said as a failure. A turn the brain ends in error is said as a failure of the model.
The run's audit log says which backend, model, and account it reached. The gate is the voice activity detector and the microphone mute,
so the turn boundary is the gate and the pipeline can never transcribe itself. Measured
on 2026-09-12, voice to voice with a local Qwen3-30B-A3B since retired: 1.4 s from push-to-talk's release to first
audio on a plain turn, 4.3 s on a turn with a tool call. Measured on 2026-10-04 with the brain, the same six
spoken turns: Whisper on MLX in hands has the transcript 298 to 329 ms after the release, and first audio
1.3 to 1.75 s on a plain turn; LowTalker's Whisper, the same large-v3-turbo on the Neural Engine, took 613 to
724 ms, first audio 1.5 to 2.0 s, by upload and by its Realtime socket alike, so hands keeps its own.

## Installing the hooks

hands hears a session through Claude Code hooks, and they come from a plugin. This
repository is a marketplace whose one entry is that plugin, the `plugin/` directory, and
installing it installs the hooks in every session, with nothing merged into your settings
by hand. Claude Code copies the directory and runs nothing of hands' to do it, so there is
no command to accept. Every hook runs the OS's own `sh` on a script inside the plugin,
`hooks/spool.sh`, which needs nothing hands installs or runs: it appends the hook's event to
the session's file in `~/.hands/spool` and returns. hands reads that spool whenever it runs,
so a session started, prompted, or ended while hands was stopped is still heard once it
starts. A permission dialog shows as always; while hands runs, it can answer it by voice too.
A session's file is pruned a week after it was last written, as each session starts. A
session whose hooks cannot write to the spool is told so as it starts and at each prompt.

```
claude plugin marketplace add brandon-fryslie/cc-hands   # once; a checkout's path works too
claude plugin install hands@cc-hands              # hooks on, in every new session
claude plugin disable hands@cc-hands              # hooks off, still installed
claude plugin enable hands@cc-hands               # hooks back on
claude plugin uninstall hands@cc-hands            # hooks gone
claude plugin marketplace remove cc-hands         # and the marketplace with them
```

The same commands work as `/plugin ...` inside a session. After upgrading hands, take the
plugin's newest hooks and skills with `claude plugin marketplace update cc-hands` and
`claude plugin update hands@cc-hands`, then `/reload-plugins` in a session already running; `hands update` runs those two for you.

The plugin also holds two skills. `/hands:restart` restarts a running hands from the
session you are in, so it runs the code, the brain's prompt, and the brain's setup on
disk now: hands stops as `q` stops it and starts again in the same terminal and process,
with the same menu-bar item and every running session still listed, and the skill says
so in one line once the new run is up, usually within seconds. No change is taken up
without a restart; a skill added to the plugin reaches a session on `/reload-plugins`.

`/hands:attention`, which you can also say to hands in your own words ("stop telling
me when sessions finish", "be quiet for a while"), sets what hands says without being
asked: each finished turn (`finished off|brief|full`), the focused session's steps as it
works (`progress off|brief|full`), and a session ending (`ended on|off`). Claude Code's
other hooks each have a kind too, `off|brief|full`, named after the hook:
`permission_denied` (auto mode refused a call), `subagent_start`, `subagent_stop`,
`task_completed`, `config_change`, `pre_compact`, and `clear` (a `/clear`, never a
session's first start). Brief says what happened; full adds what the hook says of it,
such as the subagent's report or the reason auto mode gave. `do_not_disturb on`
holds all of it until `do_not_disturb off`, and leaves the rest as it was set. With no
arguments it says what is set. Everything but `ended` is off until you turn it on; while
finished turns are off, only the turns of a session you asked hands to watch are told as they finish,
and any session's last turn is told when you ask for it. Permission requests, questions
asked in a dialog, and plans are spoken whatever is set. Settings last across restarts
and take effect from the next thing hands would have said.

Hands speaks in Charles, one of Pocket TTS's own voices, until you choose another. Ask
it which voices there are and to let you hear some: each says a line in its own voice.
Tell it which one to use, and what it says next is in that voice. The choice is kept in
`~/.hands/voice`, so it lasts across restarts.

Hands can also speak in any voice in Kyutai's public voice library. See
[docs/voice-library.md](docs/voice-library.md) for how to find, hear, and choose one, and how
its Hugging Face token is read.

The shim finds hands' home as the CLI does: `HANDS_HOME`, which must be absolute, or
`~/.hands`.

## Wrapping every session

hands types into a session through fritter, or, for a session started outside it, through
tmux into the pane the session runs in; a session outside fritter and outside tmux cannot be
typed into. Install a `claude` that starts every one under fritter, and put it first on `PATH`:

```
uv run hands install-fritter                    # copies fritter, writes ~/.hands/bin/claude beside it
export PATH="$HOME/.hands/bin:$PATH"            # in your shell's startup file
```

That `claude` runs the next `claude` on `PATH` under fritter when a terminal is on both
ends, its first argument is no subcommand, and there is no `-p` or `--print`; a pipe, a
script, `claude update`, and `claude -p` run the real claude exactly as before. A first
argument that is one bare lowercase word is read as a subcommand, so an opening prompt
of one such word runs outside fritter: `claude review` is not a session hands can type
into, and `claude "review this"` is. `hands install-fritter` exits 0 only when `claude`
on the current `PATH` is the one it wrote; 3 when it installed but that `PATH` finds
another `claude` first, saying what to add; and 1 when it installed nothing that works. The
fritter it copies is the one hands' package carries, built when that package was, so no
Go is needed to run it. Run it again after hands is upgraded, or in a checkout after
fritter's source changes: `hands run` refuses to start on a copy that is not the one
this hands carries, or on a shim that is not the one it writes, and `hands check` says
when the copy, or the shim, is not the one this hands would install. A session started
before the shim stays unreachable until it ends.

fritter only types into a session. The session reaches the API on its own, as it would
without the shim, and it and every command it runs keep the proxy and certificates your
terminal gave them: nothing of hands' or fritter's is in their path.

The hooks are on whether or not hands is running. While hands is stopped, has never
run, or is still starting, they cost a session nothing: no hook error, and a permission
request gets Claude Code's own dialog. A hands that died, hung, or left a heartbeat nothing can read shows
up in every session as a hook error saying so.

`plugin/hooks/hooks.json` is generated from `hands.sessions.hookconfig`, and a
test fails when the two differ. After changing the hook table:

```
uv run python -m hands.sessions.hookconfig > plugin/hooks/hooks.json
```

## Running

From a checkout, every command runs through uv; an installed hands is the same command
without `uv run`.

```
uv sync
uv run hands run                        # on the brain and the model ~/.hands/config.toml names; hold Right Shift in any app to talk, release to send; q in its terminal quits
uv run hands run --model claude-opus-5-5  # on that model in place of the one config.toml names, until it quits
uv run hands status                     # up, stopped, refused to start (and why), not responding, down, or never ran; exits 0 only when up
uv run hands check                      # whether hands is set up to work here; exits 0 only when every piece is
uv run hands check -v                   # the same, each step said in full, every running session among them
uv run hands devices                    # the audio devices config.toml's input_device and output_device can name, the system's default marked; exits 0 when it listed them
uv run hands restart                    # start the running hands again on what is on disk now, as /hands:restart does; exits 0 once it is back
hands update                            # install hands from the current master of promptctl/cc-hands into the uv tool environment it runs from (from a checkout's own .venv:
                                        # git pull --ff-only the checkout and uv sync it instead), then
                                        # install-fritter and install-brain, then bring the plugin to what the marketplace you added holds (the marketplace
                                        # first, then the plugin; skipped when the plugin is not installed for you), then restart onto it as `hands restart`
                                        # does and say the commit it runs;
                                        # exits 0 only once hands runs what it updated; a step that fails stops it, naming the step, and hands is not restarted;
                                        # install-fritter finding another claude first on the caller's PATH is said, and gone past;
                                        # it builds hands, so Go is needed
uv run hands log                        # the audit log: what hands heard, said, called, warned of, and failed at
hands file-tickets <epic>               # run in a lit project: a ticket at the top of <epic> for each kind of warning and error in the audit log
                                        # no open ticket there has, grouped by cause, and a comment on the ticket that has one seen again;
                                        # files nothing twice however often it runs, and follows a ticket closed as a duplicate to the one it was closed into
uv run hands recall token helper        # what was said, sent to a session, and answered there that holds every word; the brain recalls with it
uv run hands phone                      # the addresses a phone opens the talk page at, the first as a QR code; served while `hands run` is up
                                        # the talk page also shows what the brain is doing, its running tool call live, and a Stop that ends the brain's turn
                                        # the same address with /conversation before the # is the conversation page: what was said and called, and a box to type to hands
                                        # with /backlog?project=<directory> before the # it is the backlog page: every open ticket of that project's lit
                                        # backlog under its epic, shut until tapped, with hands' summary for it; a ticket dragged among its siblings is ranked
                                        # there with `lit rank`; its High, Normal, and Low move it into its epic's topic's `<topic> - high/normal/low` epic
uv run hands indicator                  # the daemon's verdict in the menu bar; `hands run` starts one
uv run hands tmux-status                # the menu bar's title for a tmux status line, coloured by the verdict
make check                              # the unit layer (tests that need nothing outside the process) and pyrefly; docs/testing.md
make outside-plan                       # the tests that need the outside, planned into outside.yml's jobs; docs/testing.md
make outside-job PLAN=<plan> JOB=<k>    # the tests of the plan's kth job, as outside.yml runs it
make check-subprojects                  # fritter's Go tests and wake-training's suite
                                        # each test run holds itself offline in macOS's sandbox (tests/offline.py), hands' once its fetches are done, so it needs macOS 15 or later
```

`hands check` looks at each step of [Installing on a new Mac](#installing-on-a-new-mac)
and gives it one line: ✓ done, ✗ missing with the command that fixes it, or ? when it
could not be looked at. `hands check -v` says each in full beneath its line. The steps: the native `claude` on this `PATH`; PortAudio;
`hands` on this `PATH` being this hands, whose `hands-attention` the plugin's attention skill runs;
`claude` on this `PATH` being hands' shim; the plugin, installed and enabled; the
brain's own Claude Code, the release hands pins, which `hands install-brain` fetches; the brain's login; this terminal's Input Monitoring grant; hands running; each running session hands
knows of that cannot be typed into, through its fritter or the tmux pane it is in front of; and each running session hands has no record of, such
as one started before the plugin was installed; both by its directory and pid. `hands run`
logs each step in full as it starts, the brain as it reached it. An up daemon is not a
working hands: `hands status` says only whether the daemon is running.

`hands run` needs the Input Monitoring grant for the terminal app it runs in (System Settings > Privacy &
Security > Input Monitoring) to hear Right Shift from other apps; without it, it names the grant and exits.

A passing run proves timing only where the test sets the timing. Running a test over and over, or with every CPU
busy, is load testing, and it is not done here: what it finds depends on the machine it runs on, and a row of passes
gives confidence nothing earned. A race is shown by forcing its interleaving inside the test, a delay or a gate put
into a fake at the step in question, and it is fixed when that forced test passes.

`pytest` and `pyrefly` judge the code. The eval judges what a listener hears: it tells four
real turns, lifted whole out of real transcripts, and checks that the facts are there, that
no code name reached the ear, that what is spoken stays within its configured length, and
that every number the model said is a number the turn showed. It exits 0 when every check held, 1 when one
failed, and 2 when the model could not be reached at all.

The brain's eval judges its next move at one moment of a conversation: the tool it
calls and with what, or what it says, held to the same spoken-form judge, or that it stays
silent for words not meant for it. Its exit codes mean the same.

hands runs only while `hands run` does, in the terminal it was started in: `q` or
Ctrl-C stops it, and nothing starts it again.

A run whose heartbeat stops for a minute is hung: it ends itself, exiting 1, rather than stay
up unable to hear you. As it ends it writes every thread's traceback to `~/.hands/hang.txt`,
and the next `hands run` shows them as an error, on its terminal and in the log.

`hands run` starts the menu-bar indicator beside it. The indicator's title is ✋ while
the daemon is up. It reads "hands stuck", "hands down", "hands refused to start", or "hands unreadable"
when something is wrong, and "✋ off" when the daemon was stopped or never ran. It posts a
notification when it turns to a light other than ✋ that it was not showing, stuck turning down as a hung run
ends included, and once the daemon is gone it posts that and goes away too.

Inside tmux, the same title shows in the status line: green while up, yellow when stuck
or degraded, red when down, refused, or unreadable, and grey when off. Add these lines to
`~/.tmux.conf`: tmux's own `status-right` with the segment first, since tmux cuts the end
off at `status-right-length`, and a red warning in its place when tmux cannot run `hands`
(not on the tmux server's PATH, say). tmux redraws it every `status-interval` (15 s unless set):

```
set -g status-right-length 80
set -g status-right '#(hands tmux-status || echo "#[fg=red,bold]⚠︎ hands tmux-status failed#[default]") "#{=21:pane_title}" %H:%M %d-%b-%y'
```

Every heartbeat rewrites `~/.hands/status.json`, every effect and failure is a line
in the segmented log `~/.hands/audit/` (two 32 MiB segments at most), and the daemon's output goes to its terminal. Each line's
`level` is `error` for anything that went wrong, so `jq -cR 'fromjson? | select(.level == "error")'`
finds them all; the brain is told the same and reads the log itself when asked what happened.

## Which device gets the answer?

At the desk, a spoken question gets its answer on the desk speaker. On a browser call, the answer belongs to that
particular connection. Moving to another device, or reconnecting from the same browser, starts a new call. Audio still
waiting on the previous call is recorded as undelivered. The Conversation link in a connected call opens a page whose
typed requests belong to that call too. Opening the Conversation page directly keeps its shared history and room replies.

A client that transcribes locally can POST `{"text": "what is waiting?", "call": "<call>"}` to
`/conversation/typed` with its bearer token and the `call` from its offer answer. An expired call gets HTTP 409.
A client that also speaks locally includes `"synthesis": "client"` in its offer. Over the ordered data channel it
receives `{"kind":"speak","turn":"…","utterance":"…","text":"…"}`. After its speaker finishes, it sends
`{"kind":"played","utterance":"…","seconds":1.2}` on the same call. The hub records that acknowledgment in
`client.playback`. The browser uses the hub's speech synthesis by default.

## Sessions on another Mac

The Mac that runs `hands run` is the hub. It reports its own sessions, accepts calls, and keeps its desk mic and
speakers available. The desk and the connected phone share one active microphone. Desk push-to-talk takes the floor
back while the call stays connected.

On a second Mac, `hands host` reports that Mac's sessions to the hub while someone works in them directly. The host
needs hands and its plugin, as installed above. To speak to the hub from that Mac, open its talk page or run `hands install-client` and open
**Hands Client** in your Applications folder. In its menu, choose **Pair with Hub** and paste the private
HTTPS link from `hands phone` on the hub. The client stores the link in your login Keychain. Grant the client
Microphone and Input Monitoring in System Settings, then choose **Connect**. Hold Right Shift in any app
and release to send. Replies play on the calling Mac. The menu reports whether Whisper and Pocket TTS are
running locally or on the hub. When the hub generates a confirmation readback, the Mac acknowledges it after
its speaker finishes. A press begun before that acknowledgment cannot confirm the action. Quit the client to leave the call while your sessions continue reporting.

For a hub with a private certificate, copy its public `~/.hands/phone/own.crt` over a trusted connection
to `~/Library/Application Support/Hands Client/hub-ca.pem` on the client. Connect using a hostname or
address covered by the certificate. A hub with a publicly trusted certificate needs only the talk-page link.

One app per logged-in user can hold the global talk key. A Mac running the full hub already has desk voice.
If the native client owns the key when the hub starts, the hub serves its calls and sessions while the
client keeps the key. Disconnect the client to return the key to the running desk hub once it has Input Monitoring permission.

When a session on an enrolled host finishes a turn, that host can ask the running hub to judge its work name.
The host supplies the closing words, current name and other names in the same project. Its next prompt applies the
suggestion only if it still belongs to that session and the user has kept the same name. You can use `/rename`
while the hub is considering a name. An offline host keeps reporting the title its session already has when it reconnects.

During a call, opening a session on the Sessions page gives your next voice question context about the last session
you opened there. A desk turn reads the local screen. A new call starts with no session open in its context.
To send a prompt to a session on another Mac, first identify the session by voice. Ask Hands to send your words there.
Hands reads back the words and the destination. Say “send it” to authorize that send. For an interruption it asks you
to say “press Escape”. For a held permission it reads the question and asks for “allow it” or “deny it”. The answer
goes to the request you heard. If the connection drops after dispatch, Hands reports that the action may have taken
effect. Asking what happened reads the receipt; sending again takes another authorization.

To open a session on another machine, say “start a session in billing on studio.” Studio resolves the project.
If two directories match, or studio has no running session in billing, give its full path on studio.
Hands reads back the directory, host and model. Say “start it” on the same call or at the same desk to open
the window. Hands reports when the session joins, when a window opened but the session did not join, or when
the host could have opened a window before the connection dropped. Asking for the receipt never opens another window.

Use one daemon per Hands home. The hub already serves its own sessions, and both commands acquire the same home lock.

```
hands enroll studio                     # on the hub: admit the host `studio`, and print the code it joins with; --hub host:port names where
                                        # the host reaches the hub, when its hostname is not that (a tailnet name, an IP)
hands join                              # on the host: paste that code; it is read from the terminal or a pipe, never an argument
hands host                              # on the host: take this Mac's sessions' hooks and report how each stands to the hub, until Ctrl-C
hands unenroll studio                   # on the hub: end the host's access; a running hub closes its connection within seconds
```

The code admits the host until it is unenrolled, so keep it to yourself. The host trusts the hub's certificate alone,
at any address it reaches the hub on, and the hub listens on port 47617. While the hub cannot be reached, each of the
host's sessions says why in every hook, and `hands status` there says it too. A hub that was stopped is quiet, as
hands off is. The hub keeps each host's latest session observations and the time it heard them.
If a host disconnects, its observations become stale until it sends a new snapshot. Unenrolling a host removes its
sessions from the hub's view. Each report is also recorded in the log (`host.report`).

Ask “what needs my attention?” at the desk or on the browser call to hear the waiting sessions across enrolled
hosts. Ask for all sessions to include the quiet ones. The phone's Sessions page shows the same order. If a host
is offline, Hands tells you when it last heard from it. Choose a session on the Sessions page to read its pending question or latest transcript update. Its own host reads the transcript. An offline host shows its last observed standing and time. Reading the overview or a session’s detail keeps your current session focus. After a spoken overview, ask “what is the waiting one asking?” Hands asks which session you mean when several fit. “What changed there?” reads the one you chose, even if another session now needs attention. The desk and each browser call keep their own choices. A new call starts with an empty selection.

## Prior art

Happy (`~/code/happy`) does hands-free Claude Code over ElevenLabs ConvAI. Its core
workflow works and is why this approach is worth building; its trouble was transport
reliability, not content. Its two ideas worth keeping are the silent-context versus
speaks-now channel split and the read watermark. The full reading is in
[docs/happy-voice-reference.md](docs/happy-voice-reference.md).
