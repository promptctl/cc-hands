# Features

The work that delivers the nine [needs](needs.md), organised as epics in lit. Each
ticket names the need it serves and the shape of done, so that "finished" has a test
before the work starts `[LAW:verifiable-goals]`. The order in `lit backlog` is the
order to build in; this document explains why that order and stops there, so the
two never disagree about rank.

## The ordering principle

Transport before content. In an LLM-in-the-loop system a content defect degrades
gracefully and a transport defect is a hard failure the user feels on the first try
(failure mode 11). So the foundation epic, which delivers the spike's go/no-go and
the session, draft, and permission plumbing, comes first. **Narration** is the first
epic after it: hearing a spoken summary of each Claude turn is the most important
thing hands does, so the output path comes ahead of anything that types into a
session. **Loud daemon** follows, ahead of every feature that makes the brain
smarter. After that, the epics are ordered by how soon their absence
sends the user back to the keyboard: interrupt and questions first, then attention across
sessions, then ending sessions, dictation, the phone, and the day-long memory.

Nothing in the plan is a flag. Where two behaviours are wanted, they are variants of
one config value with a declared cap `[LAW:no-mode-explosion]`; where one behaviour
is wanted for N things, it is one type and N values `[LAW:one-type-per-behavior]`.

## Foundation (existing epic `hands-architecture-3qr`)

The spike is closed: GO, with the latency numbers in the ticket. The reducer, the
draft buffer, voice permission approval and the own-voice bleed bug are closed with
it, which leaves the backfill reader. Built: `read_session` answers what a session
did before the daemon attached, reading its transcript through the same fold the
live tail runs, so a turn nobody heard and a turn heard live are told in the same
words. What was asked is kept in its place among what was done, because the steps
alone say how a session spent an hour and never what for. Everything names the record
it came from, and a reading hands over forty of them and where to read on from,
because an hour of work is hundreds and all of them at once is a context spent on
history — never a mark on a call the session has not come back from, whose result
would otherwise land after the mark and be told to nobody. Two refinements from the
architecture apply to them and are recorded as comments on the tickets: the reducer
and its types live in the `core` package with an import-boundary test, and the session
file is written at `SessionStart`.

## Narration (`hands-narration-2mc`)

Need 4, and the precomputing half of need 7. How Claude's results reach the ear.
Nothing here reads text verbatim, and tool calls are content, not noise to filter.
The first eight tickets are the first working version; progress while working and
subagent narration follow it. A first slice of them runs today: each turn a session
finishes is summarised in one to three sentences and spoken with the session's name,
and a session's end is spoken after its last turn. That summary plays only while
finished turns are set to be told (`/hands:attention finished full`, or said to hands);
off, the default, a finished turn plays only what it is waiting on the user to answer. The notes on the items below say
what each has and what remains.

- **Transcript tail and step recognisers.** While a session is registered, the
  adapter follows its JSONL from the watermark, and one table of recognisers turns
  records into typed `Step`s: text, edits with their patches, commands with their
  purpose, output, failure, and what they did to the repository, test runs with the
  failing names, reads and searches, task updates, `Agent` dispatches with their
  reports, and `AskUserQuestion`. An unrecognised tool is named and summarised,
  never dropped. Done by fixture tests on real JSONL slices, and by a measurement
  of the lag from a record's `timestamp` to its `Step`. Built: the recogniser table
  and its nine typed steps, fitted to shapes read out of 900 real transcripts and
  tested against fourteen real call-and-result pairs and the output four real test
  runners write; the tail that follows every live transcript from its watermark ten
  times a second, measured live at 96 to 305 ms from a record being written to its
  step, median 160 ms; and at `Stop`, the turn told from the tail rather than reread,
  with a turn that stops twice told only the steps the
  first stop did not tell. Remaining: steps reaching the reducer as events, which is
  what progress while working is built on.
- **The turn's git delta.** Built: at `UserPromptSubmit` the daemon records where the
  target's repository stands, without staging, stashing or reverting anything and
  without writing to the repository's own index; at `Stop` it reads the files changed,
  the commits made, and the diff, and the summariser is given them beside the steps.
  Files a turn created are in it, which is why the tree is written through a scratch
  index rather than a stash — a stash holds no untracked file, and a generated one is
  exactly what a turn must be able to name. Changes made by any means, a formatter or a
  `sed` in a shell command included, are part of the result, and a turn whose steps say
  nothing but whose repository moved is told rather than passed over in silence.
- **Spoken form.** A pure transform in `core`, installed as the TTS service's text
  transform so every utterance passes through it: headings become section cues,
  lists become counted sequences, identifiers are split into words, paths become
  file names, and flags, hashes, ids, and URLs are named or dropped. Code, diffs,
  and tables are summarised before they get here. Done by a table test of written
  inputs from real Claude replies and their spoken forms, and a test that no text
  reaching TTS contains a backtick, a pipe table, or a fenced block.
- **Summaries and the summary tree.** A stateless summariser call on the
  configured backend turns a turn's steps, final text, and git delta into a tree
  of segments: a headline, the questions, then one section per topic, each
  carrying its record ids and opening into children. Code and diffs are described
  by what they do. Step summaries are built as steps arrive, so the headline is
  ready at `Stop`. The top level's length is a config number that starts at one
  sentence and is expected to change as soon as it is heard. Done by an eval
  script over real turn fixtures that checks the steps' facts are present, no
  identifier or code is spoken, and the length holds, and by first audio after
  `Stop` measured on inferno. Built: a stateless summary of each finished turn, one to
  three sentences, spoken with the session's name, with a spoken sentence when it
  fails; first audio came 1.36 s after `Stop` on inferno. Remaining: the tree of
  segments, step summaries built as steps arrive, the git delta, the length as a config
  number, and the eval script.
- **Question detection.** Questions in the final text, and choices Claude offered,
  become question segments that play at every length, ahead of the sections. Done
  by fixtures of real turns that do and do not end on a question, with the eval
  reporting misses and false alarms. Built: the daemon reads a turn's closing text
  and its unanswered `AskUserQuestion` calls for what it is waiting on, the question
  segment plays last at every length in the summariser's words or, where it left the
  question out, Claude's put in spoken form. Nine eval cases, four asking and five not, run with no miss and no false alarm.
- **The brain's prompt.** The conversational model's own deliverable,
  separate from the summariser's: titles for sessions and no ids aloud, replies in
  spoken form, "speak what changed" for readbacks, calling `expand`, `resume`,
  `skip`, and `repeat` instead of paraphrasing from memory, and `stay_silent` for
  words not addressed to it. Done by an eval script
  over conversation fixtures, run against the local model.
- **Playback bookmarks and resume.** One player knows which segment is on the
  speaker. An interruption pushes a bookmark; "go back to what you were talking
  about" pops it and replays that segment from its start; "skip that" and "say
  that again" move the same cursor. Done by reducer table tests, and live: barge
  in mid-summary, ask something unrelated, and resume at the segment that was cut
  off.
- **Drill-down.** "More on that" opens the turn hands last told of a session into
  its parts, each in a line, and a part asked for by name into its records, at
  more length each time it is asked, built on demand. There is no
  verbatim mode: the deepest level is a longer summary, and code is still
  described, not recited. Done live: a failing test named in a headline opens into
  what failed and why.
- **Progress while working.** Streaming narration: a focused session's steps from
  the tail, and its text line by line from `MessageDisplay`, play at `fyi` priority
  as they happen, coalesced so a burst of edits is one sentence, and a normal
  session's are notes. Done live: a focused session running tests is heard doing so
  before it stops, and a long explanation is summarised before it finishes.
- **Subagent narration.** After the first working version. A subagent's transcript
  under the session's `subagents/` directory is read with the parent's own fold
  where the subagent reports back, named by the job its parent gave it, and its
  steps are a part of that turn to open, linked by the `agentId` the parent's call
  and the notification name. Done when "what did the
  reviewer find" is answered from the subagent's own steps.

## Loud daemon (`hands-liveness-x20`)

Need 6, and the restart half of need 9. The first epic after narration. Its
tickets depend on nothing past the reducer, so it can start the moment that ticket
closes.

- **Daemon in a terminal with a heartbeat.** `hands run` is the entry point and
  runs in the foreground of a terminal; every heartbeat rewrites
  `~/.hands/status.json`; `hands status` prints it. Done when killing the daemon
  reads as down in `hands status`, and running it again shows the new pid and uptime.
- **System speech channel.** The system channel speaks as a `TTSSpeakFrame`; the
  daemon speaks its own start and restart, an unreachable LLM, an empty Whisper
  result, and a TTS error posts a macOS notification instead. Done when an unreachable
  model server is heard within one turn, with no model involved.
- **Membership from session files, liveness from pids.** The shim writes
  `~/.hands/sessions/<id>.json` at `SessionStart`; the daemon reads the directory at
  start and watches it; a liveness sweep moves dead pids to `Gone` and speaks it.
  Done when a daemon restart lists the same sessions it listed before, and closing a
  session's terminal is spoken within the sweep interval.
- **Audit log.** Every effect, every warning, and every failure is one JSONL line; `hands log`
  tails it, and `hands file-tickets` files a ticket for each kind of warning and error in it. Done when a dictation can be traced in the log from the transcribed
  words to the readback.
- **Screen path.** A hands menu-bar status item, a process of its own that `hands
  run` starts and that outlives the daemon long enough to announce it, reads `status.json` and shows the verdict as its icon, and
  a macOS notification is posted when the daemon stops being up. Done when killing
  the daemon changes the icon and posts the notification within a few seconds.
- **Audio device loss.** Unplugging the headset does not kill the pipeline: the
  transport error is spoken through the surviving device or shown on screen, and
  the transport is rebuilt on the default device. Done by unplugging mid-turn.
- **Hooks as a plugin.** The repository is a Claude Code marketplace whose plugin
  is its `plugin/` directory, installed and updated by Claude Code with no command of
  hands' run, every hook running the OS's `sh` on the plugin's own `hooks/spool.sh`,
  and whose `hooks/hooks.json` and script are generated from `hookconfig`; installing,
  disabling, or uninstalling the plugin is how the hooks go on and off. Each hook
  appends its event to the session's file in the spool and returns, whatever state
  hands is in; hands reads the spool when it runs, so it hears what happened while
  it was down. Done when a session with the plugin, no daemon, and no `hands` on
  PATH starts, prompts, runs a tool, shows and answers its own permission dialog,
  and exits with no hook error and no delay, and hands started after lists it.

## Whole keyboard by voice (`hands-keyboard-gxr`)

Need 1. The acts a keyboard performs that the foundation does not yet cover.

- **The `Input` union, through fritter.** `Text` escapes a leading sigil, `Command`
  keeps it, `Key` sends a named chord; `send_command` and `interrupt_session` are the
  tools. A command is refused at a dialog, and an interrupt is Escape even there.
  Built: "/compact" reached a live session as a command, "slash compact"
  as text, and "stop it" sent Escape, which ended a working turn and closed a
  question dialog.
- **Questions through the permission hook.** `AskUserQuestion` arrives as a
  `PermissionRequest`; the `Held.on` becomes `Question`; the pipeline reads the
  options; `answer_question` replies with the answers in `updatedInput`. Done when a
  real `AskUserQuestion` in a target session is answered by voice and the agent
  proceeds with that answer. Built: the hook carries the answer, so no key chords.
- **Plan approval.** `ExitPlanMode` arrives the same way; the `Held.on` becomes
  `Plan`, and the model tells the plan at summary depth. `answer_plan` approves it
  back into the mode the session had before it planned, or into the mode the user
  names (edits auto-accepted, or each edit asked about), or keeps planning with
  what to change. Built: verified live, each approval left plan mode for
  the mode meant, and a plan sent back stayed in plan mode with the feedback
  reaching the agent.
- **Mode readback.** `permission_mode` from every hook payload lands in
  `Session.mode`; `list_sessions` speaks it; the brain's request tail says it. Done when
  shift-tab in a session is reflected in the next `list_sessions`.
- **One turn summary.** Every finished turn is summarised once, and that summary is
  what the user hears of it: as the turn finishes for every session with finished
  turns told, briefly or in full, or for a watched session with them off, and when the
  user asks for it (`tell_turn`) otherwise; a muted session's, or any under do not
  disturb, only when asked. A session is watched,
  normal, or muted by `set_overlay`. Both settings are set by voice and hold
  across restarts. Nothing is said of a session that sits at its prompt
  (hands-narration-2mc.d52).
- **An interrupted turn.** Escape or Ctrl-C mid-turn fires no `Stop` and no later
  `idle_prompt`, so the tail reads the transcript's own record of the interrupt, which
  names the prompt of the turn it stopped. That turn, and no other, goes idle; it is
  told as a stopped turn is, opening with "You interrupted it.". Built: verified live
  mid-tool, mid-text, at a permission dialog, and by Ctrl-C, each left idle and told.

## Attention (`hands-attention-ssy`)

Need 3. How several sessions share one ear.

- **Routing table and overlays.** The per-session overlay `normal | watched | muted`,
  set by `set_overlay`, and `delivery`, the table over it and what is set to be said; a
  muted session's `Stop`s are held, not spoken, until the user asks for one (`tell_turn`),
  and what it asks is still said. `focus_session`, and every tool's
  `session` argument defaulting to the focus, are hands-attention-ssy.xfs. Built:
  tests/test_attention.py; not verified live.
- **Priority queue with hold and coalesce.** Pending speech orders `blocking`
  before `result` before `fyi`, waits while push-to-talk is down, and a pure `coalesce`
  folds one session's pending items into one narration carrying all their record
  ids. Done by a table test on `coalesce` and a live test with two sessions
  finishing during one push-to-talk turn.
- **Transitions only.** Every announcement is keyed by the record id or request id
  that caused it and is never repeated. Done by reducer tests: the same event twice
  yields one utterance.
- **Catch-up.** `catch_up(minutes)` reads the audit log and narrates what was said
  and done while the user was away, at summary depth. Done when "what did I miss"
  after ten minutes lists every session that finished, and what sessions' hooks said
  happened, whether or not hands said it.
- **What hands says unprompted.** One control, `attention`: finished turns, the
  focused session's progress, and a session ending, each on or off and at a level, and
  do not disturb, under which only what blocks speaks and everything else waits to be asked
  for. Set in one short utterance, from the next thing hands would say, across
  restarts. Built: tests/test_attention.py, tests/test_progress.py,
  tests/test_narrator.py; not verified live.

## Ending a session by voice (`hands-lifecycle-n1m`)

Need 1, the lifecycle act. Sessions are started in a terminal, not by hands; a session
hands can type into is one the session-input epic (`hands-harness-5nb`) can reach.

- **End a session.** `end_session` types `/exit` as a `Command` into the session; the
  session ending moves it to `Gone` and it is spoken. Done live.

## Dictation fidelity (`hands-dictation-vpz`)

Need 2.

- **Vocabulary bias.** Each clip is transcribed with Whisper's `initial_prompt`,
  read as it is transcribed (`hands.voice.vocabulary`): the names of the files
  changed in the focused session's last 30 commits and its uncommitted work, its
  branch, then every running session's project and name, newest last, at most
  40 of them and the oldest dropped until the rest fit the 223 prompt tokens Whisper
  keeps. Each clip's words and their token count are a `Prompted` line in the audit log,
  and what Whisper made of it, with each segment dropped as not said, a `ClipHeard` line;
  how loud the clip was before and after the echo canceller is on its `clip` event. Prompted, Whisper turns
  noise into "." or a guess ("and slow-talking.", average log probability -2.8) or a loop
  (compression ratio 17), which are dropped. Prompted or not, Whisper hears words where
  nobody spoke ("Thank you." in every silent push-to-talk clip, and in the silent end of a clip
  held on after its words), so a segment is dropped too where Silero is less than
  0.25 sure anyone spoke in the stretch it was heard in; each dropped segment on the
  `ClipHeard` line carries that `speech_probability` score beside Whisper's two. Measured
  2026-10-03 through that code, ten sentences said by `say` in a repository with
  `authMiddleware.ts` among thirty files: `authMiddleware` 8/10 prompted, 0/10
  unprompted; both misses were a voice saying "middle way". Built:
  tests/test_vocabulary.py; not verified live.
- **Path grounding.** `find_path(session, query)` returns matching paths from
  `git ls-files` in the target's `cwd`, names only; the draft records the
  resolution and the readback speaks it. Done when a spoken file reference lands
  in the staged draft as the real path.
- **Spelled identifiers.** "Spell it" and letter names produce the exact token in
  the draft and the readback confirms it letter by letter. Done by a fixture of
  spoken spellings and their expected tokens.

## Presence (`hands-presence-em5`)

Need 8. Where the microphone is.

- **Gate triggers as values of one type.** `push-to-talk | conversation mode | wake word | follow-up window | phone push-to-talk`
  as `Trigger` (`hands.voice.clips`); the desk's listening mode says which of its triggers open turns
  besides push-to-talk. The `push-to-talk` trigger is a macOS event tap that reports real key-down and
  key-up. Done when holding Right Shift in another app drives a turn and releasing it ends the turn.
- **Three listening modes, off by default.** Right Shift held alone talks in every listening mode.
  The microphone is off between turns, but for the follow-up window after hands asks something, until a
  triple tap of Right Command turns on
  the wake word, or one of Right Shift turns on conversation mode; the same tap
  turns it off again, and the other switches across. Each change is cued, and the
  brain can set the listening mode by voice (`promptctl-voice-oalb.6xh`).
- **Conversation mode.** In conversation mode the user's voice opens each turn
  and end-of-turn detection closes it: Silero says where speech starts and stops on
  the echo-cancelled desk microphone, and Smart Turn v3 judges whether a stop ends
  the turn or is a pause inside it. Done when one triple tap is followed by three
  turns with push-to-talk never touched, a pause mid-sentence does not send half of it, and room
  talk after conversation mode is turned off opens no turn.
- **Wake word.** Saying "Hey Hands", or the wake word config.toml names, opens
  a turn with no push-to-talk at all, and end-of-turn detection closes it as in conversation
  mode. The Hey Hands model hands ships, or one the user trained, listens to the echo-cancelled desk microphone, while hands speaks
  as while it is quiet, except on the Mac's own microphone and speakers, where said over hands it wakes nothing. Done when, with speakers on, a turn completes with no push-to-talk and
  none of hands' own words in its transcript, and room talk without the wake word
  opens no turn.
- **The follow-up window.** Off and in wake word mode, once hands' words at the desk have asked the
  user something, a question, a choice or a decision to confirm, a short cue, a falling tone and a
  rising one, says the user may answer for the next few
  seconds with no push-to-talk and no wake word: speech started in that time opens a turn, its trigger
  `follow-up window`, and end-of-turn detection closes it as in conversation mode. An answer
  begun just before the window closes, or over hands' last words, still counts. Nothing said,
  the window closes and the desk is back in its listening mode; hands speaking again closes it too.
  Words that ask nothing, news of a session or an acknowledgement, open none, and the desk does not
  listen after them. In wake word mode, saying the wake word in the window opens its own turn. The
  desk's event counts each window by what closed it, and each stop that opened none by why; each
  stop is also its own event, with what was asked (`voice/handsvoice.py` `asks`, `voice/desk.py`
  `answerable`, `promptctl-voice-oalb.v1x`). Conversation mode has none, since speech already opens
  every turn there, and choosing it closes an open window; nor does the phone, whose page listens
  for its own wake word; nor a desk with no microphone.
- **Phone over WebRTC.** A push-to-talk page served over HTTPS on the LAN and the
  tailnet, beside the desk for the whole run; the place the last turn opened at is
  where hands hears and speaks. Done when a full turn round-trips from a phone with
  earbuds and the transcript contains no words from the reply.
- **Wake word with VAD stop.** The `wake word` trigger opens the gate on
  the wake word and closes it when Silero reports the configured silence. Done when a turn completes
  with no button and no own-voice words in the transcript, speakers on.
- **Acoustic echo cancellation.** DTLN-aec, a neural canceller, takes the speaker's echo out of
  every desk microphone buffer, closing the own-voice bleed bug. Done when barge-in with speakers on yields a clean transcript.

## Speaker diarization (`promptctl-diarization-lkvp`)

So that in conversation hands can tell the user from another person.

- **Who said each word.** NVIDIA's Nemotron 3 Diarization hears every clip as it is spoken,
  paired with the streaming recognizer in one session for the run, so each word a clip's
  stream hears comes with its speaker, and a speaker keeps the same number from clip to clip;
  each clip the gate sent or dropped ends in one of the streaming listener's `hearing` events,
  with each speaker's words (`hands.voice.streaming`). Measured through that code by
  `scripts/measure-diarization.py`, at HANGOVER_CHUNKS 0, a clip's speaker being whoever said most of its
  words. On 2026-10-28, 73.7 min of one LibriVox reader in 1493 clips: all 12814 words one
  speaker and none anyone else's, 5 clips with no words. On 2026-11-17, AMI test meetings in
  clips of one person's turns with no word, laugh, cough or other sound of anyone else's in them:
  ES2004a, 4 speakers found of 4, 21 of 22 clips given their own speaker and the other with no
  words; IS1009a, 3 of 3 (its fourth person has no such turn), 23 of 23. On the
  two-speaker AMI fixture, at HANGOVER_CHUNKS 3, every word's speaker matched what the transformers path
  on the CPU decided for the same audio, 663 of 663 over five phases of the grid. In a clip a
  newcomer shares with a voice the run knows, each is given their own speaker about 24 times in
  25 from the first clip the run hears that voice in, where each one's clips alone were given
  one speaker of their own. Measured 2026-10-28 on Metal by `scripts/measure-newcomers.py` on
  the session's speaker decisions, which decide whose every word is: 36 pairs of a meeting's
  people, 25 pairs of people, in AMI's sixteen test meetings, turns of at most 6 s with no other
  sound near them, anyone else's or the speaker's own past their words, one turn of each joined
  into a clip in both orders. With the known voice heard alone in one turn 121 of 128 joined
  clips give each their own speaker, in two 112 of 114, in five 103 of 108; in 2 of all 432 the
  newcomer is given the known voice's speaker. Before the joined clip, one person's clips alone
  are given two speakers in 56 of the 432, more the more of them the run hears (in ES2004d
  FEE016's second, 0.9 s, is all FEE013's), and in 26 the run hears nobody in one of them. On
  the two-speaker AMI fixture, after one clip of FEE013 and one of FEE016, a clip of FEE016's
  then FEE013's gives most of FEE016's words to FEE013's speaker, and one more clip of FEE013
  first gives each her own.
  Built: tests/test_streaming.py; not verified live.
- **Each clip kept as heard.** The recorder keeps every clip under `clips/<run>/` in the home,
  as heard after the canceller and beside what hands was playing over it and in which voices.
  The store is kept under 2 GB, oldest runs first. Built: tests/test_recorder.py,
  tests/test_microphone.py; not verified live.

## Endurance (`hands-memory-5qk`)

Need 9, the memory half.

- **Context summarisation.** `LLMAutoContextSummarizationConfig` on the
  brain's context, with the recent turns kept verbatim. Done when a
  three-hour conversation stays under the configured token bound and the model
  still answers a question about its first ten minutes from the summary.
- **Recall.** `recall(query, since)` searches the audit log for what was said,
  drafted, and approved. Done when "what did we decide about the token helper"
  returns the draft that mentioned it.

## Config (`hands-config-60f`)

Cross-cutting; pulled when the first variant beyond the LLM backend arrives.

- **One file, parsed once.** `config.toml` in the home parsed into a frozen
  `Config` in `daemon`; the spike's environment variables are deleted; the settings
  cap in `architecture.md` lists every field. Done when only the modules a process
  starts in read `os.environ` and a test proves it.
